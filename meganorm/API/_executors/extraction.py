"""Submission, coordination and recovery of detached extraction runs."""

import hashlib
import json
import os
import shlex
import shutil
import sys
import time
import warnings
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from html import escape
from pathlib import Path
from uuid import uuid4

import pandas as pd

from meganorm.utils.parallel import _FAILED_STATES, _slurm_job_id

from .._provenance import PipelineRecipe, _PipelineContract, _Provenance
from ..datasets import Dataset, _NoRecordingsFound
from ..executors import SlurmExecutor
from ..results import FeatureDataset
from . import scheduler
from .checkpoint import (
    CoordinationError,
    _digest,
    _gate,
    _read,
    _write_json,
    arm_launch,
    control_file,
    current_directory,
    latest_pointer,
    output_lock,
    participant_dir,
)
from .scheduler import SubmissionQuota, _lookup, _scheduler_state, _SlurmRun
from .worker import read_attempt


def extraction_lock(root, executor):
    # SLURM holds the top-level lock until its final checkpoint is published.
    return (
        nullcontext()
        if isinstance(executor, _SlurmRun)
        else output_lock(root, fresh=True)
    )


def _jsonable(value):
    return json.loads(json.dumps(value, default=str, allow_nan=False))


def _settings(dataset):
    return {
        key: getattr(dataset, key)
        for key in (
            "name",
            "root",
            "task",
            "extension",
            "demographics",
            "participant_id",
            "device",
            "line_freq",
            "options",
            "units",
        )
    }


def _contract(pipeline):
    contract = pipeline._contract
    if contract is None:
        return None
    return dict(
        recipe=contract.recipe.sha256,
        covariates=contract.covariates,
        responses=contract.responses,
        batches=contract.batch_effects,
        participant_id=contract.participant_id,
        units=contract.units,
    )


def _record_paths(row):
    for field in (
        "rest_record",
        "empty_room_record",
        "event_record",
        "pos_path",
        "trans_path",
        "annotation_path",
        "layout_path",
    ):
        if value := row.get(field):
            yield from (Path(part) for part in str(value).split("*") if part)


def _inputs(dataset, manifest):
    paths = {path for row in manifest.to_dict("records") for path in _record_paths(row)}
    stamps = {}
    for path in sorted(paths):
        members = sorted(path.rglob("*")) if path.is_dir() else [path]
        for member in members:
            if member.is_file():
                stat = member.stat()
                stamps[str(member)] = [stat.st_size, stat.st_mtime_ns]
    return dict(
        recordings=stamps,
        demographics=_digest(dataset.demographics) if dataset.demographics else None,
    )


def _manifest(rows):
    frame = pd.DataFrame(rows)
    frame["recording_paths"] = frame.recording_paths.map(
        lambda paths: tuple(map(Path, paths))
    )
    frame["selected_recording"] = frame.selected_recording.map(Path)
    return frame


def _check_mode(pipeline, executor):
    if (
        pipeline.config.analysis_type != "rest"
        or pipeline.config.apply_source_localization
    ):
        raise ValueError(
            "SLURM currently supports sensor-space resting-state pipelines."
        )
    executor.check_environment()


def _capture(pipeline, datasets, manifests):
    cohorts = []
    recordings = set()
    for dataset, frame in zip(datasets, manifests):
        pipeline._preflight([dataset], frame)
        paths = {p.resolve() for group in frame.recording_paths for p in group}
        if paths & recordings:
            raise ValueError("Duplicate recordings across datasets.")
        recordings.update(paths)
        cohorts.append(
            _jsonable(
                dict(
                    dataset=_settings(dataset),
                    records=frame.to_dict("records"),
                    inputs=_inputs(dataset, frame),
                )
            )
        )
    recipe = pipeline._snapshot(
        datasets, pd.concat(manifests, ignore_index=True)
    ).recipe.sha256
    return cohorts, recipe


def run_slurm(
    pipeline,
    datasets=None,
    executor=None,
    *,
    detached=False,
    coordinator=None,
    coordinator_time=None,
    overwrite=False,
):
    """Run inside the output lock. Only the coordinator writes run state."""
    root = pipeline.output_dir
    if (root / ".meganorm-fit").exists():
        raise ValueError(
            "This directory contains a detached model fit. Choose a separate feature run directory."
        )
    store = root / ".meganorm-slurm"
    pointer = store / "current.json"
    restoring = datasets is None
    recovering = restoring and coordinator is None
    if restoring:
        if not pointer.is_file():
            raise ValueError(f"No recorded SLURM run in {root}.")
        state = json.loads(pointer.read_text())
        if state.get("version") != 1 or state["root"] != str(root):
            raise CoordinationError("Unsupported or relocated SLURM run.")
        if coordinator is not None and state["run"] != coordinator:
            raise CoordinationError("The detached run has been superseded.")
        if state.get("submission_rejected"):
            raise CoordinationError(
                "Coordinator submission was rejected. Submit the pipeline again."
            )
        if recovering and state.get("detached"):

            handle = DetachedRun.open(root)
            handle.check_recovery()
            if not handle.file("prepared").exists():
                if handle.cancel_requested:
                    raise CoordinationError(
                        "Detached run cancelled before extraction started."
                    )
                # A coordinator can time out before it prepares a reused output directory.
                recovering = False
            if handle.cancel_requested:
                state["resume_unsubmitted"] = False
                state.pop("deferred", None)
        if state.get("fatal"):
            raise CoordinationError(state["fatal"])
        if state["config"] != pipeline.config.model_dump(mode="json") or state[
            "contract"
        ] != _jsonable(_contract(pipeline)):
            raise ValueError(
                "Scientific configuration or model contract differs from the original run."
            )
        resources = {"dataset_wise": True, **state["resources"]}
        if executor is None:
            executor = SlurmExecutor(**resources)
        elif isinstance(executor, SlurmExecutor):
            executor = replace(executor, dataset_wise=resources["dataset_wise"])
        datasets = [
            Dataset._from_snapshot(cohort["dataset"]) for cohort in state["cohorts"]
        ]
        manifests = [_manifest(cohort["records"]) for cohort in state["cohorts"]]
    else:
        pipeline._check_output_names(datasets)
        manifests = [dataset.discover() for dataset in datasets]
    if not isinstance(executor, SlurmExecutor):
        raise TypeError("SLURM recovery requires a SlurmExecutor.")
    _check_mode(pipeline, executor)
    cohorts, recipe = _capture(pipeline, datasets, manifests)
    if restoring:
        if cohorts != state["cohorts"] or recipe != state["recipe"]:
            raise ValueError(
                "Cohort inputs, metadata or scientific recipe changed since submission."
            )
    else:
        state = dict(
            version=1,
            named_outputs=True,
            root=str(root),
            run=uuid4().hex,
            complete=False,
            resume_unsubmitted=True,
            centralized_logs=True,
            cohorts=cohorts,
            recipe=recipe,
            config=pipeline.config.model_dump(mode="json"),
            contract=_jsonable(_contract(pipeline)),
            resources=asdict(executor),
        )
    if detached:

        state["coordinator_options"] = dict(
            time=coordinator_time, on_error=pipeline.on_error
        )
        return submit_handoff(
            pipeline, executor, pointer, state, coordinator_time, overwrite=overwrite
        )
    guard = nullcontext() if restoring else output_lock(root, fresh=True)
    with guard:
        result = _dispatch(
            pipeline, executor, datasets, manifests, pointer, state, recovering
        )
        if state.get("detached"):

            DetachedRun.open(root).publish(result)
        return result


def _dispatch(pipeline, executor, datasets, manifests, pointer, state, recovering):
    from ..pipeline import _FeatureSchemaError, _PipelineCompatibilityError

    directory = current_directory(pointer, state)
    logs = (
        pipeline.output_dir / "logs" / state["run"]
        if state.get("centralized_logs")
        else None
    )
    generation = state["run"] if state.get("in_place") else None
    if generation or state.get("named_outputs"):
        logs = pipeline.output_dir / "logs"
    session = _SlurmRun(
        executor, directory, recovering, log_dir=logs, generation=generation
    )
    session.named_outputs = state.get("named_outputs", False)
    session.restore_revision(state)
    if state.get("detached"):

        session.progress_observer = _Progress(
            directory, state, session.jobs, session.inherited
        )
        if not recovering:
            session.submission_guard = DetachedRun(
                directory, generation
            ).submission_guard
    if recovering:
        session.deferred = {tuple(key) for key in state.get("deferred", [])}
        session.resume_unsubmitted = state.get("resume_unsubmitted", False)
        session.reconcile_intents()
        session.poll()
        for key, job in session.jobs.items():
            if job.get("validated"):
                read_attempt(
                    session.tasks[key], {"dataset": key[0], "participant_id": key[1]}
                )
    else:
        session.initial_state = state
    try:
        with session.manage_jobs():
            result = pipeline._run_datasets(datasets, session, manifests)
    except SubmissionQuota:
        if not recovering:
            state["deferred"] = [
                [ds.name, subject]
                for ds, frame in zip(datasets, manifests)
                for subject in frame.participant_id
                if (ds.name, subject) not in session.jobs
            ]
            _write_json(pointer, state)
        raise
    except (_PipelineCompatibilityError, _FeatureSchemaError) as error:
        state["fatal"] = str(error)
        _write_json(pointer, state)
        raise
    except CoordinationError:
        raise
    except Exception:
        if pipeline.on_error == "raise" and directory.is_dir():
            state["resume_unsubmitted"] = False
            state.pop("deferred", None)
            _write_json(pointer, state)
        raise
    finally:
        if session.progress_observer is not None:
            session.progress_observer.flush()
    state["complete"] = bool(
        result.processing.status.eq("success").all()
        and len(result.processing) == sum(map(len, manifests))
    )
    _write_json(pointer, state)
    return result


def queue_cohorts(session, manifests, config_path):
    """Offer preflighted participants across cohorts in round-robin order."""
    if not isinstance(session, _SlurmRun) or session.resources.dataset_wise:
        return
    groups = deque(iter(frame.to_dict("records")) for frame in manifests)

    def interleaved():
        while groups:
            group = groups.popleft()
            record = next(group, None)
            if record is not None:
                yield record
                groups.append(group)

    session.enqueue(interleaved(), config_path)
    session.shared_queue = True


def _changed_paths(before, after):
    """Include directory recordings when any saved member stamp changed."""
    changed = set()
    for name in before.keys() | after.keys():
        if before.get(name) != after.get(name):
            path = Path(name)
            changed.add(path)
            changed.update(path.parents)
    return changed


def _revision_manifests(datasets, previous, updates):
    manifests = []
    for name, dataset in datasets.items():
        old = previous.get(name)
        if name not in updates:
            manifests.append(_manifest(old["records"]))
            continue
        old_ids = {row["participant_id"] for row in old["records"]} if old else set()
        try:
            frame = dataset.discover()
        except _NoRecordingsFound as error:
            if old_ids:
                raise ValueError(
                    f"{name}: previously recorded participants missing: {sorted(old_ids)}"
                ) from error
            raise
        if missing := old_ids - set(frame.participant_id):
            raise ValueError(
                f"{name}: previously recorded participants missing: {sorted(missing)}"
            )
        manifests.append(frame)
    return manifests


def _idle_source(executor, directory, state, *, cancelled=False):
    """Reconcile all recorded workers before replacing any extraction results."""
    source = _SlurmRun(
        executor,
        directory,
        True,
        generation=state["run"] if state.get("in_place") else None,
    )
    source.restore_revision(state)
    source.original_jobs.update(source.inherited)
    source.eligible = None
    source.resume_unsubmitted = state.get("resume_unsubmitted", False) and not cancelled
    source.deferred = (
        set() if cancelled else {tuple(k) for k in state.get("deferred", [])}
    )
    source.reconcile_intents()
    source.poll()
    if source.active:
        raise CoordinationError(
            "Source participant jobs are still active. Wait for them to finish before resubmitting."
        )
    return source


def prepare_revision(pipeline, executor, handle, state, supplied, *, overwrite=False):
    """Preflight a combined cohort manifest and freeze participant retry decisions."""
    if state.get("fatal"):
        raise CoordinationError(state["fatal"])
    _check_mode(pipeline, executor)
    previous = {c["dataset"]["name"]: c for c in state["cohorts"]}
    datasets = {
        name: Dataset._from_snapshot(c["dataset"]) for name, c in previous.items()
    }
    updates = (
        {} if supplied is None else {d.name: d for d in pipeline._prepare_run(supplied)}
    )
    original = list(datasets.values())
    if updates:
        original_manifest = pd.concat(
            [_manifest(c["records"]) for c in previous.values()], ignore_index=True
        )
        if (
            pipeline._snapshot(original, original_manifest).recipe.sha256
            != state["recipe"]
        ):
            raise ValueError("Scientific recipe changed since submission.")
    datasets.update(updates)
    if state.get("named_outputs"):
        pipeline._check_output_names(datasets.values())
    manifests = _revision_manifests(datasets, previous, updates)
    cohorts, recipe = _capture(pipeline, list(datasets.values()), manifests)
    if not updates and recipe != state["recipe"]:
        raise ValueError("Scientific recipe changed since submission.")
    source = _idle_source(
        executor, handle.directory, state, cancelled=handle.cancel_requested
    )
    eligible, inherited, retries, unattempted = [], [], [], []
    for cohort in cohorts:
        name = cohort["dataset"]["name"]
        old = previous.get(name)
        rows = {r["participant_id"]: r for r in old["records"]} if old else {}
        new_rows = {r["participant_id"]: r for r in cohort["records"]}
        if name not in updates and old != cohort:
            raise ValueError(
                f"{name}: saved cohort inputs changed. Supply its updated Dataset."
            )
        paths = (
            _changed_paths(old["inputs"]["recordings"], cohort["inputs"]["recordings"])
            if old
            else set()
        )
        for subject, row in new_rows.items():
            key = (name, subject)
            changed = rows.get(subject) != row or not paths.isdisjoint(
                _record_paths(row)
            )
            # Discovery options may affect processing even if their resolved paths coincide.
            if old and old["dataset"]["options"] != cohort["dataset"]["options"]:
                changed = True
            if (supplied is None or name in updates) and (
                overwrite or changed or source.needs_submission(key)
            ):
                eligible.append(key)
                if not changed and not overwrite:
                    retries.append(key)
            elif key in source.jobs:
                job = source.jobs[key]
                if job.get("validated"):
                    read_attempt(source.tasks[key], row)
                inherited.append(dict(job=job, task=str(source.tasks[key])))
            elif not source.needs_submission(key):
                unattempted.append(key)

    revision = dict(
        source=str(handle.directory),
        source_run=state["run"],
        selected=(
            [name for name in datasets if name in updates]
            if supplied is not None
            else None
        ),
        eligible=eligible,
        retries=retries,
        unattempted=unattempted,
        inherited=inherited,
    )
    return dict(
        version=1,
        named_outputs=state.get("named_outputs", False),
        root=str(pipeline.output_dir),
        in_place=True,
        run=uuid4().hex,
        complete=False,
        resume_unsubmitted=True,
        centralized_logs=True,
        cohorts=cohorts,
        recipe=recipe,
        config=state["config"],
        contract=state["contract"],
        resources=asdict(executor),
        coordinator_options=state["coordinator_options"],
        revision=revision,
    )


class _Progress:
    """Checkpoint counts on the coordinator so notebook polling costs O(cohorts)."""

    def __init__(self, directory, state, jobs, inherited=()):
        self.path = control_file(directory, state["run"], "progress.json")
        self.counts = {
            c["dataset"]["name"]: Counter(not_submitted=len(c["records"]))
            for c in state["cohorts"]
        }
        self.states = {}
        self.dirty = True
        self.updated = time.monotonic()
        for key, job in jobs.items():
            if key in inherited and job.get("validated"):
                self.update(key, "REUSED")
            else:
                self.observe_job(key, job)
        self.flush()

    def observe_job(self, key, job):
        phase = job["state"]
        if phase == "COMPLETED" and job.get("validated") is False:
            phase = "INVALID_OUTPUT"
        self.update(key, phase)

    def update(self, key, state):
        previous = self.states.get(key, "not_submitted")
        current = state.lower()
        if previous != current:
            counts = self.counts[key[0]]
            counts[previous] -= 1
            counts[current] += 1
            self.states[key] = current
            self.dirty = True
        if time.monotonic() - self.updated >= 2:
            self.flush()

    def flush(self):
        if self.dirty:
            _write_json(self.path, self.counts)
            self.dirty = False
        self.updated = time.monotonic()


def existing_handoff(pointer, requested):
    """Reconnect a repeated submit to its original acceptance, including a lost reply."""
    if not pointer.is_file():
        return None
    existing = _read(pointer)
    if existing.get("detached") and not existing.get("submission_rejected"):
        _, existing = latest_pointer(pointer.parent.parent)
        if all(
            existing[key] == requested[key]
            for key in (
                "config",
                "contract",
                "cohorts",
                "resources",
                "recipe",
                "coordinator_options",
            )
        ):
            handle = DetachedRun.open(pointer.parent.parent)
            handle._identity()
            return handle
    return None


def submit_handoff(pipeline, executor, pointer, state, coordinator_time, *, overwrite):
    """Serialize submissions with repairs and replace only an idle extraction."""

    observed = pointer.read_bytes() if pointer.exists() else None
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with _gate(pointer.parent):
        current = pointer.read_bytes() if pointer.exists() else None
        if overwrite and current != observed:
            raise CoordinationError(
                "The run changed during overwrite. Reopen it before retrying."
            )
        previous = None if current is None else json.loads(current)
        handle = None
        if not overwrite:
            existing = existing_handoff(pointer, state)
            if existing is not None:
                return existing
        if previous is not None and not previous.get("submission_rejected"):
            if not overwrite:
                raise CoordinationError(
                    "Use open_run().resubmit(datasets=...) to update this run, "
                    "submit(..., overwrite=True) to restart it, or choose a new output directory."
                )
            if previous.get("version") != 1 or previous["root"] != str(
                pipeline.output_dir
            ):
                raise CoordinationError("Unsupported or relocated SLURM run.")
            if previous.get("detached"):
                handle = DetachedRun.open(pipeline.output_dir).snapshot()
                handle._identity()
                handle.check_recovery()
                previous = _read(handle.directory.parent / "current.json")
        with output_lock(pipeline.output_dir, fresh=not overwrite):
            if previous is not None and not previous.get("submission_rejected"):
                directory = (
                    handle.directory if handle else current_directory(pointer, previous)
                )
                _idle_source(
                    executor,
                    directory,
                    previous,
                    cancelled=handle.cancel_requested if handle else False,
                )
            return handoff(pipeline, executor, pointer, state, coordinator_time)


def handoff(pipeline, executor, pointer, state, coordinator_time):
    state["in_place"] = True
    directory = current_directory(pointer, state)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = DetachedRun(directory, state["run"])
    name = "mgn-c-" + state["run"]
    submission = dict(name=name, started=time.strftime("%Y-%m-%dT%H:%M:%S"), id=None)
    logs = pipeline.output_dir / "logs"
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    submission["log_dir"] = str(logs)
    state["detached"] = True
    inherited = state.get("revision", {}).get("inherited", [])
    jobs = {tuple(e["job"]["key"]): e["job"] for e in inherited}
    _Progress(directory, state, jobs, jobs)
    _write_json(
        handle.file("inputs.json"),
        dict(
            state=state,
            on_error=pipeline.on_error,
            progress=pipeline.progress,
            contract_recipe=(
                pipeline._contract.recipe._json if pipeline._contract else None
            ),
        ),
    )
    with _gate(directory):
        _write_json(handle.file("coordinator.json"), submission)
        previous = _read(pointer) if pointer.exists() else None
        launch = arm_launch(
            directory, state["run"], logs / "coordinator.out", logs / "coordinator.err"
        )
        _write_json(pointer, state)
        argv = [
            "sbatch",
            "--parsable",
            "--no-requeue",
            "--open-mode=truncate",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=1",
            f"--job-name={name}",
            f"--mem={executor.memory}",
            f"--time={coordinator_time}",
            "--output=/dev/null",
            "--error=/dev/null",
        ]
        for key in ("partition", "account"):
            if value := getattr(executor, key):
                argv.append(f"--{key}={value}")
        script = (
            "#!/bin/sh\nexec "
            + shlex.join(
                [
                    *launch,
                    sys.executable,
                    "-m",
                    "meganorm.API._executors.extraction",
                    str(directory),
                ]
            )
            + "\n"
        )
        try:
            result = scheduler._command(argv, input=script)
            if result.returncode:
                message = result.stderr.strip()
                if "batch job submission failed:" in message.lower() and not any(
                    term in message.lower()
                    for term in ("timeout", "timed out", "socket", "communication")
                ):
                    _write_json(
                        handle.file("outcome.json"),
                        dict(state="FAILED", reason=message),
                    )
                    state["submission_rejected"] = True
                    state["complete"] = True
                    _write_json(pointer, previous or state)
                    raise ValueError(f"Coordinator submission rejected: {message}")
                raise CoordinationError(message)
            submission["id"] = _slurm_job_id(result.stdout)
        except RuntimeError as error:
            try:
                submission["id"] = _lookup(name, submission["started"])
            except CoordinationError as uncertain:
                raise CoordinationError(f"{error}. {uncertain}") from error
        _write_json(handle.file("coordinator.json"), submission)
    return DetachedRun(directory)


def _frame_payload(frame):
    values = frame.astype(object).where(frame.notna(), None).to_dict("tight")
    return dict(
        values=values,
        dtypes=list(map(str, frame.dtypes)),
        index_dtype=str(frame.index.dtype),
        range_index=isinstance(frame.index, pd.RangeIndex),
    )


def _frame(payload):
    values = payload["values"]
    index = (
        pd.RangeIndex(len(values["index"]))
        if payload["range_index"]
        else pd.Index(values["index"], dtype=payload["index_dtype"])
    )
    index.name = values["index_names"][0]
    frame = pd.DataFrame(
        values["data"], columns=values["columns"], index=index, dtype=object
    )
    return frame.astype(dict(zip(frame.columns, payload["dtypes"])))


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def _load_result(directory, digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise CoordinationError("Invalid detached result digest.")
    content = (directory / f"result-{digest}.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise CoordinationError("Detached result changed after publication.")
    payload = json.loads(content)
    record = payload["provenance"]
    record["recipe"] = PipelineRecipe(**record["recipe"])
    record["_participant_keys"] = frozenset(record["_participant_keys"])
    manifest = _frame(payload["manifest"])
    manifest["recording_paths"] = manifest.recording_paths.map(
        lambda paths: tuple(map(Path, paths))
    )
    manifest["selected_recording"] = manifest.selected_recording.map(Path)
    return FeatureDataset(
        _frame(payload["data"]),
        tuple(payload["features"]),
        manifest,
        _frame(payload["processing"]),
        payload["summary"],
        Path(payload["root"]),
        {k: Path(v) for k, v in payload["paths"].items()},
        _Provenance(**{k: _tuples(v) for k, v in record.items()}),
    )


class _RunStatus(dict):
    """Keep the mapping API and display per-cohort job counts in notebooks."""

    def _table(self):
        counts = (
            pd.DataFrame.from_dict(self["datasets"], orient="index")
            .fillna(0)
            .astype(int)
        )
        # Keep useful outcome columns consistently visible, including zero failures.
        usual = [
            "not_submitted",
            "submitting",
            "submitted",
            "pending",
            "running",
            "completed",
            "failed",
        ]
        columns = [
            c
            for c in usual
            if c in ("pending", "running", "completed", "failed")
            or (c in counts and counts[c].any())
        ]
        columns.extend(c for c in counts if c not in usual and counts[c].any())
        counts = counts.reindex(columns=columns, fill_value=0)
        counts["total"] = counts.sum(axis=1)
        totals = counts.sum().to_frame().T
        totals.index = ["Total"]
        table = pd.concat([counts, totals])
        table.index.name = "Dataset"
        return table.rename(columns=lambda c: c.replace("_", " ").title())

    def _heading(self):
        heading = f"SLURM coordinator {self['coordinator_job_id'] or '(awaiting confirmation)'} · {self['state']}"
        if self.get("reason"):
            heading += f" — {self['reason']}"
        return heading

    def __str__(self):
        return self._heading() + "\n" + self._table().to_string()

    def _repr_html_(self):
        return f"<p>{escape(self._heading())}</p>" + self._table().to_html()


@dataclass(frozen=True)
class DetachedRun:
    """Monitor, collect, cancel or revise a detached SLURM run."""

    location: Path
    generation: str | None = None

    @classmethod
    def open(cls, output_dir):
        root = Path(output_dir).expanduser().resolve()
        pointer = root / ".meganorm-slurm" / "current.json"
        if not pointer.is_file():
            raise ValueError(f"No detached SLURM run in {root}.")
        handle = cls(pointer.parent / "current")
        handle.snapshot()
        return handle

    @property
    def output_dir(self):
        return self.location.parent.parent

    def snapshot(self):
        if self.generation is not None or self.location.name != "current":
            return self
        pointer, state = latest_pointer(self.output_dir)
        return DetachedRun(current_directory(pointer, state), state["run"])

    @property
    def directory(self):
        return self.snapshot().location

    def file(self, name):
        handle = self.snapshot()
        return control_file(handle.location, handle.generation, name)

    def resubmit(self, *, datasets=None, overwrite=False):
        """Repair this extraction, optionally forcing selected participants to rerun.

        Pass updated Dataset objects to change saved settings. By default, reuse
        validated successes and rerun changed or eligible failed participants.
        With overwrite=True, rerun every participant in the supplied datasets,
        or every saved dataset when datasets is omitted. Other cohorts retain
        their results. Active or unresolved jobs prevent forced replacement.
        """

        if type(overwrite) is not bool:
            raise ValueError("overwrite must be a boolean.")
        # Serialize requests separately from the lock held by a running coordinator.
        store = self.output_dir / ".meganorm-slurm"
        observed = self.snapshot()
        terminal = {"COMPLETED", "FAILED", "CANCELLED"}
        was_active = observed._state()["state"] not in terminal
        with _gate(store):
            handle = self.snapshot()
            state = _read(handle.directory.parent / "current.json")
            inputs = _read(handle.file("inputs.json"))
            pipeline = _saved_pipeline(inputs, self.output_dir)
            supplied = None if datasets is None else pipeline._prepare_run(datasets)
            handle._identity()
            phase = handle._state()["state"]
            if was_active or observed != handle or phase not in terminal:
                if overwrite:
                    raise CoordinationError(
                        "Cannot overwrite an active or changed run. Wait for completion "
                        "or cancel it, then reopen before retrying."
                    )
                _check_active_request(pipeline, state, supplied)
                return self
            handle.check_recovery()
            executor = SlurmExecutor(**{"dataset_wise": True, **state["resources"]})
            with output_lock(self.output_dir):
                repair = prepare_revision(
                    pipeline, executor, handle, state, supplied, overwrite=overwrite
                )
                eligible = repair["revision"]["eligible"]
                completed = handle._state().get("result_sha256")
                aggregate = repair["cohorts"] != state["cohorts"] or (
                    not completed
                    and any(
                        e["job"]["state"] == "COMPLETED"
                        for e in repair["revision"]["inherited"]
                    )
                )
                if not eligible and not aggregate:
                    warnings.warn(
                        "No eligible participants need to run.",
                        UserWarning,
                        stacklevel=2,
                    )
                    return self
                if not state.get("in_place"):
                    _import_logs(handle, state, repair, self.output_dir / "logs")
                if not eligible:
                    _aggregate_only(pipeline, executor, handle, repair)
                    warnings.warn(
                        "Updated the combined result. No participant jobs were needed.",
                        UserWarning,
                        stacklevel=2,
                    )
                    return self
                handoff(
                    pipeline,
                    executor,
                    store / "current.json",
                    repair,
                    repair["coordinator_options"]["time"],
                )
                return self

    @property
    def cancel_requested(self):
        return (self.file("cancel.request")).exists()

    @contextmanager
    def submission_guard(self):
        with _gate(self.directory):
            if self.cancel_requested:
                raise CoordinationError("Detached run cancellation requested.")
            yield

    def _identity(self, *, wait=True):
        path = self.file("coordinator.json")
        job = _read(path)
        if job["id"] is None:
            # The caller may have died after sbatch but before saving the reply.
            with _gate(self.directory, wait=wait):
                job = _read(path)
                if job["id"] is None:
                    job["id"] = _lookup(job["name"], job["started"])
                    _write_json(path, job)
        return job

    def _state(self):
        end = self.file("outcome.json")
        if end.is_file():
            return _read(end)
        try:
            job = self._identity(wait=False)
            scheduler = _scheduler_state(job)
        except BlockingIOError:
            return dict(state="SUBMITTING")
        except CoordinationError as error:
            return dict(state="UNKNOWN", reason=str(error))
        if scheduler in _FAILED_STATES or scheduler == "COMPLETED":
            if end.is_file():
                return _read(end)
            state = (
                "CANCELLED"
                if scheduler == "CANCELLED" or self.cancel_requested
                else "FAILED"
            )
            return dict(
                state=state,
                reason=f"Coordinator {job['id']} ended with {scheduler} without publishing a result.",
            )
        return dict(state="CANCELLING" if self.cancel_requested else scheduler)

    def check_recovery(self):
        if self.cancel_requested and not (self.file("cancel.sent")).exists():
            raise CoordinationError(
                "Run cancellation is incomplete. Call cancel() to finish it."
            )
        phase = self._state()["state"]
        if phase not in {"COMPLETED", "FAILED", "CANCELLED"}:
            raise CoordinationError(
                f"Detached coordinator is {phase}. Use open_run().collect() or cancel()."
            )

    @property
    def log_dir(self):
        """Directory containing the coordinator logs for this run."""
        return Path(_read(self.file("coordinator.json")).get("log_dir", self.directory))

    def _cancellation_counts(self):
        """Read current participant outcomes when the coordinator stops polling."""
        state = _read(self.file("inputs.json"))["state"]
        session = _SlurmRun(
            None,
            self.directory,
            False,
            generation=self.generation if self.directory.name == "current" else None,
        )
        session.restore_revision(state)
        counts = {
            cohort["dataset"]["name"]: Counter(not_submitted=len(cohort["records"]))
            for cohort in state["cohorts"]
        }
        pending = {}
        for key in session.active:
            job = session.jobs[key]
            name = job.get("name", "mgn-" + session.tasks[key].parent.name)
            try:
                job_id = job["id"] or _lookup(name, job["started"])
            except CoordinationError:
                continue
            pending[key] = {"id": job_id, "name": name}
        try:
            live = scheduler._scheduler_states(pending.values())
        except CoordinationError:
            live = {}
        sent = self.file("cancel.sent").is_file()
        for key, job in session.jobs.items():
            phase = job["state"]
            if key in session.active:
                phase = live.get(pending.get(key, {}).get("id"), "UNKNOWN")
                if sent and phase in {
                    "PENDING",
                    "RUNNING",
                    "CONFIGURING",
                    "COMPLETING",
                }:
                    phase = "CANCELLING"
            elif key in session.inherited and job.get("validated"):
                phase = "REUSED"
            elif phase == "COMPLETED" and job.get("validated") is False:
                phase = "INVALID_OUTPUT"
            counts[key[0]]["not_submitted"] -= 1
            counts[key[0]][phase.lower()] += 1
        return counts

    def status(self):
        """Return coordinator state, last recorded participant counts and log paths."""
        if self.generation is None and self.location.name == "current":
            return self.snapshot().status()
        status = self._state()
        counts = (
            self._cancellation_counts()
            if status["state"] == "CANCELLED"
            or (self.cancel_requested and status["state"] != "COMPLETED")
            else _read(self.file("progress.json"))
        )
        job = _read(self.file("coordinator.json"))
        logs = Path(job.get("log_dir", self.directory))
        pattern = (
            "dataset-*/participant-*/attempt-*/stderr.log"
            if "log_dir" in job
            else "*/*/stderr.log"
        )
        return _RunStatus(
            **status,
            coordinator_job_id=job["id"],
            datasets=counts,
            stdout=logs / "coordinator.out",
            stderr=logs / "coordinator.err",
            participant_logs=str(
                logs
                / ("*/*/stderr.log" if self.location.name == "current" else pattern)
            ),
        )

    def publish(self, result):
        # JSON preserves identifiers, doubles and scientific provenance without executable serialization.
        record = asdict(result._provenance)
        record["_participant_keys"] = sorted(record["_participant_keys"])
        payload = dict(
            data=_frame_payload(result.data),
            manifest=_frame_payload(result.manifest),
            processing=_frame_payload(result.processing),
            features=result.feature_names,
            summary=result.summary,
            paths=result.paths,
            root=result.output_dir,
            provenance=record,
        )
        path = self.directory / "result.tmp"
        with path.open("w") as stream:
            json.dump(payload, stream, default=str, allow_nan=False)
        digest = _digest(path)
        path.replace(self.directory / f"result-{digest}.json")
        _write_json(
            self.file("outcome.json"),
            dict(state="COMPLETED", result_sha256=digest),
        )

    def collect(self):
        """Wait without taking ownership of any scheduler job."""
        missing = 0
        while True:
            handle = self.snapshot()
            status = handle._state()
            missing = missing + 1 if status["state"] == "UNKNOWN" else 0
            if missing >= scheduler._MISSING_LIMIT:
                raise CoordinationError(
                    "Coordinator state is unresolved. Check SLURM accounting and collect again."
                )
            if status["state"] == "COMPLETED":
                result = _load_result(handle.directory, status["result_sha256"])
                if self.snapshot() == handle:
                    return result
                continue
            if status["state"] in {"FAILED", "CANCELLED"}:
                raise CoordinationError(
                    f"{status.get('reason', status['state'])} See {self.log_dir / 'coordinator.err'}"
                )
            time.sleep(scheduler._POLL)

    def cancel(self):
        """Close the submission gate and cancel only jobs belonging to this run."""
        if self.generation is None and self.location.name == "current":
            with _gate(self.location.parent):
                return self.snapshot().cancel()
        if (self.file("cancel.sent")).exists() or self._state()["state"] == "COMPLETED":
            return
        (self.file("cancel.request")).touch()
        with _gate(self.directory):
            session = scheduler._SlurmRun(
                None,
                self.directory,
                False,
                generation=(
                    self.snapshot().generation
                    if self.directory.name == "current"
                    else None
                ),
            )
            errors = []
            jobs = []
            for key in session.active:
                job = session.jobs[key]
                name = job.get("name", "mgn-" + session.tasks[key].parent.name)
                try:
                    jobs.append((job["id"] or _lookup(name, job["started"]), name))
                except CoordinationError as error:
                    errors.append(str(error))
            coordinator = _read(self.file("coordinator.json"))
            try:
                if coordinator["id"] is None:
                    coordinator["id"] = _lookup(
                        coordinator["name"], coordinator["started"]
                    )
                    _write_json(self.file("coordinator.json"), coordinator)
                jobs.insert(0, (coordinator["id"], coordinator["name"]))
            except CoordinationError as error:
                errors.append(str(error))
            for job_id, name in jobs:
                try:
                    reply = scheduler._command(["scancel", "--name", name, job_id])
                except CoordinationError as error:
                    errors.append(str(error))
                    continue
                if reply.returncode:
                    try:
                        job_state = _scheduler_state({"name": name, "id": job_id})
                    except CoordinationError:
                        job_state = "UNKNOWN"
                    if job_state not in _FAILED_STATES | {"COMPLETED"}:
                        errors.append(f"{name} ({job_id}): {reply.stderr.strip()}")
            if errors:
                raise CoordinationError("Cancellation incomplete: " + ", ".join(errors))
            (self.file("cancel.sent")).touch()


def _check_active_request(pipeline, state, supplied):

    if supplied is None:
        return
    saved = {c["dataset"]["name"]: c for c in state["cohorts"]}
    for dataset in supplied:
        cohort = saved.get(dataset.name)
        if cohort is None or cohort["dataset"] != _jsonable(_settings(dataset)):
            raise CoordinationError(
                "Conflicting dataset settings while the coordinator is active."
            )
        frame = dataset.discover()
        pipeline._preflight([dataset], frame)
        if cohort["records"] != _jsonable(frame.to_dict("records")) or cohort[
            "inputs"
        ] != _inputs(dataset, frame):
            raise CoordinationError("Dataset inputs differ from the active repair.")
    repair = state.get("revision")
    if repair:
        requested = {d.name for d in supplied}
        outstanding = {key[0] for key in repair["eligible"]}
        omitted_failures = {
            entry["job"]["key"][0]
            for entry in repair["inherited"]
            if not entry["job"].get("validated")
            and entry["job"]["state"] != "CANCELLED"
        }
        newly_selected = requested - set(repair["selected"] or saved)
        if not outstanding <= requested or newly_selected & omitted_failures:
            raise CoordinationError(
                "The requested cohorts conflict with the active repair."
            )


def _aggregate_only(pipeline, executor, parent, state):
    """Commit a metadata-only update after assembling all validated inputs locally."""
    from ..datasets import Dataset

    store = pipeline.output_dir / ".meganorm-slurm"
    handle = DetachedRun(store / "current", state["run"])
    handle.directory.mkdir(parents=True, exist_ok=True)
    state["detached"] = True
    inputs = _read(parent.file("inputs.json"))
    _write_json(handle.file("inputs.json"), {**inputs, "state": state})
    job = _read(parent.file("coordinator.json"))
    _write_json(
        handle.file("coordinator.json"),
        {**job, "log_dir": str(pipeline.output_dir / "logs")},
    )
    datasets = [Dataset._from_snapshot(c["dataset"]) for c in state["cohorts"]]
    manifests = [_manifest(c["records"]) for c in state["cohorts"]]
    pending = store / "aggregate.json"
    try:
        result = _dispatch(
            pipeline, executor, datasets, manifests, pending, state, True
        )
        handle.publish(result)
        handle.file("prepared").touch()
        pending.replace(store / "current.json")
    finally:
        pending.unlink(missing_ok=True)


def _import_logs(handle, state, repair, destination):
    """Copy the selected legacy diagnostics without changing their original files."""

    def copy(old, new):
        if old.is_file():
            new.parent.mkdir(parents=True, exist_ok=True)
            temporary = new.with_name(new.name + ".importing")
            temporary.unlink(missing_ok=True)
            shutil.copy2(old, temporary)
            temporary.replace(new)
            return True
        return False

    for name in ("coordinator.out", "coordinator.err"):
        copy(handle.log_dir / name, destination / name)
    retained = {
        tuple(e["job"]["key"]): e["job"] for e in repair["revision"]["inherited"]
    }
    for key, job in retained.items():
        job["scheduler_log"] = str(participant_dir(destination, key) / "stderr.log")

    # A legacy coordinator could stop before launching a replacement. Find
    # the last participant diagnostics along its recorded lineage in that case.
    seen = set()
    directory = handle.directory
    while True:
        source = scheduler._SlurmRun(None, directory, True)
        source.restore_revision(state)
        for key in source.jobs.keys() - seen:
            logs = participant_dir(destination, key)
            task = source.tasks[key].parent
            files = {
                name: task / name for name in ("stdout.log", "stderr.log", "error.log")
            }
            files["processing.log"] = (
                task
                / "Features"
                / "Saved_outputs"
                / "log_summary"
                / f"subject_{key[1]}_report.log"
            )
            for name, old in files.items():
                if copy(old, logs / name):
                    seen.add(key)
        parent = state.get("revision", {}).get("source")
        if not parent:
            break
        ancestor = Path(parent)
        if ancestor.parent != directory.parents[3] / ".meganorm-slurm":
            raise CoordinationError(
                "Invalid parent directory in legacy SLURM revision."
            )
        directory = ancestor
        state = _read(directory / "inputs.json")["state"]


def _saved_pipeline(inputs, root):
    from meganorm.utils.IO import Config

    from ..pipeline import Pipeline

    state = inputs["state"]
    config = Config.model_validate(state["config"])
    if contract := state["contract"]:
        config._pipeline_contract = _PipelineContract(
            PipelineRecipe(inputs["contract_recipe"]),
            tuple(contract["covariates"]),
            tuple(contract["responses"]),
            tuple(contract["batches"]),
            contract["participant_id"],
            _tuples(contract["units"]),
        )
    return Pipeline(
        config=config,
        output_dir=root,
        on_error=inputs["on_error"],
        progress=inputs["progress"],
    )


def coordinate(directory):
    handle = DetachedRun(directory).snapshot()
    root = directory.parent.parent
    with output_lock(root, wait=True):
        state = _read(directory.parent / "current.json")
        generation = os.environ.get(
            "MEGANORM_COORDINATOR", handle.generation or directory.name
        )
        if (
            state["run"] != generation
            or current_directory(directory.parent / "current.json", state) != directory
        ):
            return
        inputs = _read(handle.file("inputs.json"))
        # SLURM also supplies the ID if the submitting process lost its reply.
        with _gate(directory):
            job = _read(handle.file("coordinator.json"))
            allocation = os.environ.get("SLURM_JOB_ID", "")
            if (
                job["id"] is None
                and allocation.isdigit()
                and os.environ.get("SLURM_JOB_NAME") == job["name"]
            ):
                job["id"] = allocation
                _write_json(handle.file("coordinator.json"), job)
        if (handle.file("claimed")).exists() or handle.cancel_requested:
            return
        (handle.file("claimed")).touch(exist_ok=False)
        try:
            pipeline = _saved_pipeline(inputs, root)
            run_slurm(pipeline, coordinator=generation)
        except BaseException as error:
            _write_json(
                handle.file("outcome.json"),
                dict(
                    state="CANCELLED" if handle.cancel_requested else "FAILED",
                    reason=str(error),
                ),
            )
            raise


if __name__ == "__main__":
    coordinate(Path(sys.argv[1]))
