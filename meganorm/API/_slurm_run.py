"""Reconstruct a SLURM run from captured cohort inputs and isolated attempts."""

from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd

from ._slurm_layout import current_directory
from .datasets import Dataset, _NoRecordingsFound
from .executors import SlurmExecutor, _SlurmRun, CoordinationError, SubmissionQuota
from ._worker import _digest, _write_json, read_attempt


@contextmanager
def output_lock(root, *, fresh=False, wait=False):
    """Lock a writable file shared by coordinators, including on NFS."""
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / ".meganorm-slurm" / "current.json"
    if os.name == "posix":
        import fcntl

        legacy = root / ".meganorm-run.lock"
        if legacy.exists():
            handle = legacy.open("a+b")
        else:
            pointer.parent.mkdir(exist_ok=True)
            handle = (pointer.parent / "run.lock").open("a+b")
    else:
        handle = nullcontext()
    with handle:
        if os.name == "posix":
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as error:
                raise CoordinationError(f"Another pipeline is using {root}.") from error
        if (
            fresh
            and pointer.exists()
            and not json.loads(pointer.read_text())["complete"]
        ):
            raise RuntimeError(
                "Use Pipeline.rerun() to recover this SLURM run, or choose another output directory."
            )
        yield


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
            from ._detached import DetachedRun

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
        datasets = [Dataset(**cohort["dataset"]) for cohort in state["cohorts"]]
        manifests = [_manifest(cohort["records"]) for cohort in state["cohorts"]]
    else:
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
        from ._detached import existing_handoff

        state["coordinator_options"] = dict(
            time=coordinator_time, on_error=pipeline.on_error
        )
        existing = existing_handoff(pointer, state)
        if existing is not None:
            return existing
        if pointer.exists() and not json.loads(pointer.read_text()).get(
            "submission_rejected"
        ):
            raise CoordinationError(
                "Use open_run().resubmit() to update this run or choose a new output directory."
            )
    guard = nullcontext() if restoring else output_lock(root, fresh=True)
    with guard:
        if detached:
            from ._detached import handoff

            return handoff(pipeline, executor, pointer, state, coordinator_time)
        result = _dispatch(
            pipeline, executor, datasets, manifests, pointer, state, recovering
        )
        if state.get("detached"):
            from ._detached import DetachedRun

            DetachedRun.open(root).publish(result)
        return result


def _dispatch(pipeline, executor, datasets, manifests, pointer, state, recovering):
    from .pipeline import _FeatureSchemaError, _PipelineCompatibilityError

    directory = current_directory(pointer, state)
    logs = (
        pipeline.output_dir / "logs" / state["run"]
        if state.get("centralized_logs")
        else None
    )
    generation = state["run"] if state.get("in_place") else None
    if generation:
        logs = pipeline.output_dir / "logs"
    session = _SlurmRun(
        executor, directory, recovering, log_dir=logs, generation=generation
    )
    session.restore_revision(state)
    if state.get("detached"):
        from ._detached import DetachedRun, _Progress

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


def prepare_revision(pipeline, executor, handle, state, supplied):
    """Preflight a combined cohort manifest and freeze participant retry decisions."""
    if state.get("fatal"):
        raise CoordinationError(state["fatal"])
    _check_mode(pipeline, executor)
    previous = {c["dataset"]["name"]: c for c in state["cohorts"]}
    datasets = {name: Dataset(**c["dataset"]) for name, c in previous.items()}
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
    manifests = _revision_manifests(datasets, previous, updates)
    cohorts, recipe = _capture(pipeline, list(datasets.values()), manifests)
    if not updates and recipe != state["recipe"]:
        raise ValueError("Scientific recipe changed since submission.")
    source = _SlurmRun(
        executor,
        handle.directory,
        True,
        generation=state["run"] if state.get("in_place") else None,
    )
    source.restore_revision(state)
    # A new request may explicitly retry failures inherited from an earlier revision.
    source.original_jobs.update(source.inherited)
    source.eligible = None
    source.resume_unsubmitted = (
        state.get("resume_unsubmitted", False) and not handle.cancel_requested
    )
    source.deferred = (
        set()
        if handle.cancel_requested
        else {tuple(k) for k in state.get("deferred", [])}
    )
    source.reconcile_intents()
    source.poll()
    if source.active:
        raise CoordinationError(
            "Source participant jobs are still active. Wait for them to finish before resubmitting."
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
                changed or source.needs_submission(key)
            ):
                eligible.append(key)
                if not changed:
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
