"""SLURM-owned coordination for notebook submissions on a shared filesystem."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from html import escape
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time

import pandas as pd

from . import executors
from ._provenance import PipelineRecipe, _PipelineContract, _Provenance
from ._slurm_run import output_lock, run_slurm
from ._worker import _write_json, _digest
from .executors import CoordinationError
from .results import FeatureDataset
from meganorm.utils.parallel import _FAILED_STATES, _slurm_job_id, _slurm_state


def _read(path):
    return json.loads(path.read_text())


@contextmanager
def _gate(directory, *, wait=True):
    import fcntl

    with (directory / "submission.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def _lookup(name, since):
    """Match the exact unique submission name, including jobs still in the queue."""
    ids = set()
    for argv in (
        ["squeue", "-h", "--name", name, "-o", "%i|%j"],
        ["sacct", "-nXP", "-S", since, "--name", name, "--format=JobIDRaw,JobName%64"],
    ):
        try:
            result = executors._command(argv, timeout=3)
        except CoordinationError:
            continue
        if result.returncode:
            continue
        for line in result.stdout.splitlines():
            fields = line.split("|")
            if len(fields) >= 2 and fields[0].isdigit() and fields[1] == name:
                ids.add(fields[0])
    if len(ids) != 1:
        raise CoordinationError(
            f"Unconfirmed SLURM submission {name}. Check accounting and reopen this run."
        )
    return ids.pop()


class _Progress:
    """Checkpoint counts on the coordinator so notebook polling costs O(cohorts)."""

    def __init__(self, directory, state, jobs):
        self.path = directory / "progress.json"
        self.counts = {
            c["dataset"]["name"]: Counter(not_submitted=len(c["records"]))
            for c in state["cohorts"]
        }
        self.states = {}
        self.dirty = True
        self.updated = time.monotonic()
        for key, job in jobs.items():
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
            handle = DetachedRun(pointer.parent / existing["run"])
            handle._identity()
            return handle
    return None


def handoff(pipeline, executor, pointer, state, coordinator_time):
    directory = pointer.parent / state["run"]
    directory.mkdir(mode=0o700, parents=True)
    handle = DetachedRun(directory)
    name = "mgn-c-" + directory.name
    submission = dict(name=name, started=time.strftime("%Y-%m-%dT%H:%M:%S"), id=None)
    logs = pipeline.output_dir / "logs" / state["run"]
    logs.mkdir(mode=0o700, parents=True)
    submission["log_dir"] = str(logs)
    state["detached"] = True
    inherited = state.get("revision", {}).get("inherited", [])
    _Progress(directory, state, {tuple(e["job"]["key"]): e["job"] for e in inherited})
    _write_json(
        directory / "inputs.json",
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
        _write_json(directory / "coordinator.json", submission)
        _write_json(pointer, state)
        path = str(logs).replace("%", "%%")
        argv = [
            "sbatch",
            "--parsable",
            "--no-requeue",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=1",
            f"--job-name={name}",
            f"--mem={executor.memory}",
            f"--time={coordinator_time}",
            f"--output={path}/coordinator.out",
            f"--error={path}/coordinator.err",
        ]
        for key in ("partition", "account"):
            if value := getattr(executor, key):
                argv.append(f"--{key}={value}")
        script = (
            "#!/bin/sh\nexec "
            + shlex.join(
                [sys.executable, "-m", "meganorm.API._detached", str(directory)]
            )
            + "\n"
        )
        try:
            result = executors._command(argv, input=script)
            if result.returncode:
                message = result.stderr.strip()
                if "batch job submission failed:" in message.lower() and not any(
                    term in message.lower()
                    for term in ("timeout", "timed out", "socket", "communication")
                ):
                    _write_json(
                        directory / "outcome.json", dict(state="FAILED", reason=message)
                    )
                    state["submission_rejected"] = True
                    state["complete"] = True
                    _write_json(pointer, state)
                    raise ValueError(f"Coordinator submission rejected: {message}")
                raise CoordinationError(message)
            submission["id"] = _slurm_job_id(result.stdout)
        except RuntimeError as error:
            try:
                submission["id"] = _lookup(name, submission["started"])
            except CoordinationError as uncertain:
                raise CoordinationError(f"{error}. {uncertain}") from error
        _write_json(directory / "coordinator.json", submission)
    return handle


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

    directory: Path

    @classmethod
    def open(cls, output_dir):
        store = Path(output_dir).expanduser().resolve() / ".meganorm-slurm"
        pointer = store / "current.json"
        if not pointer.is_file() or not (state := _read(pointer)).get("detached"):
            raise ValueError(f"No detached SLURM run in {output_dir}.")
        run_id = state["run"]
        if (
            state.get("version") != 1
            or state["root"] != str(store.parent)
            or len(run_id) != 32
            or any(c not in "0123456789abcdef" for c in run_id)
        ):
            raise CoordinationError("Unsupported or relocated detached SLURM run.")
        return cls(store / run_id)

    @property
    def output_dir(self):
        """Shared output directory to pass to SlurmExecutor.open_run()."""
        return self.directory.parent.parent

    def resubmit(self, *, datasets=None):
        """Submit a detached revision using saved inputs or updated named cohorts."""
        from ._slurm_run import prepare_revision

        self.check_recovery()
        with output_lock(self.output_dir):
            state = _read(self.directory.parent / "current.json")
            if state["run"] != self.directory.name:
                raise CoordinationError("The source run has been superseded.")
            inputs = _read(self.directory / "inputs.json")
            pipeline = _saved_pipeline(inputs, self.output_dir)
            executor = executors.SlurmExecutor(
                **{"dataset_wise": True, **state["resources"]}
            )
            revision = prepare_revision(pipeline, executor, self, state, datasets)
            pointer = pipeline.output_dir / ".meganorm-slurm" / "current.json"
            existing = existing_handoff(pointer, revision)
            if existing is not None:
                return existing
            with output_lock(pipeline.output_dir, fresh=True):
                return handoff(
                    pipeline,
                    executor,
                    pointer,
                    revision,
                    revision["coordinator_options"]["time"],
                )

    @property
    def cancel_requested(self):
        return (self.directory / "cancel.request").exists()

    @contextmanager
    def submission_guard(self):
        with _gate(self.directory):
            if self.cancel_requested:
                raise CoordinationError("Detached run cancellation requested.")
            yield

    def _identity(self, *, wait=True):
        path = self.directory / "coordinator.json"
        job = _read(path)
        if job["id"] is None:
            # The caller may have died after sbatch but before saving the reply.
            with _gate(self.directory, wait=wait):
                job = _read(path)
                if job["id"] is None:
                    job["id"] = _lookup(job["name"], job["started"])
                    _write_json(path, job)
        return job

    def _scheduler_state(self, job):
        result = executors._command(
            [
                "sacct",
                "-nXP",
                "--jobs",
                job["id"],
                "--format=JobIDRaw,State,JobName%64",
            ],
            timeout=3,
        )
        for line in result.stdout.splitlines():
            fields = line.split("|")
            if (
                len(fields) >= 3
                and fields[0] == job["id"]
                and fields[2] == job["name"]
                and fields[1]
            ):
                return _slurm_state(fields[1])
        queue = executors._command(
            ["squeue", "-h", "--jobs", job["id"], "-o", "%i|%T|%j"], timeout=3
        )
        for line in queue.stdout.splitlines():
            fields = line.split("|")
            if len(fields) == 3 and fields[0] == job["id"] and fields[2] == job["name"]:
                return _slurm_state(fields[1])
        return "UNKNOWN"

    def _state(self):
        end = self.directory / "outcome.json"
        if end.is_file():
            return _read(end)
        try:
            job = self._identity(wait=False)
            scheduler = self._scheduler_state(job)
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
        if self.cancel_requested and not (self.directory / "cancel.sent").exists():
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
        return Path(
            _read(self.directory / "coordinator.json").get("log_dir", self.directory)
        )

    def status(self):
        """Return coordinator state, last recorded participant counts and log paths."""
        counts = _read(self.directory / "progress.json")
        status = self._state()
        job = _read(self.directory / "coordinator.json")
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
            participant_logs=str(logs / pattern),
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
            self.directory / "outcome.json",
            dict(state="COMPLETED", result_sha256=digest),
        )

    def collect(self):
        """Wait without taking ownership of any scheduler job."""
        missing = 0
        while True:
            status = self._state()
            missing = missing + 1 if status["state"] == "UNKNOWN" else 0
            if missing >= executors._MISSING_LIMIT:
                raise CoordinationError(
                    "Coordinator state is unresolved. Check SLURM accounting and collect again."
                )
            if status["state"] == "COMPLETED":
                return _load_result(self.directory, status["result_sha256"])
            if status["state"] in {"FAILED", "CANCELLED"}:
                raise CoordinationError(
                    f"{status.get('reason', status['state'])} See {self.log_dir / 'coordinator.err'}"
                )
            time.sleep(executors._POLL)

    def cancel(self):
        """Close the submission gate and cancel only jobs belonging to this run."""
        if (self.directory / "cancel.sent").exists() or self._state()[
            "state"
        ] == "COMPLETED":
            return
        (self.directory / "cancel.request").touch()
        with _gate(self.directory):
            session = executors._SlurmRun(None, self.directory, False)
            errors = []
            jobs = []
            for key in session.active:
                job = session.jobs[key]
                name = "mgn-" + session.tasks[key].parent.name
                try:
                    jobs.append((job["id"] or _lookup(name, job["started"]), name))
                except CoordinationError as error:
                    errors.append(str(error))
            coordinator = _read(self.directory / "coordinator.json")
            try:
                if coordinator["id"] is None:
                    coordinator["id"] = _lookup(
                        coordinator["name"], coordinator["started"]
                    )
                    _write_json(self.directory / "coordinator.json", coordinator)
                jobs.insert(0, (coordinator["id"], coordinator["name"]))
            except CoordinationError as error:
                errors.append(str(error))
            for job_id, name in jobs:
                try:
                    reply = executors._command(["scancel", "--name", name, job_id])
                except CoordinationError as error:
                    errors.append(str(error))
                    continue
                if reply.returncode:
                    try:
                        job_state = self._scheduler_state({"name": name, "id": job_id})
                    except CoordinationError:
                        job_state = "UNKNOWN"
                    if job_state not in _FAILED_STATES | {"COMPLETED"}:
                        errors.append(f"{name} ({job_id}): {reply.stderr.strip()}")
            if errors:
                raise CoordinationError("Cancellation incomplete: " + ", ".join(errors))
            (self.directory / "cancel.sent").touch()


def _saved_pipeline(inputs, root):
    from .pipeline import Pipeline
    from meganorm.utils.IO import Config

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
    handle = DetachedRun(directory)
    root = directory.parent.parent
    inputs = _read(directory / "inputs.json")
    with output_lock(root, wait=True):
        # SLURM also supplies the ID if the submitting process lost its reply.
        with _gate(directory):
            job = _read(directory / "coordinator.json")
            allocation = os.environ.get("SLURM_JOB_ID", "")
            if (
                job["id"] is None
                and allocation.isdigit()
                and os.environ.get("SLURM_JOB_NAME") == job["name"]
            ):
                job["id"] = allocation
                _write_json(directory / "coordinator.json", job)
        if (directory / "claimed").exists() or handle.cancel_requested:
            return
        (directory / "claimed").touch(exist_ok=False)
        try:
            pipeline = _saved_pipeline(inputs, root)
            run_slurm(pipeline, coordinator=directory.name)
        except BaseException as error:
            _write_json(
                directory / "outcome.json",
                dict(
                    state="CANCELLED" if handle.cancel_requested else "FAILED",
                    reason=str(error),
                ),
            )
            raise


if __name__ == "__main__":
    coordinate(Path(sys.argv[1]))
