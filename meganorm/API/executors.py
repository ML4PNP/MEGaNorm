"""Participant execution for the MEGaNorm pipeline."""

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import logging
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time as clock
from typing import TYPE_CHECKING, Literal, overload
from uuid import uuid4
from urllib.parse import quote

from ._slurm_layout import participant_dir, arm_launch
from ._processing import WorkerFailure
from ._worker import prepare_task, read_attempt, _write_json
from meganorm.utils.parallel import _slurm_job_id, _slurm_state, _FAILED_STATES

if TYPE_CHECKING:
    from ._detached import DetachedRun
    from ._model_run import ModelRun
    from .datasets import Dataset
    from .modeling import NormativeModel
    from .pipeline import Pipeline
    from .results import FeatureDataset


class Executor(ABC):
    """Supply participant results to the pipeline in cohort manifest order."""

    @abstractmethod
    def execute(
        self,
        records: Sequence[dict],
        *,
        worker: Callable,
        config_path: Path,
        temp_dir: Path,
    ) -> AbstractContextManager[Callable[[dict], Path | None]]:
        """Provide a callable that waits for a given manifest record's result.

        Each record identifies one participant and its prepared inputs. Invoke
        the worker with that record, participant_id, config_path and temp_dir.
        The callable returns None for files in temp_dir or an isolated
        attempt's absolute task path for validation and publication. The pipeline requests results in manifest order. Backends
        may run workers concurrently and must clean up outstanding work when
        the context exits early.
        """


class _SerialExecutor(Executor):
    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        def result_for(info):
            worker(
                info,
                participant_id=info["participant_id"],
                config_path=config_path,
                temp_dir=temp_dir,
            )

        yield result_for


_TRANSIENT = {"BOOT_FAIL", "NODE_FAIL", "PREEMPTED"}
_MAX_IN_FLIGHT = 1000  # Coordinator-wide window of accepted, unfinished jobs.
_POLL = 5
_MISSING_LIMIT = 12


class CoordinationError(RuntimeError):
    """The coordinator cannot safely infer a participant outcome."""


class SubmissionQuota(CoordinationError):
    """Confirmed rejection after bounded submission backoff."""


class Unattempted(RuntimeError):
    """A previous run stopped before submitting this participant."""


@dataclass(frozen=True)
class SlurmExecutor(Executor):
    """Run sensor-space resting-state participants on a shared SLURM cluster.

    Resources apply to each participant job. max_retries counts additional
    submissions after confirmed node failures, boot failures or preemptions.
    By default cohorts share a round-robin submission queue. Set dataset_wise
    to finish each cohort before submitting the next.
    Submit from a Python environment accessible on the compute nodes.
    """

    partition: str | None = None
    cpus_per_task: int = 1
    memory: str = "8G"
    time: str = "01:00:00"
    max_retries: int = 0
    account: str | None = None
    dataset_wise: bool = False

    def __post_init__(self):
        if type(self.dataset_wise) is not bool:
            raise ValueError("dataset_wise must be a boolean.")
        for name, minimum in (("cpus_per_task", 1), ("max_retries", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name, pattern in (
            ("memory", r"[1-9]\d*[KMGT]?"),
            ("time", r"(?:\d+-)?\d+(?::\d{1,2}){0,2}"),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(pattern, value, re.I):
                raise ValueError(f"Invalid SLURM {name}.")
        for name in ("partition", "account"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not re.fullmatch(r"[\w.,-]+", value)
            ):
                raise ValueError(f"Invalid SLURM {name}.")

    @overload
    def submit(
        self,
        pipeline: "Pipeline",
        datasets: "Dataset | Sequence[Dataset]",
        *,
        coordinator_time: str | None = None,
        overwrite: bool = False,
    ) -> "DetachedRun": ...

    @overload
    def submit(
        self,
        model: "NormativeModel",
        features: "FeatureDataset",
        *,
        responses: Sequence[str],
        batch_size: int = 1,
        test_data: "FeatureDataset | None" = None,
        train_fraction: float | None = 0.8,
        random_state: int = 42,
        verbosity: str = "normal",
        operation: Literal["fit"] = "fit",
    ) -> "ModelRun": ...

    @overload
    def submit(
        self,
        model: "NormativeModel",
        features: "FeatureDataset",
        *,
        operation: Literal["predict", "transfer", "extend"],
        output_dir: str | Path,
        batch_size: int = 1,
        n_synth_samples: int | None = None,
        verbosity: str = "normal",
    ) -> "ModelRun": ...

    def submit(self, *args, operation="fit", **kwargs):
        """Submit (pipeline, datasets) for extraction or (model, features) for HBR.

        Extraction accepts coordinator_time and overwrite=False. With overwrite,
        restart the complete extraction in its existing run directory using the
        supplied datasets, including previously completed participants. Inputs
        are validated first; active or unresolved jobs prevent replacement.
        Only managed extraction outputs are replaced, never the parent project.
        Without overwrite, an identical submission reconnects to its run and
        changed settings require open_run().resubmit(datasets=...) or a new
        output directory. Fitting requires responses and
        accepts batch_size, test_data, train_fraction, random_state and verbosity
        ("quiet", "normal", or "debug") for worker console output.
        For a fitted HBR model, operation="predict", "transfer", or "extend"
        accepts features and a new output_dir. All fitted responses are processed
        in batches of at most batch_size IDPs. Extension also accepts
        n_synth_samples. Collection returns PredictionResults for prediction,
        a NormativeModel for transfer/extension, or (model, results) for fitting.
        Validation precedes submission. Workers use a snapshot of the model and
        features; later edits to the caller's objects do not change the run.
        All handles can be reopened using the original run output directory.
        """
        from .modeling import NormativeModel
        from .pipeline import Pipeline

        target = args[0] if args else kwargs.get("pipeline", kwargs.get("model"))
        if isinstance(target, Pipeline):
            if operation != "fit":
                raise ValueError(
                    "operation applies only to NormativeModel submissions."
                )
            return self._submit_pipeline(*args, **kwargs)
        if isinstance(target, NormativeModel):
            if operation != "fit":
                from ._model_operations import submit_operation

                return submit_operation(self, *args, operation=operation, **kwargs)
            from ._model_run import submit_fit

            return submit_fit(self, *args, **kwargs)
        raise TypeError(
            "submit() expects a Pipeline or NormativeModel as its first argument."
        )

    def _submit_pipeline(
        self, pipeline, datasets, *, coordinator_time=None, overwrite=False
    ):
        from ._slurm_run import run_slurm

        if type(overwrite) is not bool:
            raise ValueError("overwrite must be a boolean.")
        deadline = (
            self.time
            if coordinator_time is None
            else replace(self, time=coordinator_time).time
        )
        return run_slurm(
            pipeline,
            pipeline._prepare_run(datasets),
            self,
            detached=True,
            coordinator_time=deadline,
            overwrite=overwrite,
        )

    @staticmethod
    def open_run(output_dir):
        """Reopen extraction, fitting, prediction, transfer or extension by directory."""
        from ._detached import DetachedRun

        root = Path(output_dir).expanduser().resolve()
        if (root / ".meganorm-fit").exists():
            if (root / ".meganorm-slurm" / "current.json").is_file():
                raise ValueError(
                    f"Ambiguous run directory contains both extraction and model checkpoints: {root}"
                )
            from ._model_run import ModelRun

            return ModelRun.open(root)
        return DetachedRun.open(root)

    def check_environment(self):
        for name in ("sbatch", "sacct", "squeue", "scancel"):
            if not shutil.which(name):
                raise RuntimeError(f"SLURM command unavailable: {name}")

    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        from .pipeline import _extract_participant

        if worker is not _extract_participant:
            raise ValueError("SLURM requires the resting-state participant worker.")
        self.check_environment()
        session = _SlurmRun(self, temp_dir.parent / "attempts" / uuid4().hex, False)
        with (
            session.manage_jobs(),
            session.execute(
                records, worker=worker, config_path=config_path, temp_dir=temp_dir
            ) as result_for,
        ):
            yield result_for


def _command(argv, *, timeout=60, **kwargs):
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, **kwargs
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CoordinationError(
            f"Could not confirm {argv[0]} outcome: {error}"
        ) from error


def _query(argv):
    for attempt in range(_MISSING_LIMIT):
        try:
            result = _command(argv)
            if not result.returncode:
                return result.stdout
            reason = result.stderr.strip()
        except CoordinationError as error:
            reason = str(error)
        if attempt + 1 < _MISSING_LIMIT:
            clock.sleep(_POLL)
    raise CoordinationError(f"{argv[0]} query failed: {reason}")


class _SlurmRun(Executor):
    """One coordinator under the output-directory lock."""

    def __init__(
        self, resources, directory, recovering, *, log_dir=None, generation=None
    ):
        self.generation = generation
        self.log_dir = log_dir
        self.progress_observer = None
        self.submission_guard = nullcontext
        self.deferred = set()
        self.resume_unsubmitted = False
        self.revision_retries = set()
        self.unattempted = set()
        self.eligible = None
        self.inherited = set()
        self.pending = OrderedDict()
        self.missing = {}
        self.shared_queue = False
        self.initial_state = None
        self.resources = resources
        self.directory = directory
        self.recovering = recovering
        self.jobs = {}
        self.tasks = {}
        self.active = set()
        pattern = "participants/*/*/job.json" if generation else "*/*/job.json"
        for path in directory.glob(pattern):
            job = json.loads(path.read_text())
            if generation and job.get("generation") != generation:
                continue
            key = tuple(job["key"])
            if key not in self.jobs or self.jobs[key]["number"] < job["number"]:
                self.jobs[key] = job
                self.tasks[key] = path.with_name("task.json")
        for key, job in self.jobs.items():
            if job["state"] in {"SUBMITTING", "SUBMITTED"}:
                self.active.add(key)

        self.original_jobs = set(self.jobs) if recovering else set()

    def restore_revision(self, state):
        """Overlay immutable source attempts with jobs owned by this revision."""
        if revision := state.get("revision"):
            self.unattempted = {tuple(key) for key in revision["unattempted"]}
            self.revision_retries = {tuple(key) for key in revision["retries"]}
            self.eligible = {tuple(key) for key in revision["eligible"]}
            for entry in revision["inherited"]:
                job = entry["job"]
                key = tuple(job["key"])
                if key not in self.jobs:
                    self.jobs[key] = job.copy()
                    self.tasks[key] = Path(entry["task"])
                    self.inherited.add(key)

    def save(self, key, **values):
        job = self.jobs[key]
        job.update(values)
        _write_json(self.tasks[key].with_name("job.json"), job)
        if self.progress_observer is not None:
            self.progress_observer.observe_job(key, job)

    def submit(self, info, config_path):
        with self.submission_guard():
            self._submit(info, config_path)

    def _attempt_logs(self, task, key, number):
        if self.log_dir is None:
            return task.parent

        def component(label):
            encoded = quote(label, safe="")
            if len(encoded) > 160:
                return encoded[:96] + "-" + hashlib.sha256(label.encode()).hexdigest()
            return encoded

        self.log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = (
            self.log_dir
            / ("dataset-" + component(key[0]))
            / ("participant-" + component(key[1]))
            / f"attempt-{number}"
        )
        # A coordinator can stop after preparing a task and before recording its number.
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("stdout.log", "stderr.log", "error.log"):
            (task.parent / name).symlink_to(directory / name)
        summary = task.parent / "Features" / "Saved_outputs" / "log_summary"
        summary.mkdir(parents=True)
        (summary / f"subject_{key[1]}_report.log").symlink_to(
            directory / "processing.log"
        )
        return directory

    def _submit(self, info, config_path):
        key = (info["dataset"], info["participant_id"])
        self.original_jobs.discard(key)
        self.missing.pop(key, None)
        number = self.jobs.get(key, {}).get("number", 0) + 1
        launch = []
        if self.generation:
            token = uuid4().hex
            name = "mgn-" + token
            logs = participant_dir(self.log_dir, key)
            logs.mkdir(parents=True, exist_ok=True)
            directory = participant_dir(self.directory / "participants", key)
            launch = arm_launch(
                directory,
                token,
                logs / "stdout.log",
                logs / "stderr.log",
                participant=True,
            )
            task = prepare_task(
                directory, info, config_path=config_path, token=token, logs=logs
            )
            task.with_name("result.json").unlink(missing_ok=True)
            for filename in ("stderr.log", "stdout.log", "error.log"):
                link = directory / filename
                if not link.is_symlink():
                    link.symlink_to(logs / filename)
        else:
            group = hashlib.sha256(json.dumps(key).encode()).hexdigest()
            task = prepare_task(self.directory / group, info, config_path=config_path)
            logs = self._attempt_logs(task, key, number)
            name = "mgn-" + task.parent.name
        self.tasks[key] = task
        resources = self.resources
        self.jobs[key] = dict(
            key=key,
            scheduler_log=str(logs / "stderr.log"),
            name=name,
            generation=self.generation,
            number=number,
            resources=asdict(resources),
            started=clock.strftime("%Y-%m-%dT%H:%M:%S"),
            id=None,
        )
        self.save(key, state="SUBMITTING")
        log_dir = str(logs).replace("%", "%%")
        argv = [
            "sbatch",
            "--parsable",
            "--no-requeue",
            "--nodes=1",
            "--ntasks=1",
            f"--chdir={task.parent}",
            f"--job-name={name}",
            f"--cpus-per-task={resources.cpus_per_task}",
            f"--mem={resources.memory}",
            f"--time={resources.time}",
            (
                "--output=/dev/null"
                if self.generation
                else f"--output={log_dir}/stdout.log"
            ),
            "--error=/dev/null" if self.generation else f"--error={log_dir}/stderr.log",
        ]
        for label in ("partition", "account"):
            if value := getattr(resources, label):
                argv.append(f"--{label}={value}")
        script = (
            "#!/bin/sh\nexport MNE_FORCE_SERIAL=true LOKY_MAX_CPU_COUNT=1\n"
            + f"export OMP_NUM_THREADS={resources.cpus_per_task} "
            f"OPENBLAS_NUM_THREADS={resources.cpus_per_task} MKL_NUM_THREADS={resources.cpus_per_task} NUMEXPR_NUM_THREADS={resources.cpus_per_task}\n"
            + "exec "
            + shlex.join(
                [*launch, sys.executable, "-m", "meganorm.API._worker", str(task)]
            )
            + "\n"
        )
        for attempt in range(_MISSING_LIMIT):
            result = _command(argv, input=script)
            if result.returncode == 0:
                try:
                    job_id = _slurm_job_id(result.stdout)
                except RuntimeError as error:
                    raise CoordinationError(
                        f"Unconfirmed submission {name}: {error}"
                    ) from error
                self.save(key, id=job_id, state="SUBMITTED")
                self.active.add(key)
                return
            reason = result.stderr.strip()
            if not any(
                term in reason.lower()
                for term in (
                    "submitjoblimit",
                    "maxsubmitjob",
                    "maximum number of jobs",
                    "job submit limit",
                )
            ):
                # A transport failure may happen after the controller accepted the job.
                if "batch job submission failed:" not in reason.lower() or any(
                    term in reason.lower()
                    for term in ("socket", "timeout", "timed out", "communication")
                ):
                    raise CoordinationError(f"Unconfirmed submission {name}: {reason}")
                self.save(key, state="REJECTED", reason=reason)
                return
            if attempt + 1 < _MISSING_LIMIT:
                clock.sleep(_POLL)
        self.save(key, state="QUOTA", reason=reason)
        raise SubmissionQuota(f"Submission quota still active for {key}: {reason}")

    def reconcile_intents(self):
        for key in list(self.active):
            job = self.jobs[key]
            if job["id"] is not None:
                continue
            name = job.get("name", "mgn-" + self.tasks[key].parent.name)
            lines = _query(
                [
                    "sacct",
                    "-nXP",
                    "-S",
                    job["started"],
                    "--name",
                    name,
                    "--format=JobIDRaw,JobName%64",
                ]
            )
            ids = {
                fields[0]
                for line in lines.splitlines()
                if len(fields := line.split("|")) >= 2
                and fields[1] == name
                and fields[0].isdigit()
            }
            if len(ids) != 1:
                raise CoordinationError(
                    f"Unconfirmed submission {name}; inspect SLURM accounting before retrying."
                )
            self.save(key, id=ids.pop(), state="SUBMITTED")

    def refresh(self):
        keys = list(self.active)
        seen = set()
        for i in range(0, len(keys), 200):
            batch = {self.jobs[k]["id"]: k for k in keys[i : i + 200]}
            output = _query(
                [
                    "sacct",
                    "-nXP",
                    "--jobs",
                    ",".join(batch),
                    "--format=JobIDRaw,State,JobName%64",
                ]
            )
            for line in output.splitlines():
                fields = line.split("|")
                if len(fields) < 2 or fields[0] not in batch or not fields[1].strip():
                    continue
                key = batch[fields[0]]
                if len(fields) < 3 or fields[2] != self.jobs[key].get(
                    "name", "mgn-" + self.tasks[key].parent.name
                ):
                    continue
                seen.add(key)
                state = _slurm_state(fields[1])
                if self.progress_observer is not None:
                    self.progress_observer.update(key, state)
                if state in _FAILED_STATES or state == "COMPLETED":
                    if (
                        state in _TRANSIENT
                        and _query(
                            ["squeue", "-h", "--name", fields[2], "-o", "%i"]
                        ).strip()
                    ):
                        continue
                    self.save(key, state=state)
                    self.active.discard(key)
        if self.progress_observer is not None:
            self.progress_observer.flush()
        return seen

    def poll(self):
        seen = self.refresh()
        for key in self.active:
            self.missing[key] = 0 if key in seen else self.missing.get(key, 0) + 1
            if self.missing[key] >= _MISSING_LIMIT:
                raise CoordinationError(
                    f"No accounting record for job {self.jobs[key]['id']}; recovery can resume later."
                )

    @contextmanager
    def manage_jobs(self):
        try:
            yield
        except CoordinationError:
            raise
        except BaseException:
            self.cancel()
            raise

    def cancel(self):
        ids = [self.jobs[k]["id"] for k in self.active if self.jobs[k]["id"]]
        for i in range(0, len(ids), 200):
            try:
                reply = _command(["scancel", *ids[i : i + 200]])
                if reply.returncode:
                    raise CoordinationError(reply.stderr.strip())
            except CoordinationError as error:
                logging.getLogger(__name__).warning(
                    "Could not confirm cancellation of jobs %s: %s",
                    ids[i : i + 200],
                    error,
                )

    def outcome(self, info, accepted):
        key = (info["dataset"], info["participant_id"])
        if key in self.jobs and key not in self.inherited:
            self.save(key, validated=accepted)

    def publication_registry(self, info):
        key = (info["dataset"], info["participant_id"])
        return participant_dir(self.directory / "participants", key) / "published.json"

    def diagnostics(self, info):
        key = (info["dataset"], info["participant_id"])
        job = self.jobs.get(key)
        if not job:
            return {}
        diagnostics = dict(
            job_id=job["id"],
            attempt=job["number"],
            scheduler_state=job["state"],
            scheduler_log=job.get(
                "scheduler_log", str(self.tasks[key].with_name("stderr.log"))
            ),
        )

        if self.generation:
            logs = participant_dir(self.log_dir, key)
            processing = logs / "processing.log"
            diagnostics["log_path"] = str(
                processing if processing.exists() else logs / "stderr.log"
            )
        return diagnostics

    def needs_submission(self, key):
        if self.eligible is not None and key not in self.eligible:
            return False
        job = self.jobs.get(key)
        if job is None:
            return key not in self.unattempted and (
                not self.recovering or self.resume_unsubmitted or key in self.deferred
            )
        if key not in self.original_jobs or key in self.active:
            return False
        if job["state"] == "COMPLETED" and "validated" not in job:
            info = {"dataset": key[0], "participant_id": key[1]}
            try:
                read_attempt(self.tasks[key], info)
            except (OSError, ValueError, KeyError, WorkerFailure):
                return True
        return (
            job["state"] in (_FAILED_STATES - {"CANCELLED"}) | {"REJECTED", "QUOTA"}
            or job["state"] == "COMPLETED"
            and job.get("validated") is False
        )

    def enqueue(self, records, config_path):
        for info in records:
            key = (info["dataset"], info["participant_id"])
            if self.needs_submission(key):
                self.pending[key] = (info, config_path)

    def fill_window(self):
        while self.pending and len(self.active) < _MAX_IN_FLIGHT:
            _, (info, config_path) = self.pending.popitem(last=False)
            self.submit(info, config_path)
        if self.progress_observer is not None:
            self.progress_observer.flush()

    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        if not self.shared_queue:
            self.enqueue(records, config_path)
        self.fill_window()

        def result_for(info):
            key = (info["dataset"], info["participant_id"])
            while True:
                if key in self.active or key in self.pending:
                    self.poll()
                    self.fill_window()
                    if key in self.active or key in self.pending:
                        clock.sleep(_POLL)
                    continue
                if key not in self.jobs:
                    raise Unattempted(
                        "Participant was never submitted in the original run."
                    )
                job = self.jobs[key]
                if self.needs_submission(key) or (
                    job["state"] in _TRANSIENT
                    and key not in self.revision_retries
                    and key not in self.inherited
                    and not self.recovering
                    and job["number"] <= self.resources.max_retries
                ):
                    self.pending[key] = (info, config_path)
                    self.pending.move_to_end(key, last=False)
                    self.fill_window()
                    continue
                if job["state"] == "COMPLETED" or (
                    job["state"] == "FAILED"
                    and self.tasks[key].with_name("result.json").exists()
                    and json.loads(
                        self.tasks[key].with_name("result.json").read_text()
                    ).get("status")
                    == "failed"
                ):
                    return self.tasks[key]
                raise WorkerFailure(
                    {
                        "error_type": job["state"],
                        "error_message": job.get(
                            "reason", f"SLURM job {job['id']}: {job['state']}"
                        ),
                    },
                    self.tasks[key].with_name("stderr.log"),
                )

        yield result_for
