"""SLURM submission and durable participant-attempt monitoring."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from uuid import uuid4
import re
import shlex
import shutil
import subprocess
import sys
import time as clock

from .executors import Executor
from ._processing import WorkerFailure
from ._worker import prepare_task, _write_json
from meganorm.utils.parallel import _slurm_job_id, _slurm_state, _FAILED_STATES

_TRANSIENT = {"BOOT_FAIL", "NODE_FAIL", "PREEMPTED"}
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
    Submit from a Python environment accessible on the compute nodes.
    """

    partition: str | None = None
    cpus_per_task: int = 1
    memory: str = "8G"
    time: str = "01:00:00"
    max_retries: int = 0
    account: str | None = None

    def __post_init__(self):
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

    def check_environment(self):
        for name in ("sbatch", "sacct", "squeue", "scancel"):
            if not shutil.which(name):
                raise RuntimeError(f"SLURM command unavailable: {name}")

    def execute(self, records, *, worker, config_path, temp_dir):
        from .pipeline import _extract_participant

        if worker is not _extract_participant:
            raise ValueError("SLURM requires the resting-state participant worker.")
        self.check_environment()
        session = _SlurmRun(self, temp_dir.parent / "attempts" / uuid4().hex, False)
        return session.execute(
            records, worker=worker, config_path=config_path, temp_dir=temp_dir
        )


def _command(argv, **kwargs):
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=60, **kwargs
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

    def __init__(self, resources, directory, recovering):
        self.deferred = set()
        self.initial_state = None
        self.resources = resources
        self.directory = directory
        self.recovering = recovering
        self.jobs = {}
        self.tasks = {}
        self.active = set()
        for path in directory.glob("*/*/job.json"):
            job = json.loads(path.read_text())
            key = tuple(job["key"])
            if key not in self.jobs or self.jobs[key]["number"] < job["number"]:
                self.jobs[key] = job
                self.tasks[key] = path.with_name("task.json")
        for key, job in self.jobs.items():
            if job["state"] in {"SUBMITTING", "SUBMITTED"}:
                self.active.add(key)

    def save(self, key, **values):
        job = self.jobs[key]
        job.update(values)
        _write_json(self.tasks[key].with_name("job.json"), job)

    def submit(self, info, config_path):
        key = (info["dataset"], info["participant_id"])
        number = self.jobs.get(key, {}).get("number", 0) + 1
        group = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        task = prepare_task(self.directory / group, info, config_path=config_path)
        self.tasks[key] = task
        resources = self.resources
        self.jobs[key] = dict(
            key=key,
            number=number,
            resources=asdict(resources),
            started=clock.strftime("%Y-%m-%dT%H:%M:%S"),
            id=None,
        )
        self.save(key, state="SUBMITTING")
        name = "mgn-" + task.parent.name
        log_dir = str(task.parent).replace("%", "%%")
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
            f"--output={log_dir}/stdout.log",
            f"--error={log_dir}/stderr.log",
        ]
        for label in ("partition", "account"):
            if value := getattr(resources, label):
                argv.append(f"--{label}={value}")
        script = (
            "#!/bin/sh\nexport MNE_FORCE_SERIAL=true LOKY_MAX_CPU_COUNT=1\n"
            + f"export OMP_NUM_THREADS={resources.cpus_per_task} "
            f"OPENBLAS_NUM_THREADS={resources.cpus_per_task} MKL_NUM_THREADS={resources.cpus_per_task} NUMEXPR_NUM_THREADS={resources.cpus_per_task}\n"
            + "exec "
            + shlex.join([sys.executable, "-m", "meganorm.API._worker", str(task)])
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
            name = "mgn-" + self.tasks[key].parent.name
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
                if len(fields) < 3 or fields[2] != "mgn-" + self.tasks[key].parent.name:
                    continue
                seen.add(key)
                state = _slurm_state(fields[1])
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
        return seen

    def reconcile(self):
        self.reconcile_intents()
        missing = {}
        while self.active:
            seen = self.refresh()
            for key in self.active:
                missing[key] = 0 if key in seen else missing.get(key, 0) + 1
                if missing[key] >= _MISSING_LIMIT:
                    raise CoordinationError(
                        f"No accounting record for job {self.jobs[key]['id']}; recovery can resume later."
                    )
            if self.active:
                clock.sleep(_POLL)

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
        if key in self.jobs:
            self.save(key, validated=accepted)

    def diagnostics(self, info):
        key = (info["dataset"], info["participant_id"])
        job = self.jobs.get(key)
        if not job:
            return {}
        return dict(
            job_id=job["id"],
            attempt=job["number"],
            scheduler_state=job["state"],
            scheduler_log=str(self.tasks[key].with_name("stderr.log")),
        )

    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        missing = {}

        def result_for(info):
            key = (info["dataset"], info["participant_id"])
            if key not in self.jobs:
                raise Unattempted(
                    "Participant was never submitted in the original run."
                )
            while True:
                job = self.jobs[key]
                if key in self.active:
                    seen = self.refresh()
                    missing[key] = 0 if key in seen else missing.get(key, 0) + 1
                    if missing[key] >= _MISSING_LIMIT:
                        raise CoordinationError(
                            f"No accounting record for job {job['id']}."
                        )
                    if key in self.active:
                        clock.sleep(_POLL)
                    continue
                if (
                    job["state"] in _TRANSIENT
                    and not self.recovering
                    and job["number"] <= self.resources.max_retries
                ):
                    self.submit(info, config_path)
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

        try:
            for info in records:
                key = (info["dataset"], info["participant_id"])
                job = self.jobs.get(key)
                if (
                    not self.recovering
                    or (job is None and key in self.deferred)
                    or (
                        job
                        and (
                            job["state"]
                            in (_FAILED_STATES - {"CANCELLED"}) | {"REJECTED", "QUOTA"}
                            or job.get("validated") is False
                            and job["state"] == "COMPLETED"
                        )
                    )
                ):
                    self.submit(info, config_path)
            yield result_for
        except CoordinationError:
            raise
        except BaseException:
            self.cancel()
            raise
