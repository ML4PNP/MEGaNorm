"""Public SLURM workflow using a deterministic scheduler and isolated workers."""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from meganorm.API import Config, Dataset, Pipeline, SlurmExecutor
from meganorm.API import slurm
from meganorm.API._worker import execute_task
from support.pipeline import dataset, worker


class Scheduler:
    def __init__(self, monkeypatch):
        self.jobs = {}
        self.states = []
        self.quota = False
        self.running = set()
        self.hide_once = True
        self.uncertain = False
        monkeypatch.setattr(slurm, "_command", self.command)
        monkeypatch.setattr(slurm, "_POLL", 0)
        monkeypatch.setattr(SlurmExecutor, "check_environment", lambda self: None)

    def command(self, argv, **kwargs):
        result = SimpleNamespace(returncode=0, stdout="", stderr="")
        if argv[0] == "sbatch":
            if self.quota:
                self.quota = False
                result.returncode, result.stderr = 1, "QOSMaxSubmitJobPerUserLimit"
                return result
            script = kwargs["input"]
            path = Path(shlex.split(script.splitlines()[-1])[-1])
            job = str(len(self.jobs) + 1)
            state = self.states.pop(0) if self.states else "COMPLETED"
            self.jobs[job] = (state, path, argv)
            if state == "COMPLETED":
                execute_task(path)
            result.stdout = job + ";cluster"
            if self.uncertain:
                self.uncertain = False
                raise slurm.CoordinationError("Lost reply")
        elif argv[0] == "sacct":
            if "--name" in argv:
                name = argv[argv.index("--name") + 1]
                result.stdout = "".join(
                    f"{j}|{name}\n"
                    for j, (_, p, _) in self.jobs.items()
                    if name == "mgn-" + p.parent.name
                )
            elif self.hide_once:
                self.hide_once = False
            else:
                ids = argv[argv.index("--jobs") + 1].split(",")
                result.stdout = "".join(
                    f"{j}|{'RUNNING' if j in self.running else self.jobs[j][0]}|mgn-{self.jobs[j][1].parent.name}\n"
                    for j in reversed(ids)
                )
        elif argv[0] == "scancel":
            for j in argv[1:]:
                self.running.discard(j)
                _, p, a = self.jobs[j]
                self.jobs[j] = ("CANCELLED", p, a)
        else:
            assert argv[0] == "squeue"
        return result


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    from meganorm.API import pipeline

    def extract(info, **kwargs):
        worker(
            {**info, "recording_paths": (Path(info["selected_recording"]),)}, **kwargs
        )

    monkeypatch.setattr(pipeline, "process_participant", extract)
    scheduler = Scheduler(monkeypatch)
    cohorts = [dataset(tmp_path, name, count=2) for name in ("one", "two")]
    pipe = Pipeline(
        config=Config(apply_source_localization=False), output_dir=tmp_path / "out"
    )
    return scheduler, cohorts, pipe


def test_recover_two_cohorts_selectively(setup_run):
    scheduler, cohorts, pipe = setup_run
    scheduler.states = [
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "COMPLETED",
        "COMPLETED",
        "COMPLETED",
    ]
    scheduler.quota = True
    first = pipe.run(cohorts, executor=SlurmExecutor(max_retries=1))
    assert len(scheduler.jobs) == 5 and len(first.data) == 3
    previous = Path(first.processing.iloc[0].feature_path)
    identity = previous.stat()
    recovered = Pipeline(config=pipe.config, output_dir=pipe.output_dir).rerun(
        executor=SlurmExecutor(memory="16G")
    )
    assert len(scheduler.jobs) == 6 and "--mem=16G" in scheduler.jobs["6"][2]
    serial = Pipeline(
        config=pipe.config, output_dir=pipe.output_dir.parent / "serial"
    ).run(cohorts)
    pd.testing.assert_frame_equal(recovered.data, serial.data)
    assert recovered.feature_names == serial.feature_names
    assert recovered.recipe.to_dict() == serial.recipe.to_dict()
    assert (
        previous.stat().st_ino == identity.st_ino
        and previous.stat().st_mtime_ns == identity.st_mtime_ns
    )
    pipe.rerun()
    assert len(scheduler.jobs) == 6


def test_all_failed_and_exhausted_budget(setup_run):
    scheduler, cohorts, pipe = setup_run
    scheduler.states = ["BOOT_FAIL", "TIMEOUT", "NODE_FAIL"]
    with pytest.raises(RuntimeError, match="All participants failed"):
        pipe.run(cohorts[0], executor=SlurmExecutor(max_retries=1))
    assert len(scheduler.jobs) == 3
    with pytest.raises(RuntimeError, match="rerun"):
        pipe.run(cohorts[0])
    with pytest.raises(ValueError, match="configuration"):
        Pipeline(
            config=Config(apply_source_localization=False, random_state=21),
            output_dir=pipe.output_dir,
        ).rerun()
    assert len(pipe.rerun().data) == 2 and len(scheduler.jobs) == 5


def test_ambiguous_submission_and_changed_metadata(setup_run):
    scheduler, cohorts, pipe = setup_run
    scheduler.uncertain = True
    with pytest.raises(slurm.CoordinationError, match="Lost reply"):
        pipe.run(cohorts[0], executor=SlurmExecutor())
    assert len(scheduler.jobs) == 1
    demo = cohorts[0].demographics
    original = demo.read_bytes()
    demo.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="changed"):
        pipe.rerun()
    demo.write_bytes(original)
    result = pipe.rerun()
    assert list(result.data.index) == ["000"] and len(scheduler.jobs) == 1
    assert result.processing.status.tolist() == ["success", "not_started"]


def test_interrupted_accounting_lock_and_damaged_success(setup_run, monkeypatch):
    from meganorm.API._slurm_run import output_lock

    scheduler, cohorts, pipe = setup_run
    monkeypatch.setattr(slurm, "_MISSING_LIMIT", 1)
    with pytest.raises(slurm.CoordinationError, match="No accounting record"):
        pipe.run(cohorts[0], executor=SlurmExecutor())
    with output_lock(pipe.output_dir):
        with pytest.raises(slurm.CoordinationError, match="Another pipeline"):
            pipe.rerun()
    # Both jobs actually finished before the initial accounting query.
    recovered = pipe.rerun()
    assert len(recovered.data) == len(scheduler.jobs) == 2
    Path(recovered.processing.iloc[0].feature_path).write_text("truncated")
    with pytest.raises(ValueError, match="changed"):
        pipe.rerun()
    assert len(scheduler.jobs) == 2


def test_cancelled_jobs_excluded_from_rerun(setup_run):
    scheduler, cohorts, pipe = setup_run
    scheduler.states = ["CANCELLED", "TIMEOUT"]
    with pytest.raises(RuntimeError, match="All participants failed"):
        pipe.run(cohorts[0], executor=SlurmExecutor())
    result = pipe.rerun()
    assert result.processing.status.tolist() == ["cancelled", "success"]
    assert len(scheduler.jobs) == 3


def test_real_worker_and_recovery_in_new_interpreter(api_cohort, tmp_path, monkeypatch):
    import os

    source, config = api_cohort
    datasets = []
    for index, name in enumerate(("one", "two")):
        root = tmp_path / "input with spaces" / name
        (root / "001").mkdir(parents=True)
        shutil.copyfile(
            next((source.root / f"sub-{index:03}").glob("*.fif")),
            root / "001/001_rest_meg.fif",
        )
        datasets.append(
            Dataset(name=name, root=root, task="rest", extension=".fif", device="MEGIN")
        )
    pipe = Pipeline(config=config, output_dir=tmp_path / "cluster run")

    # Run the submitted batch script and the worker in separate processes.
    bin_dir = tmp_path / "scheduler"
    bin_dir.mkdir()
    shim = bin_dir / "scheduler.py"
    shim.write_text(
        "#!" + sys.executable + "\n" + """import json, shlex, subprocess, sys
from pathlib import Path
name = Path(sys.argv[0]).name
store = Path(__file__).resolve().with_name("jobs.json")
jobs = json.loads(store.read_text()) if store.exists() else {}
if name == "sbatch":
    script = sys.stdin.read()
    task = Path(shlex.split(script.splitlines()[-1])[-1])
    record = json.loads(task.read_text())["record"]
    job_id = str(len(jobs) + 1)
    if record["dataset"] == "two" and "--mem=8G" in sys.argv:
        state = "OUT_OF_MEMORY"
    else:
        with task.with_name("stderr.log").open("w") as err:
            code = subprocess.run(["sh"], input=script, text=True, stderr=err, stdout=err).returncode
        state = "FAILED" if code else "COMPLETED"
    jobs[job_id] = [state, "mgn-" + task.parent.name]
    store.write_text(json.dumps(jobs))
    print(job_id)
elif name == "sacct":
    for job_id in sys.argv[sys.argv.index("--jobs")+1].split(","):
        print("|".join([job_id] + jobs[job_id]))
else:
    sys.exit(1)
"""
    )
    shim.chmod(0o755)
    for name in ("sbatch", "sacct", "scancel", "squeue"):
        (bin_dir / name).symlink_to(shim)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    first = pipe.run(datasets, executor=SlurmExecutor())
    assert first.data.index.tolist() == ["one::001"]
    old_path = Path(first.processing.loc["one::001", "feature_path"])
    before = old_path.stat()
    script = """from pathlib import Path
import sys
from meganorm.API import Config, Pipeline, SlurmExecutor
root=Path(sys.argv[1])
pipeline=Pipeline(config=Config.load(str(root/'config.json')), output_dir=root)
result=pipeline.rerun(executor=SlurmExecutor(memory="16G"))
assert result.data.index.tolist()==['one::001', 'two::001']
"""
    subprocess.run([sys.executable, "-c", script, str(pipe.output_dir)], check=True)
    recovered = pipe.rerun()
    serial = Pipeline(config=config, output_dir=tmp_path / "serial").run(datasets)
    assert (
        recovered.feature_names == serial.feature_names
        and recovered.recipe.to_dict() == serial.recipe.to_dict()
    )
    pd.testing.assert_frame_equal(recovered.data, serial.data, rtol=1e-10, atol=1e-12)
    assert old_path.stat().st_mtime_ns == before.st_mtime_ns
    assert len(json.loads((bin_dir / "jobs.json").read_text())) == 3


def test_fail_fast_cancels_outstanding_and_preserves_unstarted_cohorts(setup_run):
    scheduler, cohorts, pipe = setup_run
    scheduler.states = ["OUT_OF_MEMORY", "COMPLETED"]
    scheduler.running.add("2")
    fast = Pipeline(config=pipe.config, output_dir=pipe.output_dir, on_error="raise")
    with pytest.raises(RuntimeError, match="OUT_OF_MEMORY"):
        fast.run(cohorts, executor=SlurmExecutor())
    assert scheduler.jobs["2"][0] == "CANCELLED" and len(scheduler.jobs) == 2
    # Only the confirmed OOM gets another allocation.
    result = pipe.rerun()
    assert result.data.index.tolist() == ["one::000"]
    assert len(scheduler.jobs) == 3


def test_publication_interruption_reuses_completed_job(setup_run, monkeypatch):
    from meganorm.API import _worker

    scheduler, cohorts, pipe = setup_run

    def unavailable(*args):
        raise OSError("Temporary filesystem failure")

    with monkeypatch.context() as patch:
        patch.setattr(_worker, "publish_attempt", unavailable)
        with pytest.raises(slurm.CoordinationError, match="publish attempt"):
            pipe.run(cohorts[0], executor=SlurmExecutor())
    assert len(pipe.rerun().data) == 2 and len(scheduler.jobs) == 2


def test_quota_defers_remaining_cohorts_without_dropping_subjects(
    setup_run, monkeypatch
):
    scheduler, cohorts, pipe = setup_run
    monkeypatch.setattr(slurm, "_MISSING_LIMIT", 1)
    scheduler.quota = True
    scheduler.hide_once = False
    with pytest.raises(slurm.SubmissionQuota):
        pipe.run(cohorts, executor=SlurmExecutor())
    assert len(scheduler.jobs) == 0
    assert len(pipe.rerun().data) == 4
    assert len(scheduler.jobs) == 4
    pipe.rerun()
    assert len(scheduler.jobs) == 4
