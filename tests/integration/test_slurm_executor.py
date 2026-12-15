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
from meganorm.API._executors import scheduler as executors
from meganorm.API._executors.worker import execute_task
from support.pipeline import FEATURE, dataset, worker


class Scheduler:
    def __init__(self, monkeypatch):
        self.jobs = {}
        self.states = []
        self.quota = False
        self.running = set()
        self.hide_once = True
        self.uncertain = False
        monkeypatch.setattr(executors, "_command", self.command)
        monkeypatch.setattr(executors, "_POLL", 0)
        monkeypatch.setattr(SlurmExecutor, "check_environment", lambda self: None)

    def name(self, job):
        return next(
            a.split("=", 1)[1] for a in self.jobs[job][2] if a.startswith("--job-name=")
        )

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
                try:
                    execute_task(path)
                except ValueError:
                    self.jobs[job] = ("FAILED", path, argv)
            result.stdout = job + ";cluster"
            if self.uncertain:
                self.uncertain = False
                raise executors.CoordinationError("Lost reply")
        elif argv[0] == "sacct":
            if "--name" in argv:
                name = argv[argv.index("--name") + 1]
                result.stdout = "".join(
                    f"{j}|{name}\n"
                    for j, (_, p, _) in self.jobs.items()
                    if name == self.name(j)
                )
            elif self.hide_once:
                self.hide_once = False
            else:
                ids = argv[argv.index("--jobs") + 1].split(",")
                if any(j not in self.jobs for j in ids):
                    return result
                result.stdout = "".join(
                    f"{j}|{'RUNNING' if j in self.running else self.jobs[j][0]}|{self.name(j)}\n"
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
    with pytest.raises(executors.CoordinationError, match="Lost reply"):
        pipe.run(cohorts[0], executor=SlurmExecutor())
    assert len(scheduler.jobs) == 1
    demo = cohorts[0].demographics
    original = demo.read_bytes()
    demo.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="changed"):
        pipe.rerun()
    demo.write_bytes(original)
    result = pipe.rerun()
    assert list(result.data.index) == ["000", "001"] and len(scheduler.jobs) == 2
    assert result.processing.status.tolist() == ["success", "success"]


def test_interrupted_accounting_lock_and_damaged_success(setup_run, monkeypatch):
    from meganorm.API._executors.checkpoint import output_lock

    scheduler, cohorts, pipe = setup_run
    monkeypatch.setattr(executors, "_MISSING_LIMIT", 1)
    with pytest.raises(executors.CoordinationError, match="No accounting record"):
        pipe.run(cohorts[0], executor=SlurmExecutor())
    with output_lock(pipe.output_dir):
        with pytest.raises(executors.CoordinationError, match="Another pipeline"):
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


def install_scheduler_shims(tmp_path, monkeypatch):
    import os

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
    args = shlex.split(script.splitlines()[-1])
    if args[-2] == "meganorm.API._executors.extraction":
        directory = Path(args[-1])
        (directory / "batch.sh").write_text(script)
        name = next(a.split("=",1)[1] for a in sys.argv if a.startswith("--job-name="))
        coordinator_id = str(1000 + len(jobs))
        jobs[coordinator_id] = ["PENDING", name]
        store.write_text(json.dumps(jobs))
        print(coordinator_id)
        sys.exit(0)
    task = Path(args[-1])
    record = json.loads(task.read_text())["record"]
    job_id = str(len(jobs) + 1)
    if record["dataset"] == "two" and "--mem=8G" in sys.argv:
        state = "OUT_OF_MEMORY"
    else:
        with task.with_name("stderr.log").open("w") as err:
            code = subprocess.run(["sh"], input=script, text=True, stderr=err, stdout=err).returncode
        state = "FAILED" if code else "COMPLETED"
    jobs[job_id] = [state, next(a.split("=",1)[1] for a in sys.argv if a.startswith("--job-name="))]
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
    return bin_dir


def test_real_worker_and_recovery_in_new_interpreter(api_cohort, tmp_path, monkeypatch):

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

    bin_dir = install_scheduler_shims(tmp_path, monkeypatch)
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
        fast.run(cohorts, executor=SlurmExecutor(dataset_wise=True))
    assert scheduler.jobs["2"][0] == "CANCELLED" and len(scheduler.jobs) == 2
    # Only the confirmed OOM gets another allocation.
    result = pipe.rerun()
    assert result.data.index.tolist() == ["one::000"]
    assert len(scheduler.jobs) == 3


def test_publication_interruption_reuses_completed_job(setup_run, monkeypatch):
    from meganorm.API._executors import worker as _worker

    scheduler, cohorts, pipe = setup_run

    def unavailable(*args, **kwargs):
        raise OSError("Temporary filesystem failure")

    with monkeypatch.context() as patch:
        patch.setattr(_worker, "publish_attempt", unavailable)
        with pytest.raises(executors.CoordinationError, match="publish attempt"):
            pipe.run(cohorts[0], executor=SlurmExecutor())
    assert len(pipe.rerun().data) == 2 and len(scheduler.jobs) == 2


def test_quota_defers_remaining_cohorts_without_dropping_subjects(
    setup_run, monkeypatch
):
    scheduler, cohorts, pipe = setup_run
    monkeypatch.setattr(executors, "_MISSING_LIMIT", 1)
    scheduler.quota = True
    scheduler.hide_once = False
    with pytest.raises(executors.SubmissionQuota):
        pipe.run(cohorts, executor=SlurmExecutor())
    assert len(scheduler.jobs) == 0
    assert len(pipe.rerun().data) == 4
    assert len(scheduler.jobs) == 4
    pipe.rerun()
    assert len(scheduler.jobs) == 4


def test_submission_window_and_mode_equivalence(setup_run, tmp_path, monkeypatch):
    scheduler, _, pipeline = setup_run
    cohorts = [
        dataset(tmp_path, name, count=count)
        for name, count in (("HCP", 4), ("NIMH", 2), ("Aston1", 2))
    ]
    monkeypatch.setattr(executors, "_MAX_IN_FLIGHT", 2)
    results = []
    for dataset_wise in (False, True):
        scheduler.jobs.clear()
        scheduler.running = {"1"}
        scheduler.hide_once = False
        held_polls = 0
        terminal = set()
        submissions = []

        def observe(argv, **kwargs):
            nonlocal held_polls
            if argv[0] == "sacct" and "1" in scheduler.running:
                held_polls += 1
                if held_polls == 4:
                    scheduler.running.remove("1")
            reply = scheduler.command(argv, **kwargs)
            if argv[0] == "sacct":
                terminal.update(
                    line.split("|")[0]
                    for line in reply.stdout.splitlines()
                    if "|COMPLETED|" in line
                )
            if argv[0] == "sbatch":
                job_id = reply.stdout.split(";")[0]
                record = json.loads(scheduler.jobs[job_id][1].read_text())["record"]
                submissions.append(
                    (record["dataset"], record["participant_id"], set(terminal))
                )
                assert len(scheduler.jobs.keys() - terminal) <= 2
            return reply

        monkeypatch.setattr(executors, "_command", observe)
        pipe = Pipeline(config=pipeline.config, output_dir=tmp_path / str(dataset_wise))
        executor = SlurmExecutor(dataset_wise=True) if dataset_wise else SlurmExecutor()
        results.append(pipe.run(cohorts, executor=executor))
        if dataset_wise:
            assert [name for name, _, _ in submissions] == ["HCP"] * 4 + [
                "NIMH"
            ] * 2 + ["Aston1"] * 2
            assert submissions[4][2] == {"1", "2", "3", "4"}
            assert submissions[6][2] == {str(j) for j in range(1, 7)}
        else:
            assert [(name, subject) for name, subject, _ in submissions[:3]] == [
                ("HCP", "000"),
                ("NIMH", "000"),
                ("Aston1", "000"),
            ]
            assert all("1" not in done for _, _, done in submissions[1:3])
    serial = Pipeline(config=pipeline.config, output_dir=tmp_path / "serial").run(
        cohorts
    )
    for result in results:
        pd.testing.assert_frame_equal(result.data, serial.data)
        assert result.feature_names == serial.feature_names
        assert list(result.processing.index) == list(serial.processing.index)


def test_quota_recovery_with_active_and_unsubmitted_jobs(setup_run, monkeypatch):
    scheduler, cohorts, pipe = setup_run
    monkeypatch.setattr(executors, "_MAX_IN_FLIGHT", 2)
    monkeypatch.setattr(executors, "_MISSING_LIMIT", 1)
    scheduler.hide_once = False
    scheduler.running.add("1")

    def hit_quota(argv, **kwargs):
        if argv[0] == "sbatch" and len(scheduler.jobs) == 2:
            scheduler.quota = True
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", hit_quota)
    with pytest.raises(executors.SubmissionQuota):
        pipe.run(cohorts, executor=SlurmExecutor())
    assert len(scheduler.jobs) == 2
    reconciled = False
    polls = 0

    def recover(argv, **kwargs):
        nonlocal reconciled, polls
        if argv[0] == "sacct":
            polls += 1
            assert polls < 10, "Recovery is waiting on the first job before refilling"
            reconciled |= "1" in argv[argv.index("--jobs") + 1].split(",")
        if argv[0] == "sbatch":
            assert reconciled
            if len(scheduler.jobs) == 2:
                assert "1" in scheduler.running
                scheduler.running.clear()
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", recover)
    recovered = Pipeline(config=pipe.config, output_dir=pipe.output_dir).rerun()
    keys = [
        json.loads(task.read_text())["record"] for _, task, _ in scheduler.jobs.values()
    ]
    assert len({(r["dataset"], r["participant_id"]) for r in keys}) == len(keys) == 4
    assert recovered.data.index.tolist() == [
        "one::000",
        "one::001",
        "two::000",
        "two::001",
    ]
    pipe.rerun()
    assert len(scheduler.jobs) == 4


def test_legacy_recovery_keeps_dataset_wise_order(setup_run, monkeypatch):
    scheduler, cohorts, pipe = setup_run
    scheduler.quota = True
    scheduler.hide_once = False
    monkeypatch.setattr(executors, "_MISSING_LIMIT", 1)
    with pytest.raises(executors.SubmissionQuota):
        pipe.run(cohorts, executor=SlurmExecutor(dataset_wise=True))
    pointer = pipe.output_dir / ".meganorm-slurm" / "current.json"
    state = json.loads(pointer.read_text())
    del state["resources"]["dataset_wise"]
    del state["resume_unsubmitted"]
    pointer.write_text(json.dumps(state))
    pipe.rerun(executor=SlurmExecutor(memory="16G"))
    assert [
        json.loads(task.read_text())["record"]["dataset"]
        for _, task, _ in scheduler.jobs.values()
    ] == ["one", "one", "two", "two"]


def test_last_cohort_preflight_precedes_submission(setup_run):
    scheduler, cohorts, pipe = setup_run
    for path in cohorts[-1].root.glob("*/*.fif"):
        path.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        pipe.run(cohorts, executor=SlurmExecutor())
    assert not scheduler.jobs


@pytest.mark.parametrize("device", ["BTI", "MEGIN"])
def test_detached_replay_uses_local_frequency_and_detects_changes(
    setup_run, tmp_path, monkeypatch, device
):
    from meganorm.API._executors.extraction import coordinate
    from meganorm.API._provenance import _PipelineContract

    scheduler, cohorts, pipe = setup_run
    reference = dataset(tmp_path, "reference", count=2)
    reference.device, reference.line_freq = "BTI", 60
    reference.units = {"age": "years"}
    reference_features = Pipeline(
        config=pipe.config, output_dir=tmp_path / "reference_features"
    ).run(reference)
    config = pipe.config.model_copy(deep=True)
    config._pipeline_contract = _PipelineContract(
        reference_features.recipe,
        ("age",),
        (FEATURE,),
        ("sex", "site"),
        "participant_id",
        (("age", "years"),),
    )
    pipe = Pipeline(config=config, output_dir=pipe.output_dir)
    for cohort in cohorts:
        cohort.device, cohort.line_freq = device, 50
        cohort.units = {"age": "years"}
    coordinators = []

    def cluster(argv, **kwargs):
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            coordinators.append(argv)
            return SimpleNamespace(returncode=0, stdout="9001", stderr="")
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    executor = SlurmExecutor()
    if device != "BTI":
        with pytest.raises(ValueError, match="input_profile.*device"):
            executor.submit(pipe, cohorts)
        assert not coordinators and not scheduler.jobs
        return
    run = executor.submit(pipe, cohorts)
    assert len(coordinators) == 1
    coordinate(run.directory)
    local = run.collect()
    assert len(local.data) == len(scheduler.jobs) == 4
    assert [p["line_freq"] for p in local.recipe.to_dict()["input_profiles"]] == [50]
    assert [
        p["line_freq"] for p in reference_features.recipe.to_dict()["input_profiles"]
    ] == [60]
    assert local.recipe.sha256 != reference_features.recipe.sha256
    assert {
        json.loads(task.read_text())["record"]["line_freq"]
        for _, task, _ in scheduler.jobs.values()
    } == {50}

    # Resume must reject a frequency edit to the saved extraction settings even
    # though both frequencies are compatible with the reference model.
    checkpoint = pipe.output_dir / ".meganorm-slurm/current.json"
    original = checkpoint.read_bytes()
    state = json.loads(original)
    state["cohorts"][0]["dataset"]["line_freq"] = 60
    checkpoint.write_text(json.dumps(state))
    try:
        with pytest.raises(ValueError, match="Scientific recipe changed"):
            run.resubmit()
        assert len(scheduler.jobs) == 4 and len(coordinators) == 1
    finally:
        checkpoint.write_bytes(original)

    # A corrected frequency invalidates the affected cohort's saved successes.
    cohorts[0].line_freq = 60
    run.resubmit(datasets=cohorts[0])
    coordinate(run.directory)
    revised = run.collect()
    records = [
        json.loads(task.read_text())["record"]
        for _, task, _ in list(scheduler.jobs.values())[4:]
    ]
    assert [(r["dataset"], r["line_freq"]) for r in records] == [("one", 60)] * 2
    assert sorted(
        p["line_freq"] for p in revised.recipe.to_dict()["input_profiles"]
    ) == [50, 60]
    assert revised.recipe.sha256 != local.recipe.sha256


def test_detached_kernel_shutdown_and_fresh_collection(
    api_cohort, tmp_path, monkeypatch
):

    source, config = api_cohort
    cohorts = []
    for index, name in enumerate(("HCP", "NIMH", "Aston1")):
        root = tmp_path / name
        (root / "001").mkdir(parents=True)
        shutil.copyfile(
            next((source.root / f"sub-{index:03}").glob("*.fif")),
            root / "001/001_rest_meg.fif",
        )
        cohorts.append(
            Dataset(name=name, root=root, task="rest", extension=".fif", device="MEGIN")
        )
    config.save(str(tmp_path / "science.json"))
    bin_dir = install_scheduler_shims(tmp_path, monkeypatch)
    input_code = """
import os,sys
from pathlib import Path
from meganorm.API import Config, Dataset, Pipeline, SlurmExecutor
root = Path(sys.argv[1])
datasets = [Dataset(name=n,root=root/n,task="rest",extension=".fif",device="MEGIN") for n in ("HCP","NIMH","Aston1")]
pipe = Pipeline(config=Config.load(str(root/"science.json")),output_dir=root/"detached")
SlurmExecutor().submit(pipe,datasets)
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", input_code, str(tmp_path)], check=True, timeout=120
    )
    run = SlurmExecutor.open_run(tmp_path / "detached")
    assert run.status()["state"] == "PENDING"
    assert len(json.loads((bin_dir / "jobs.json").read_text())) == 1
    # The scheduler now starts its saved batch script. Only the polling interval
    # and window are shortened in this fresh coordinator interpreter.
    args = shlex.split((run.directory / "batch.sh").read_text().splitlines()[-1])[1:]
    assert args[-4:-1] == [sys.executable, "-m", "meganorm.API._executors.extraction"]
    # An already queued coordinator still contains the original module path.
    args[-2] = "meganorm.API._detached"
    start = """import sys,runpy
from meganorm.API._executors import scheduler as executors
executors._MAX_IN_FLIGHT=2
executors._POLL=0.01
runpy.run_module(sys.argv.pop(1),run_name='__main__')
"""
    check = """
from meganorm.API import SlurmExecutor
from pathlib import Path
import sys
run = SlurmExecutor.open_run(Path(sys.argv[1])/"detached")
assert run.status()["state"]=="PENDING"
(Path(sys.argv[1])/"collecting").touch()
result=run.collect()
assert result.data.index.tolist()==["HCP::001","NIMH::001","Aston1::001"]
result._provenance.validate(result.data,result.feature_names,result.data.columns)
"""
    import time

    with subprocess.Popen([sys.executable, "-c", check, str(tmp_path)]) as collector:
        try:
            until = time.monotonic() + 90
            while not (tmp_path / "collecting").exists():
                assert collector.poll() is None and time.monotonic() < until
                time.sleep(0.1)
            subprocess.run(
                [*args[:-3], "-c", start, *args[-2:]], check=True, timeout=240
            )
            assert collector.wait(timeout=90) == 0
        finally:
            if collector.poll() is None:
                collector.terminate()
    result = run.collect()
    assert len(json.loads((bin_dir / "jobs.json").read_text())) == 4
    with monkeypatch.context() as patch:
        Scheduler(patch)
        blocking = Pipeline(config=config, output_dir=tmp_path / "blocking").run(
            cohorts, executor=SlurmExecutor()
        )
    pd.testing.assert_frame_equal(blocking.data, result.data)
    pd.testing.assert_frame_equal(blocking.manifest, result.manifest)
    columns = [
        "dataset",
        "status",
        "attempt",
        "scheduler_state",
        "source_participant_id",
    ]
    pd.testing.assert_frame_equal(
        blocking.processing[columns], result.processing[columns]
    )
    assert blocking.feature_names == result.feature_names
    assert blocking.recipe.to_dict() == result.recipe.to_dict()
    assert blocking.summary == result.summary

    # Hand a revision to the same fake cluster, then terminate the submitting
    # interpreter before the coordinator has run a single participant.
    submit_revision = """
import os, sys
from pathlib import Path
from meganorm.API import Dataset, SlurmExecutor
root = Path(sys.argv[1])
run = SlurmExecutor.open_run(root / "detached")
hcp = Dataset(name="HCP", root=root / "HCP", task="rest", extension=".fif", device="MEGIN")
next(hcp.root.rglob("*.fif")).touch()
retry = run.resubmit(datasets=hcp)
assert retry.output_dir == root / "detached"
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", submit_revision, str(tmp_path)], check=True, timeout=120
    )
    revision = SlurmExecutor.open_run(tmp_path / "detached")
    assert revision.status()["state"] == "PENDING"
    assert len(json.loads((bin_dir / "jobs.json").read_text())) == 5
    args = shlex.split((revision.directory / "batch.sh").read_text().splitlines()[-1])[
        1:
    ]
    subprocess.run([*args[:-3], "-c", start, *args[-2:]], check=True, timeout=240)
    revised = revision.collect()
    pd.testing.assert_frame_equal(revised.data, result.data)
    changed = revised.processing.job_id != result.processing.job_id
    assert revised.processing.index[changed].tolist() == ["HCP::001"]
    assert len(json.loads((bin_dir / "jobs.json").read_text())) == 6


def test_detached_cancel_during_acceptance_and_interrupt_collect(
    setup_run, monkeypatch, tmp_path
):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from meganorm.API._executors.extraction import coordinate

    scheduler, cohorts, pipe = setup_run
    received, release = Event(), Event()
    coordinators, cancelled = {}, set()

    def cluster(argv, **kwargs):
        script = kwargs.get("input", "")
        if "meganorm.API._executors.extraction" in script:
            job_id = str(9001 + len(coordinators))
            name = next(
                arg.split("=", 1)[1] for arg in argv if arg.startswith("--job-name=")
            )
            coordinators[job_id] = name
            return SimpleNamespace(returncode=0, stdout=job_id, stderr="")
        if argv[0] == "sacct" and argv[argv.index("--jobs") + 1] in coordinators:
            job_id = argv[argv.index("--jobs") + 1]
            return SimpleNamespace(
                returncode=0,
                stdout=f"{job_id}|PENDING|{coordinators[job_id]}",
                stderr="",
            )
        if argv[0] == "scancel":
            assert argv[1] == "--name"
            cancelled.add(argv[3])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        reply = scheduler.command(argv, **kwargs)
        if argv[0] == "sbatch":
            received.set()
            assert release.wait(10)
        return reply

    monkeypatch.setattr(executors, "_command", cluster)
    run = SlurmExecutor().submit(pipe, cohorts)
    other = SlurmExecutor().submit(
        Pipeline(config=pipe.config, output_dir=tmp_path / "other"), cohorts
    )
    assert other.directory != run.directory
    with monkeypatch.context() as patch:

        def interrupt(_):
            raise KeyboardInterrupt

        patch.setattr(time, "sleep", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run.collect()
    assert run.status()["state"] == "PENDING" and not cancelled
    with ThreadPoolExecutor(2) as pool:
        owner = pool.submit(coordinate, run.directory)
        assert received.wait(10)
        cancellation = pool.submit(run.cancel)
        try:
            until = time.monotonic() + 5
            while not run.cancel_requested and time.monotonic() < until:
                time.sleep(0.01)
            assert run.cancel_requested
        finally:
            release.set()
        cancellation.result(timeout=10)
        with pytest.raises(executors.CoordinationError, match="cancellation"):
            owner.result(timeout=10)
    assert cancelled == {"1", "9001"}
    assert len(scheduler.jobs) == 1
    assert other.status()["state"] == "PENDING"
    run.cancel()
    scheduler.hide_once = False
    reopened = SlurmExecutor.open_run(pipe.output_dir)
    status = reopened.status()
    assert status["state"] == "CANCELLED"
    # The job finished just before scancel. Its confirmed outcome wins.
    key = json.loads(scheduler.jobs["1"][1].read_text())["record"]["dataset"]
    assert status["datasets"][key]["completed"] == 1
    assert status._table().loc["Total", "Not Submitted"] == 3
    _, task, argv = scheduler.jobs["1"]
    for phase, column in (
        ("RUNNING", "Cancelling"),
        ("CANCELLED", "Cancelled"),
        ("FAILED", "Failed"),
    ):
        scheduler.jobs["1"] = (phase, task, argv)
        table = reopened.status()._table()
        assert table.loc[key, column] == 1
        assert table.loc["Total", "Total"] == 4
        assert table.loc["Total", "Running"] == table.loc["Total", "Pending"] == 0
    scheduler.hide_once = True
    assert reopened.status()._table().loc[key, "Unknown"] == 1


def test_detached_lost_ack_and_dead_coordinator(setup_run, monkeypatch):
    scheduler, cohorts, pipe = setup_run
    names = []
    visible = False

    def cluster(argv, **kwargs):
        if argv[0] == "sbatch":
            names.append(
                next(
                    arg.split("=", 1)[1]
                    for arg in argv
                    if arg.startswith("--job-name=")
                )
            )
            raise executors.CoordinationError("Lost acknowledgement")
        if "--name" in argv:
            output = f"71|{names[0]}" if visible else ""
        else:
            assert argv[0] == "sacct"
            output = f"71|TIMEOUT|{names[0]}"
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(executors, "_command", cluster)
    executor = SlurmExecutor()
    with pytest.raises(executors.CoordinationError, match="Unconfirmed"):
        executor.submit(pipe, cohorts)
    visible = True
    run = executor.submit(pipe, cohorts)
    assert len(names) == 1
    assert run.status()["coordinator_job_id"] == "71"
    assert run.status()["state"] == "FAILED"
    with pytest.raises(executors.CoordinationError, match="TIMEOUT"):
        SlurmExecutor.open_run(pipe.output_dir).collect()


def test_detached_partial_result_and_selective_rerun(setup_run, monkeypatch):
    from meganorm.API._executors.extraction import coordinate

    scheduler, cohorts, pipe = setup_run
    scheduler.states = ["OUT_OF_MEMORY", "COMPLETED", "COMPLETED", "COMPLETED"]

    def cluster(argv, **kwargs):
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            return SimpleNamespace(returncode=0, stdout="9001", stderr="")
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    executor = SlurmExecutor(dataset_wise=True)
    run = executor.submit(pipe, cohorts)
    coordinate(run.directory)
    assert len(run.collect().data) == 3
    assert len(scheduler.jobs) == 4
    recovered = pipe.rerun(executor=SlurmExecutor(memory="16G"))
    assert len(scheduler.jobs) == 5
    assert "--mem=16G" in scheduler.jobs["5"][2]
    pd.testing.assert_frame_equal(recovered.data, run.collect().data)
    assert executor.submit(pipe, cohorts) == run
    assert len(scheduler.jobs) == 5


def test_status_display_and_log_locations(setup_run, monkeypatch):
    from meganorm.API._executors.extraction import coordinate

    scheduler, cohorts, pipe = setup_run
    requests = []
    from meganorm.API import pipeline

    extract = pipeline.process_participant

    def worker_with_products(info, **kwargs):
        extract(info, **kwargs)
        subject = kwargs["participant_id"]
        saved = kwargs["temp_dir"].parent / "Saved_outputs"
        for relative in (
            f"auto_reject_plot/{subject}.png",
            f"PSDs/{subject}/spectrum.npy",
            f"PSDs/{subject}/spectrum.png",
        ):
            target = saved / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fixture")

    monkeypatch.setattr(pipeline, "process_participant", worker_with_products)

    def cluster(argv, **kwargs):
        if argv[0] == "sbatch":
            requests.append(argv)
            if "meganorm.API._executors.extraction" in kwargs["input"]:
                return SimpleNamespace(returncode=0, stdout="9001", stderr="")
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    run = SlurmExecutor().submit(pipe, cohorts)
    coordinate(run.directory)
    status = run.status()
    assert status["datasets"]["one"]["completed"] == 2
    for display in (str(status), status._repr_html_()):
        assert all(
            word in display for word in ("COMPLETED", "9001", "one", "two", "Total")
        )
        assert str(pipe.output_dir) not in display
    result = run.collect()
    for key, row in result.processing.iterrows():
        dataset, subject = key.split("::")
        folder = pipe.output_dir / "Features" / dataset
        assert Path(row.feature_path) == folder / "participants" / f"{subject}.csv"
        assert (folder / "plots" / "autoreject" / f"{subject}.png").is_file()
        assert (folder / "plots" / "psd" / subject / "spectrum.png").is_file()
        assert (folder / "derivatives" / "PSDs" / subject / "spectrum.npy").is_file()
        assert not (folder / "config.json").exists()
        assert Path(row.log_path).parent == run.log_dir / dataset / subject
    assert not list((pipe.output_dir / "Features").rglob("log_summary"))
    assert run.log_dir == pipe.output_dir / "logs"
    assert "--error=/dev/null" in requests[0]
    for argv in requests[1:]:
        task = Path(next(a.split("=", 1)[1] for a in argv if a.startswith("--chdir=")))
        record = json.loads((task / "task.json").read_text())["record"]
        log = run.log_dir / record["dataset"] / record["participant_id"] / "stderr.log"
        assert log.parent.is_dir() and (task / "stderr.log").resolve() == log
    assert all(
        Path(path).is_relative_to(run.log_dir)
        for path in run.collect().processing.scheduler_log
    )


@pytest.fixture
def partial_reference_run(setup_run, tmp_path, monkeypatch):
    from meganorm.API._executors.extraction import coordinate

    scheduler, _, pipe = setup_run
    requests = []

    def cluster(argv, **kwargs):
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            requests.append(argv)
            return SimpleNamespace(
                returncode=0, stdout=str(9000 + len(requests)), stderr=""
            )
        if (
            argv[0] == "sacct"
            and "--jobs" in argv
            and (job := argv[argv.index("--jobs") + 1]).isdigit()
            and int(job) > 9000
        ):
            name = next(
                a.split("=", 1)[1]
                for a in requests[int(job) - 9001]
                if a.startswith("--job-name=")
            )
            return SimpleNamespace(
                returncode=0, stdout=f"{job}|PENDING|{name}", stderr=""
            )
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    cohorts = [dataset(tmp_path, name, count=2) for name in ("HCP", "NIMH", "Aston1")]
    scheduler.states = ["COMPLETED"] * 4 + ["OUT_OF_MEMORY"] * 2
    run = SlurmExecutor(dataset_wise=True).submit(pipe, cohorts)
    coordinate(run.directory)

    def finish(revision, expected):
        before = len(scheduler.jobs)
        coordinate(revision.directory)
        records = [
            json.loads(task.read_text())["record"]
            for _, task, _ in list(scheduler.jobs.values())[before:]
        ]
        assert [(r["dataset"], r["participant_id"]) for r in records] == expected
        return revision.collect()

    return run, cohorts[-1], requests, finish


@pytest.fixture
def completed_reference_run(partial_reference_run, setup_run):
    run, _, requests, finish = partial_reference_run
    finish(run.resubmit(), [("Aston1", "000"), ("Aston1", "001")])
    state = json.loads((run.output_dir / ".meganorm-slurm/current.json").read_text())
    cohorts = [Dataset(**c["dataset"]) for c in state["cohorts"]]
    scheduler, _, pipe = setup_run
    return run, cohorts, pipe, scheduler, requests, finish


def test_submit_overwrite_restarts_with_supplied_datasets(completed_reference_run):
    run, cohorts, pipe, scheduler, requests, finish = completed_reference_run
    executor = SlurmExecutor(dataset_wise=True)
    before = len(scheduler.jobs)
    assert executor.submit(pipe, cohorts) == run
    with pytest.warns(UserWarning, match="No eligible"):
        run.resubmit()
    assert len(scheduler.jobs) == before
    keep = run.output_dir / "notes.txt"
    keep.write_text("unrelated run file")
    sibling = run.output_dir.parent / "model.txt"
    sibling.write_text("another project result")
    original = run.collect()
    old_results = original.paths["data"].read_bytes()
    cohorts[-1].line_freq = 60
    pointer = run.output_dir / ".meganorm-slurm/current.json"
    old_state = pointer.read_bytes()
    with pytest.raises(executors.CoordinationError, match="overwrite=True"):
        executor.submit(pipe, cohorts)
    assert pointer.read_bytes() == old_state

    # A full replacement may deliberately use a smaller cohort list and new Config.
    replacement = Pipeline(
        config=pipe.config.model_copy(update={"random_state": 13}),
        output_dir=pipe.output_dir,
    )
    updated = executor.submit(replacement, cohorts[-1], overwrite=True)
    assert pointer.read_bytes() != old_state
    assert original.paths["data"].read_bytes() == old_results
    result = finish(updated, [("Aston1", "000"), ("Aston1", "001")])
    assert result.data.dataset.unique().tolist() == ["Aston1"]
    assert result.manifest.line_freq.tolist() == [60, 60]
    assert result.recipe.to_dict()["config"]["random_state"] == 13
    assert keep.read_text() == "unrelated run file"
    assert sibling.read_text() == "another project result"
    assert len(scheduler.jobs) == before + 2
    assert len(requests) == 3


@pytest.mark.parametrize("all_datasets", [False, True])
def test_resubmit_overwrite_recomputes_completed_selection(
    completed_reference_run, monkeypatch, all_datasets
):
    from meganorm.API import pipeline

    run, cohorts, _, scheduler, _, finish = completed_reference_run
    before = run.collect()
    preserved = before.processing.loc["HCP::000", "feature_path"]
    original_stat = Path(preserved).stat()
    original_worker = pipeline.process_participant

    def changed_worker(info, **kwargs):
        original_worker(info, **kwargs)
        path = kwargs["temp_dir"] / f"{kwargs['participant_id']}.csv"
        table = pd.read_csv(path, index_col=0, dtype=str)
        table.index = [kwargs["participant_id"]]
        table[FEATURE] = table[FEATURE].astype(float) + 10
        table.to_csv(path)

    monkeypatch.setattr(pipeline, "process_participant", changed_worker)
    selected = cohorts if all_datasets else cohorts[-1:]
    options = {} if all_datasets else {"datasets": selected}
    updated = run.resubmit(overwrite=True, **options)
    expected = [(c.name, subject) for c in selected for subject in ("000", "001")]
    result = finish(updated, expected)
    assert result.data.index.equals(before.data.index)
    ids = result.data.dataset.isin(c.name for c in selected)
    assert (
        (result.data.loc[ids, FEATURE] - before.data.loc[ids, FEATURE])
        .round(8)
        .eq(10)
        .all()
    )
    if not all_datasets:
        pd.testing.assert_frame_equal(result.data.loc[~ids], before.data.loc[~ids])
        assert Path(preserved).stat().st_mtime_ns == original_stat.st_mtime_ns
    completed = len(scheduler.jobs)
    with pytest.warns(UserWarning, match="No eligible"):
        run.resubmit()
    assert len(scheduler.jobs) == completed


@pytest.mark.parametrize("operation", ["submit", "resubmit"])
def test_overwrite_rejects_bad_inputs_without_replacing_results(
    completed_reference_run, operation
):
    run, cohorts, pipe, _, requests, _ = completed_reference_run
    before = run.collect()
    pointer = run.output_dir / ".meganorm-slurm/current.json"
    files = [pointer, *before.paths.values()]
    contents = {p: p.read_bytes() for p in files}
    table = pd.read_csv(
        cohorts[-1].demographics, sep="\t", dtype={"participant_id": str}
    )
    table.iloc[:1].to_csv(cohorts[-1].demographics, sep="\t", index=False)
    with pytest.raises(ValueError, match="Missing demographics"):
        if operation == "submit":
            SlurmExecutor().submit(pipe, cohorts, overwrite=True)
        else:
            run.resubmit(datasets=cohorts[-1], overwrite=True)
    assert len(requests) == 2
    assert all(p.read_bytes() == content for p, content in contents.items())


@pytest.mark.parametrize("operation", ["submit", "resubmit"])
def test_overwrite_rejects_active_coordinator(completed_reference_run, operation):
    run, cohorts, pipe, _, requests, _ = completed_reference_run
    run.resubmit(overwrite=True)
    pointer = run.output_dir / ".meganorm-slurm/current.json"
    state = pointer.read_bytes()
    with pytest.raises(executors.CoordinationError, match="PENDING|active"):
        if operation == "submit":
            SlurmExecutor().submit(pipe, cohorts, overwrite=True)
        else:
            run.resubmit(overwrite=True)
    assert len(requests) == 3 and pointer.read_bytes() == state


@pytest.mark.parametrize("operation", ["submit", "resubmit"])
@pytest.mark.parametrize("scheduler_state", ["RUNNING", "UNKNOWN"])
def test_overwrite_rejects_unfinished_workers(
    completed_reference_run, operation, scheduler_state
):
    run, cohorts, pipe, scheduler, requests, _ = completed_reference_run
    job_id = str(len(scheduler.jobs))
    path = scheduler.jobs[job_id][1].with_name("job.json")
    job = json.loads(path.read_text())
    job.update(state="SUBMITTED", validated=False)
    path.write_text(json.dumps(job))
    _, task, argv = scheduler.jobs[job_id]
    scheduler.jobs[job_id] = (scheduler_state, task, argv)
    pointer = run.output_dir / ".meganorm-slurm/current.json"
    state = pointer.read_bytes()
    before = run.collect().data.copy(deep=True)
    with pytest.raises(executors.CoordinationError, match="still active"):
        if operation == "submit":
            SlurmExecutor().submit(pipe, cohorts, overwrite=True)
        else:
            run.resubmit(overwrite=True)
    assert len(requests) == 2 and pointer.read_bytes() == state
    pd.testing.assert_frame_equal(run.collect().data, before)


@pytest.mark.parametrize("overwrite", [None, 1, "yes"])
def test_overwrite_requires_boolean(completed_reference_run, overwrite):
    run, cohorts, pipe, _, requests, _ = completed_reference_run
    with pytest.raises(ValueError, match="overwrite must be a boolean"):
        SlurmExecutor().submit(pipe, cohorts, overwrite=overwrite)
    with pytest.raises(ValueError, match="overwrite must be a boolean"):
        run.resubmit(overwrite=overwrite)
    assert len(requests) == 2


def test_overwrite_failure_does_not_reuse_stale_success(completed_reference_run):
    run, cohorts, _, scheduler, _, finish = completed_reference_run
    scheduler.states = ["OUT_OF_MEMORY", "COMPLETED"]
    result = finish(
        run.resubmit(datasets=cohorts[-1], overwrite=True),
        [("Aston1", "000"), ("Aston1", "001")],
    )
    assert "Aston1::000" not in result.data.index
    assert result.processing.loc["Aston1::000", "status"] == "failed"
    recovered = finish(run.resubmit(), [("Aston1", "000")])
    assert len(recovered.data) == 6


@pytest.mark.parametrize("operation", ["submit", "resubmit"])
def test_overwrite_submission_rejection_preserves_previous_run(
    completed_reference_run, monkeypatch, operation
):
    run, cohorts, pipe, _, _, finish = completed_reference_run
    before = run.collect()
    pointer = run.output_dir / ".meganorm-slurm/current.json"
    saved = {p: p.read_bytes() for p in [pointer, *before.paths.values()]}
    command = executors._command

    def rejected(argv, **kwargs):
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="sbatch: error: Batch job submission failed: invalid account",
            )
        return command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", rejected)
    with pytest.raises(ValueError, match="Coordinator submission rejected"):
        if operation == "submit":
            SlurmExecutor(dataset_wise=True).submit(pipe, cohorts, overwrite=True)
        else:
            run.resubmit(datasets=cohorts[-1], overwrite=True)
    assert all(p.read_bytes() == content for p, content in saved.items())
    pd.testing.assert_frame_equal(run.collect().data, before.data)
    monkeypatch.setattr(executors, "_command", command)
    if operation == "submit":
        updated = SlurmExecutor(dataset_wise=True).submit(pipe, cohorts, overwrite=True)
        selected = cohorts
    else:
        updated = run.resubmit(datasets=cohorts[-1], overwrite=True)
        selected = cohorts[-1:]
    assert (
        len(
            finish(
                updated, [(c.name, p) for c in selected for p in ("000", "001")]
            ).data
        )
        == 6
    )


@pytest.mark.parametrize("operation", ["submit", "resubmit"])
def test_concurrent_overwrites_accept_only_one_request(
    completed_reference_run, monkeypatch, operation
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    run, cohorts, pipe, _, requests, _ = completed_reference_run
    received, release = Event(), Event()
    command = executors._command

    def slow_ack(argv, **kwargs):
        result = command(argv, **kwargs)
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            received.set()
            assert release.wait(10)
        return result

    def submit():
        if operation == "submit":
            return SlurmExecutor().submit(pipe, cohorts, overwrite=True)
        return run.resubmit(overwrite=True)

    monkeypatch.setattr(executors, "_command", slow_ack)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(submit)
        assert received.wait(10)
        second = pool.submit(submit)
        release.set()
        first.result(timeout=10)
        with pytest.raises(executors.CoordinationError, match="changed|active|PENDING"):
            second.result(timeout=10)
    assert len(requests) == 3


def test_selective_block_revision(partial_reference_run):
    run, aston, requests, finish = partial_reference_run
    expected = [("Aston1", "000"), ("Aston1", "001")]
    first = run.collect()
    hcp_nimh = ["HCP::000", "HCP::001", "NIMH::000", "NIMH::001"]
    assert first.data.index.tolist() == hcp_nimh
    plain = run.resubmit()
    finish(plain, expected)
    for subject in ("000", "001"):
        (aston.root / subject / "blocks.tsv").touch()
    aston.options.update(
        event_file_path=aston.root,
        event_file_task="blocks",
        event_file_ending=".tsv",
        event_of_interest=1,
    )
    reopened = SlurmExecutor.open_run(run.output_dir)
    retry = reopened.resubmit(datasets=[aston])
    assert reopened.resubmit(datasets=aston) == retry
    assert len(requests) == 3
    combined = finish(retry, expected)
    assert combined.data.index.tolist() == hcp_nimh + ["Aston1::000", "Aston1::001"]
    pd.testing.assert_frame_equal(first.data, combined.data.loc[hcp_nimh])
    assert combined.processing.status.eq("success").all()
    combined._provenance.validate(
        combined.data, combined.feature_names, combined.data.columns
    )
    assert run.collect().processing.status.eq("success").all()

    # A different block invalidates both previously successful Aston1 attempts.
    aston.options["event_of_interest"] = 2
    updated = retry.resubmit(datasets=aston)
    result = finish(updated, expected)
    assert result.manifest[
        result.manifest.dataset == "Aston1"
    ].event_of_interest.tolist() == ["2", "2"]
    with pytest.warns(UserWarning, match="No eligible"):
        assert updated.resubmit() == run


def test_add_cohort_preserves_omitted_failures(partial_reference_run, tmp_path):
    run, _, _, finish = partial_reference_run
    hcp_nimh = run.collect().data.index.tolist()

    extra = dataset(tmp_path, "New", count=2)
    extension = run.resubmit(datasets=extra)
    result = finish(extension, [("New", "000"), ("New", "001")])
    assert result.data.index.tolist() == hcp_nimh + ["New::000", "New::001"]
    assert result.processing.loc["Aston1::000", "status"] == "failed"
    nested = extension.resubmit()
    finish(nested, [("Aston1", "000"), ("Aston1", "001")])
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from meganorm.API import SlurmExecutor; import sys; "
            "r=SlurmExecutor.open_run(sys.argv[1]); "
            "assert r.collect().data.index.tolist()==sys.argv[2:]",
            str(run.output_dir),
            *nested.collect().data.index,
        ],
        check=True,
        timeout=120,
    )


def test_update_participant_inputs_and_membership(partial_reference_run):
    run, aston, requests, finish = partial_reference_run
    updated = run.resubmit()
    finish(updated, [("Aston1", "000"), ("Aston1", "001")])

    (aston.root / "000/000_rest.fif").write_bytes(b"changed")
    (aston.root / "002").mkdir()
    (aston.root / "002/002_rest.fif").touch()
    with aston.demographics.open("a") as stream:
        stream.write("002\t31\tF\tA\n")
    expanded = updated.resubmit(datasets=aston)
    result = finish(expanded, [("Aston1", "000"), ("Aston1", "002")])
    assert result.data.index[-1] == "Aston1::002"
    before = len(requests)
    (aston.root / "002/002_rest.fif").unlink()
    with pytest.raises(ValueError, match="Aston1.*missing.*002"):
        expanded.resubmit(datasets=aston)
    assert len(requests) == before


def test_revision_reconciles_lost_ack_and_preserves_cancellations(
    setup_run, monkeypatch
):
    from meganorm.API._executors.extraction import coordinate
    from meganorm.API._executors.checkpoint import output_lock

    scheduler, cohorts, pipe = setup_run
    requests = []
    visible = False

    def cluster(argv, **kwargs):
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            name = next(a.split("=", 1)[1] for a in argv if a.startswith("--job-name="))
            requests.append(name)
            if len(requests) > 1:
                raise executors.CoordinationError("Lost coordinator reply")
            return SimpleNamespace(returncode=0, stdout="9000", stderr="")
        if "--name" in argv and argv[argv.index("--name") + 1] == requests[-1]:
            return SimpleNamespace(
                returncode=0,
                stdout=f"9001|{requests[-1]}" if visible else "",
                stderr="",
            )
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    scheduler.states = ["COMPLETED", "OUT_OF_MEMORY", "CANCELLED", "COMPLETED"]
    run = SlurmExecutor().submit(pipe, cohorts)
    coordinate(run.directory)
    with (
        output_lock(run.output_dir),
        pytest.raises(executors.CoordinationError, match="Another pipeline"),
    ):
        run.resubmit()
    with pytest.raises(executors.CoordinationError, match="Unconfirmed"):
        run.resubmit()
    visible = True
    retry = run.resubmit()
    assert len(requests) == 2

    # Lose the participant acknowledgement after SLURM accepts the one eligible job.
    scheduler.uncertain = True
    with pytest.raises(executors.CoordinationError, match="Lost reply"):
        coordinate(retry.directory)
    pipeline = Pipeline(config=pipe.config, output_dir=retry.output_dir)
    pipeline.rerun()
    assert len(scheduler.jobs) == 5
    record = json.loads(scheduler.jobs["5"][1].read_text())["record"]
    assert (record["dataset"], record["participant_id"]) == ("two", "000")
    result = SlurmExecutor.open_run(retry.output_dir).collect()
    assert result.processing.loc["one::001", "status"] == "cancelled"
    assert result.data.index.tolist() == ["one::000", "two::000", "two::001"]


def test_repeated_in_place_repairs(partial_reference_run, monkeypatch):
    from meganorm.API._executors.extraction import coordinate
    from meganorm.API import pipeline

    run, aston, requests, _ = partial_reference_run
    scheduler = []
    command = executors._command
    failing = True
    extract = pipeline.process_participant

    def worker_with_failure(info, **kwargs):
        if failing and info["dataset"] == "Aston1":
            raise ValueError("unsuitable preprocessing")
        extract(info, **kwargs)

    def cluster(argv, **kwargs):
        script = kwargs.get("input", "")
        if argv[0] == "sbatch" and "meganorm.API._executors.worker" in script:
            path = Path(shlex.split(script.splitlines()[-1])[-1])
            record = json.loads(path.read_text())["record"]
            logs = run.log_dir / record["dataset"] / record["participant_id"]
            scheduler.append((record["dataset"], record["participant_id"]))
            # Run the actual batch prologue to model SLURM starting the worker.
            launcher = shlex.split(script.splitlines()[-1])[1:-4]
            subprocess.run(
                [*launcher, "/bin/sh", "-c", "echo current; echo current >&2"],
                check=True,
            )
        return command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    monkeypatch.setattr(pipeline, "process_participant", worker_with_failure)
    baseline = run.collect()
    hcp = Path(baseline.processing.loc["HCP::000", "feature_path"])
    hcp_log = run.log_dir / "HCP/000/stdout.log"
    hcp_log.write_text("original")
    stats = (hcp.stat().st_ino, hcp.stat().st_mtime_ns, hcp_log.stat().st_mtime_ns)
    for repair in range(3):
        failing = repair < 2
        old = run.log_dir / "Aston1/000/stderr.log"
        old.write_text("previous failure")
        retry = run.resubmit()
        assert retry == run and old.read_text() == "previous failure"
        assert run.resubmit() == run
        assert run.status()["datasets"]["HCP"]["reused"] == 2
        assert len(requests) == repair + 2
        coordinate(run.directory)
        assert old.read_text() == "current\n"
        assert (old.parent / "error.log").exists() == failing
        assert scheduler[-2:] == [("Aston1", "000"), ("Aston1", "001")]
        assert len(scheduler) == 2 * (repair + 1)
        result = SlurmExecutor.open_run(run.output_dir).collect()
        assert len(result.data) == (4 if failing else 6)
        assert stats == (
            hcp.stat().st_ino,
            hcp.stat().st_mtime_ns,
            hcp_log.stat().st_mtime_ns,
        )
    dirs = {p for p in run.output_dir.rglob("*") if p.is_dir()}
    with pytest.warns(UserWarning, match="No eligible"):
        run.resubmit()
    assert len(requests) == 4 and len(scheduler) == 6
    assert dirs == {p for p in run.output_dir.rglob("*") if p.is_dir()}
    import re

    assert not any(
        re.fullmatch(r"[a-f0-9]{32,64}|attempt-.*|revisions|\.attempts", p.name)
        for p in dirs
    )


def test_open_original_follows_legacy_lineage(setup_run, tmp_path, monkeypatch):
    from meganorm.API._executors.extraction import DetachedRun, coordinate
    from meganorm.API._executors.extraction import _SlurmRun
    from meganorm.API._executors.checkpoint import _write_json

    scheduler, cohorts, pipe = setup_run
    calls = []

    # Create a pre-layout checkpoint with the same worker protocol as an older installation.
    from meganorm.API._executors import extraction

    dispatch = extraction._dispatch

    def legacy_dispatch(
        pipeline, executor, datasets, manifests, pointer, state, recovering
    ):
        state.pop("named_outputs", None)
        return dispatch(
            pipeline, executor, datasets, manifests, pointer, state, recovering
        )

    monkeypatch.setattr(extraction, "_dispatch", legacy_dispatch)

    def legacy(root, parent=None):
        pipeline = Pipeline(config=pipe.config, output_dir=root)
        scheduler.states = ["COMPLETED", "COMPLETED", "OUT_OF_MEMORY", "OUT_OF_MEMORY"]
        resource = SlurmExecutor(dataset_wise=True)
        result = pipeline.run(cohorts, executor=resource)
        pointer = root / ".meganorm-slurm/current.json"
        state = json.loads(pointer.read_text())
        folder = pointer.parent / state["run"]
        state.update(
            detached=True,
            coordinator_options=dict(time=resource.time, on_error="continue"),
        )
        if parent:
            state["revision"] = dict(
                source=str(parent),
                eligible=[],
                inherited=[],
                unattempted=[],
                retries=[],
                selected=["two"],
            )
        _write_json(pointer, state)
        _write_json(
            folder / "inputs.json",
            dict(
                state=state, on_error="continue", progress=False, contract_recipe=None
            ),
        )
        _write_json(
            folder / "coordinator.json",
            dict(name="finished", id="999", log_dir=str(root / "logs" / state["run"])),
        )
        _write_json(
            folder / "progress.json", {"one": {"completed": 2}, "two": {"failed": 2}}
        )
        DetachedRun(folder).publish(result)
        return folder

    parent = legacy(pipe.output_dir)
    cohorts[1].line_freq = 60
    middle = legacy(pipe.output_dir / "revisions" / ("b" * 64), parent)
    leaf_root = middle.parent.parent / "revisions" / ("c" * 64)
    leaf = legacy(leaf_root, middle)
    monkeypatch.setattr(extraction, "_dispatch", dispatch)
    previous = _SlurmRun(None, leaf, False)
    previous.tasks["two", "000"].with_name("stderr.log").write_text("legacy traceback")

    def cluster(argv, **kwargs):
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            calls.append(argv)
            return SimpleNamespace(returncode=0, stdout="9010", stderr="")
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    handle = SlurmExecutor.open_run(pipe.output_dir)
    assert handle.directory == leaf
    before = len(scheduler.jobs)
    handle.resubmit()
    assert handle.output_dir == pipe.output_dir
    assert (handle.log_dir / "two/000/stderr.log").read_text() == "legacy traceback"
    coordinate(handle.directory)
    legacy_features = pipe.output_dir / "Features/cohorts/dataset_002/Features/temp"
    assert (legacy_features / "000.csv").is_file()
    assert not (pipe.output_dir / "Features/two").exists()
    assert len(calls) == 1
    records = [
        json.loads(task.read_text())["record"]
        for _, task, _ in list(scheduler.jobs.values())[before:]
    ]
    assert [(r["dataset"], r["participant_id"], r["line_freq"]) for r in records] == [
        ("two", "000", 60),
        ("two", "001", 60),
    ]
    assert handle.collect().data.index.tolist() == [
        "one::000",
        "one::001",
        "two::000",
        "two::001",
    ]
    assert all(p.exists() for p in (parent, middle, leaf))


def test_full_list_invalidates_only_changed_participant(
    partial_reference_run, monkeypatch
):
    from meganorm.API import pipeline

    run, aston, requests, finish = partial_reference_run
    all_datasets = [
        Dataset(
            name=name,
            root=aston.root.parent / name,
            task="rest",
            extension=".fif",
            demographics="participants.tsv",
            device="MEGIN",
        )
        for name in ("HCP", "NIMH", "Aston1")
    ]
    finish(run.resubmit(), [("Aston1", "000"), ("Aston1", "001")])
    before = run.collect()
    (aston.root / "000/000_rest.fif").write_bytes(b"new")
    retry = run.resubmit(datasets=all_datasets)
    assert retry == run.resubmit(datasets=all_datasets)
    all_datasets[-1].line_freq = 60
    with pytest.raises(executors.CoordinationError, match="Conflicting"):
        run.resubmit(datasets=all_datasets)
    monkeypatch.setattr(
        pipeline,
        "process_participant",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("failed")),
    )
    current = finish(retry, [("Aston1", "000")])
    assert len(current.data) == 5 and "Aston1::000" not in current.data.index
    assert not Path(before.processing.loc["Aston1::000", "feature_path"]).exists()
    pd.testing.assert_frame_equal(before.data.loc[current.data.index], current.data)
    assert run.status()["datasets"]["Aston1"]["failed"] == 1


def test_metadata_only_update_submits_no_jobs(partial_reference_run):
    run, aston, requests, finish = partial_reference_run
    finish(run.resubmit(), [("Aston1", "000"), ("Aston1", "001")])
    before = run.collect()
    aston.units = {"age": "years"}
    with pytest.warns(UserWarning, match="No participant jobs"):
        run.resubmit(datasets=aston)
    assert len(requests) == 2
    pd.testing.assert_frame_equal(before.data, run.collect().data)
    assert ("Aston1", (("age", "years"),)) in run.collect()._provenance._dataset_units


def test_legacy_ambiguity_lists_candidates(tmp_path):
    from meganorm.API._executors.checkpoint import _write_json

    def pointer(root, run, parent=None):
        store = root / ".meganorm-slurm"
        store.mkdir(parents=True)
        state = dict(version=1, root=str(root), run=run, detached=True)
        if parent:
            state["revision"] = dict(source=str(parent))
        _write_json(store / "current.json", state)
        return store / run

    parent = pointer(tmp_path, "1" * 32)
    roots = [tmp_path / "revisions" / name for name in ("left", "right")]
    for index, root in enumerate(roots):
        pointer(root, str(index + 2) * 32, parent)
    with pytest.raises(ValueError, match="Competing") as error:
        SlurmExecutor.open_run(tmp_path)
    assert all(str(root) in str(error.value) for root in roots)


@pytest.mark.parametrize("legacy", [False, True])
def test_stale_batch_cannot_replace_current_logs(tmp_path, legacy):
    from meganorm.API._executors.checkpoint import arm_launch

    stdout, stderr = tmp_path / "stdout.log", tmp_path / "stderr.log"
    old = arm_launch(tmp_path, "old", stdout, stderr, participant=True)
    current = arm_launch(tmp_path, "current", stdout, stderr, participant=True)
    if legacy:
        import meganorm.API

        path = str(Path(meganorm.API.__file__).with_name("_slurm_layout.py"))
        old[1] = current[1] = path
    subprocess.run(
        [*current, "/bin/sh", "-c", "echo new; echo diagnostic >&2"], check=True
    )
    for stale in (old, current):
        subprocess.run(
            [*stale, "/bin/sh", "-c", "echo stale; echo stale >&2"], check=True
        )
    assert stdout.read_text() == "new\n"
    assert stderr.read_text() == "diagnostic\n"


def test_concurrent_repair_requests_share_handoff(partial_reference_run, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    run, _, requests, finish = partial_reference_run
    received, release = Event(), Event()
    command = executors._command

    def slow_ack(argv, **kwargs):
        reply = command(argv, **kwargs)
        if "meganorm.API._executors.extraction" in kwargs.get("input", ""):
            received.set()
            assert release.wait(10)
        return reply

    monkeypatch.setattr(executors, "_command", slow_ack)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run.resubmit)
        assert received.wait(10)
        second = pool.submit(run.resubmit)
        release.set()
        assert first.result(timeout=10) == second.result(timeout=10) == run
    assert len(requests) == 2
    assert len(finish(run, [("Aston1", "000"), ("Aston1", "001")]).data) == 6


@pytest.mark.parametrize(
    "detached,dataset_wise", [(False, False), (True, False), (True, True)]
)
def test_publish_finished_participant_while_first_job_is_running(
    setup_run, monkeypatch, detached, dataset_wise
):
    from meganorm.API._executors.extraction import coordinate

    scheduler, cohorts, pipe = setup_run
    root = pipe.output_dir / "Features"
    first = root / "one/participants/000.csv"
    later = root / (
        "one/participants/001.csv" if dataset_wise else "two/participants/000.csv"
    )
    checked = False
    reported_completion = False
    scheduler.running.add("1")
    scheduler.hide_once = False

    def cluster(argv, **kwargs):
        nonlocal checked, reported_completion
        if argv[0] == "sbatch":
            if "meganorm.API._executors.extraction" in kwargs["input"]:
                return SimpleNamespace(returncode=0, stdout="9001", stderr="")
            assert all((root / d.name / "participants").is_dir() for d in cohorts)
        if argv[0] == "sacct" and "1" in argv[argv.index("--jobs") + 1].split(","):
            if reported_completion:
                assert not first.exists()
                csv = pd.read_csv(later, dtype=str)
                assert csv.iloc[:, 0].tolist() == [later.stem]
                if dataset_wise:
                    assert len(scheduler.jobs) == 2
                    assert not list((root / "two/participants").iterdir())
                assert FEATURE in csv
                checked = True
                scheduler.running.remove("1")
            reported_completion = True
        return scheduler.command(argv, **kwargs)

    monkeypatch.setattr(executors, "_command", cluster)
    executor = SlurmExecutor(dataset_wise=dataset_wise)
    if detached:
        run = executor.submit(pipe, cohorts)
        coordinate(run.directory)
        result = SlurmExecutor.open_run(pipe.output_dir).collect()
    else:
        result = pipe.run(cohorts, executor=executor)
    assert checked
    expected = ["one::000", "one::001", "two::000", "two::001"]
    assert result.data.index.tolist() == result.processing.index.tolist() == expected
    assert result.manifest.participant_id.tolist() == expected


def test_interrupted_publication_keeps_only_validated_features(setup_run, monkeypatch):
    from meganorm.API import pipeline

    scheduler, cohorts, pipe = setup_run
    extract = pipeline.process_participant

    def worker_with_invalid_result(info, **kwargs):
        extract(info, **kwargs)
        if (info["dataset"], info["participant_id"]) == ("two", "001"):
            pd.DataFrame({FEATURE: [1.0]}, index=["wrong"]).to_csv(
                kwargs["temp_dir"] / "001.csv"
            )

    def interrupt(_):
        raise KeyboardInterrupt

    scheduler.running.add("1")
    scheduler.hide_once = False
    monkeypatch.setattr(pipeline, "process_participant", worker_with_invalid_result)
    monkeypatch.setattr(executors.clock, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        pipe.run(cohorts, executor=SlurmExecutor())
    published = pipe.output_dir / "Features/two/participants"
    assert sorted(p.name for p in published.iterdir()) == ["000.csv"]
    assert scheduler.jobs["1"][0] == "CANCELLED"
