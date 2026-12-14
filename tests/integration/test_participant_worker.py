"""Resting-state process isolation, scientific parity and failed attempts."""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from meganorm.API import Dataset, Executor, Pipeline
from meganorm.API._executors.worker import read_attempt, publish_attempt, prepare_task


class ProcessExecutor(Executor):
    def __init__(self, module="meganorm.API._executors.worker"):
        self.module = module

    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        run_dir = temp_dir.parent / "runs" / uuid4().hex

        def result_for(info):
            path = prepare_task(run_dir, info, config_path=config_path)
            completed = subprocess.run(
                [sys.executable, "-m", self.module, str(path)],
                capture_output=True,
                text=True,
            )
            if completed.returncode and not (path.parent / "result.json").exists():
                raise RuntimeError(completed.stderr)
            if completed.returncode:
                read_attempt(path, info)
                completed.check_returncode()
            return path

        yield result_for


@pytest.mark.parametrize(
    "module", ["meganorm.API._executors.worker", "meganorm.API._worker"]
)
def test_serial_and_process_produce_same_features(api_cohort, tmp_path, module):
    source, config = api_cohort
    root = tmp_path / "input with spaces"
    folder = root / "001"
    folder.mkdir(parents=True)
    shutil.copyfile(
        next((source.root / "sub-000").glob("*.fif")), folder / "001_rest_meg.fif"
    )
    ds = Dataset(name="A", root=root, task="rest", extension=".fif", device="MEGIN")
    config.save_segmented_data = True
    serial = Pipeline(config=config, output_dir=tmp_path / "serial").run(ds)
    target = tmp_path / "process run"
    result = Pipeline(config=config, output_dir=target).run(
        ds, executor=ProcessExecutor(module)
    )
    assert result.feature_names == serial.feature_names
    assert result.data.index.tolist() == ["001"]
    pd.testing.assert_frame_equal(result.data, serial.data, rtol=1e-10, atol=1e-12)
    assert np.isfinite(result.data.loc[:, list(result.feature_names)].to_numpy()).any()
    assert Path(result.processing.loc["001", "log_path"]).is_file()
    assert (
        target / "Features/Saved_outputs/Segments/001/001-segments-epo.fif"
    ).is_file()
    path = next(target.rglob("task.json"))
    temp = target / "Features/temp"
    task = json.loads(path.read_text())
    publish_attempt(path, read_attempt(path, task["record"]), temp)
    assert task["record"]["line_freq"] == ds.line_freq
    retry = prepare_task(path.parent.parent, task["record"], config_path=task["config"])
    interrupted = retry.parent / "Features/temp/001.csv"
    interrupted.parent.mkdir(parents=True)
    interrupted.write_text("partial")
    with pytest.raises(FileNotFoundError):
        read_attempt(retry, task["record"])
    shutil.copyfile(path.parent / "result.json", retry.parent / "result.json")
    with pytest.raises(ValueError, match="different task"):
        read_attempt(retry, task["record"])
    assert (temp / "001.csv").resolve() != interrupted


@pytest.mark.parametrize("policy", ["continue", "raise"])
def test_worker_failure_is_recorded(tmp_path, policy):
    from meganorm.API import Config

    folder = tmp_path / "data/001"
    folder.mkdir(parents=True)
    (folder / "001_rest_meg.fif").write_bytes(b"invalid")
    ds = Dataset(
        name="A", root=folder.parent, task="rest", extension=".fif", device="MEGIN"
    )
    target = tmp_path / "output"
    pipeline = Pipeline(
        config=Config(apply_source_localization=False),
        output_dir=target,
        on_error=policy,
    )
    with pytest.raises(
        RuntimeError, match="All participants failed" if policy == "continue" else None
    ):
        pipeline.run(ds, executor=ProcessExecutor())
    outcome = json.loads(next(target.rglob("result.json")).read_text())
    row = pd.read_csv(target / "processing.csv", dtype=str).iloc[0]
    assert outcome["status"] == row.status == "failed"
    assert row.error_type == outcome["error_type"]
    assert row.error_message == outcome["error_message"]
    assert Path(row.log_path).is_file()
    assert not (target / "Features/temp/001.csv").exists()


def test_changed_configuration_is_a_failed_attempt(tmp_path):
    from meganorm.API import Config
    from meganorm.API._pipeline import WorkerFailure
    from meganorm.API._executors.worker import execute_task

    config_path = tmp_path / "prepared config.json"
    Config(apply_source_localization=False).save(str(config_path))
    info = dict(
        dataset="B",
        participant_id="001",
        rest_record="rest.fif",
        selected_recording=Path("rest.fif"),
        event_record=tmp_path / "event file",
        event_of_interest=17,
        line_freq=None,
    )
    path = prepare_task(tmp_path / "run", info, config_path=config_path)
    record = json.loads(path.read_text())["record"]
    assert record["event_record"] == str(info["event_record"])
    assert record["event_of_interest"] == 17 and record["line_freq"] is None
    config_path.write_text("{}")
    with pytest.raises(ValueError, match="configuration changed"):
        execute_task(path)
    with pytest.raises(WorkerFailure) as failure:
        read_attempt(path, info)
    assert failure.value.log_path.is_file()
    with pytest.raises(ValueError, match="different participant"):
        read_attempt(path, {**info, "dataset": "A"})
    with pytest.raises(FileExistsError):
        execute_task(path)
