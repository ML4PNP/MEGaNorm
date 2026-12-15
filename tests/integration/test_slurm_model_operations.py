"""Detached fitted-model operations use real HBR states and a local scheduler."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import cloudpickle
import numpy as np
import pandas as pd
import pytest

from meganorm.API import Share, SlurmExecutor
from meganorm.API._executors import modeling as _model_run, scheduler as executors
from meganorm.API._executors.checkpoint import CoordinationError
from meganorm.sharing.pcn_adapter import fitted_state_digest
from support.adaptation import local_features, export_child, assert_roundtrip


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    scripts, states, calls = {}, {}, []

    def command(args, **kwargs):
        calls.append(args)
        if args[0] == "sbatch":
            number = str(len(scripts) + 1)
            path = tmp_path / f"job-{number}.sh"
            path.write_text(kwargs["input"])
            scripts[number] = path
            states[number] = "PENDING"
            return SimpleNamespace(returncode=0, stdout=number, stderr="")
        if args[0] == "scancel":
            states[args[1]] = "CANCELLED"
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(args)

    monkeypatch.setattr(SlurmExecutor, "check_environment", lambda self: None)
    monkeypatch.setattr(executors, "_command", command)
    monkeypatch.setattr(
        _model_run,
        "_scheduler_states",
        lambda jobs: {j["id"]: states[j["id"]] for j in jobs},
    )
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (repo, repo / "tests"))))

    def execute(number):
        result = subprocess.run(
            ["sh", str(scripts[number])],
            capture_output=True,
            text=True,
            timeout=360,
        )
        assert result.returncode == 0, result.stderr
        assert "Sampling: []" not in result.stderr
        assert "MEGaNorm:" not in result.stdout
        states[number] = "COMPLETED"

    return SimpleNamespace(scripts=scripts, states=states, calls=calls, execute=execute)


@pytest.mark.parametrize("shared_fit", ["hbr-multi"], indirect=True)
@pytest.mark.parametrize("operation", ["predict", "transfer", "extend"])
def test_detached_operations_reopen_recover_collect_and_share(
    shared_fit,
    scheduler,
    tmp_path,
    operation,
    monkeypatch,
):
    original, bundle, evaluation = shared_fit
    parent = Share.load(bundle)
    before = fitted_state_digest(parent._backend)
    if operation == "predict":
        inputs, held_out = evaluation, evaluation
    else:
        inputs, held_out = local_features(tmp_path / "local", parent).train_test_split(
            stratify=parent.batch_effects,
        )
    original_data = inputs.data.copy(deep=True)
    options = dict(n_synth_samples=64) if operation == "extend" else {}
    root = tmp_path / operation
    run = SlurmExecutor().submit(
        parent,
        inputs,
        operation=operation,
        output_dir=root,
        batch_size=1,
        verbosity="quiet",
        **options,
    )
    assert run.operation == operation
    assert run.responses == tuple(parent._backend.response_vars)
    assert run.status().job_id.tolist() == ["1", "2"]
    if operation == "extend":
        first = cloudpickle.loads((run.directory / "0" / "input.pkl").read_bytes())[2]
        second = cloudpickle.loads((run.directory / "1" / "input.pkl").read_bytes())[2]
        assert first.X.identical(second.X)
        assert first.batch_effects.identical(second.batch_effects)
        assert first.sizes["observations"] == 64
    # Resume a saved script from before the internal module reorganization.
    script = scheduler.scripts["1"]
    script.write_text(
        script.read_text().replace(
            "meganorm.API._executors.modeling", "meganorm.API._model_run"
        )
    )
    if operation == "transfer":
        # A previous release recorded this dataclass under its original module.
        checkpoint = run.directory / "plan.pkl"
        snapshot = cloudpickle.loads(checkpoint.read_bytes())
        plan_type = type(snapshot[1].adaptation)
        legacy = ModuleType("meganorm.API._adaptation")
        legacy._AdaptationPlan = plan_type
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, legacy.__name__, legacy)
            patch.setattr(plan_type, "__module__", legacy.__name__)
            checkpoint.write_bytes(cloudpickle.dumps(snapshot))
        assert legacy.__name__.encode() in checkpoint.read_bytes()
    scheduler.execute("1")
    scheduler.states["2"] = "OUT_OF_MEMORY"
    run = SlurmExecutor.open_run(root)
    with pytest.raises(CoordinationError, match=f"Incomplete {operation}"):
        run.collect()
    assert not (root / "predictions.csv").exists()
    assert not (root / "analysis_summary.json").exists()
    first_bytes = (run.directory / "0" / "1" / "results.pkl").read_bytes()
    run.resubmit(executor=SlurmExecutor(memory="16G"))
    assert run.status().job_id.tolist() == ["1", "3"]
    scheduler.execute("3")
    assert (run.directory / "0" / "1" / "results.pkl").read_bytes() == first_bytes

    # No scheduler is needed to reopen committed worker receipts in a new process.
    collector = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import cloudpickle,sys
from pathlib import Path
from meganorm.API import SlurmExecutor
run=SlurmExecutor.open_run(sys.argv[1])
assert run.status().state.eq('COMPLETED').all()
Path(sys.argv[2]).write_bytes(cloudpickle.dumps(run.collect()))
""",
            str(root),
            str(tmp_path / "collected.pkl"),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert collector.returncode == 0, collector.stderr
    collected = cloudpickle.loads((tmp_path / "collected.pkl").read_bytes())
    files = [p for p in root.iterdir() if p.is_file()]
    mtimes = {p: p.stat().st_mtime_ns for p in files}
    repeated = run.collect()
    assert mtimes == {p: p.stat().st_mtime_ns for p in files}
    if operation == "predict":
        inline = parent.predict(inputs, verbosity="quiet")
        for field in ("predictions", "z_scores"):
            pd.testing.assert_frame_equal(
                getattr(collected, field), getattr(repeated, field)
            )
            pd.testing.assert_frame_equal(
                getattr(collected, field), getattr(inline, field), rtol=1e-6, atol=1e-8
            )
        assert collected.participant_index == tuple(inputs.data.index)
    else:
        assert collected.recipe == parent.recipe
        assert collected.units == parent.units
        assert collected._fit_provenance == repeated._fit_provenance
        assert list(collected._backend.response_vars) == list(run.responses)
        assert collected.diagnostics().divergences.notna().all()
        expected = {"C"} if operation == "transfer" else {"A", "B", "C"}
        assert set(collected._backend.unique_batch_effects["site"]) == expected
        assert json.loads(collected._lineage_json)["parent"] == json.loads(
            parent._release_json
        )
        child_bundle = export_child(collected, tmp_path / "bundles", operation)
        assert_roundtrip(collected, child_bundle, held_out, parent)
    assert fitted_state_digest(parent._backend) == before
    pd.testing.assert_frame_equal(original_data, inputs.data)

    # A content-valid receipt cannot hide reordered participants or divergent scalers.
    checkpoint = run.directory / "0" / "1" / "results.pkl"
    part, ids = cloudpickle.loads(checkpoint.read_bytes())
    if operation == "predict":
        ids = ids[::-1]
    else:
        part.inscalers["age"].m += 0.1
    checkpoint.write_bytes(cloudpickle.dumps((part, ids)))
    receipt = checkpoint.with_name("complete.json")
    payload = json.loads(receipt.read_text())
    payload["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(payload))
    with pytest.raises(CoordinationError, match="batch"):
        run.collect()
    run.resubmit()
    assert len(scheduler.scripts) == (5 if operation == "extend" else 4)
    run.cancel()
    assert "CANCELLED" in run.status().state.values


@pytest.mark.parametrize("shared_fit", ["hbr-multi"], indirect=True)
def test_operation_preflight_never_submits_invalid_inputs(
    shared_fit, scheduler, tmp_path
):
    model, bundle, evaluation = shared_fit
    local = local_features(tmp_path / "local", model)
    executor = SlurmExecutor()
    root = tmp_path / "invalid"
    for operation in ("predict", "transfer", "extend"):
        changed = copy.deepcopy(evaluation)
        changed.data.iloc[0, changed.data.columns.get_loc("roi")] = np.nan
        with pytest.raises(ValueError):
            executor.submit(model, changed, operation=operation, output_dir=root)
        with pytest.raises(ValueError, match="outside"):
            executor.submit(
                model,
                evaluation,
                operation=operation,
                output_dir=model.output_dir / "nested",
            )
        with pytest.raises(FileExistsError):
            executor.submit(model, evaluation, operation=operation, output_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown batch"):
        executor.submit(model, local, operation="predict", output_dir=root)
    with pytest.raises(ValueError, match="overlap"):
        from support.features import features

        executor.submit(
            model,
            features(
                model.output_dir.parent,
                multi=True,
                responses=model._backend.response_vars,
            ),
            operation="transfer",
            output_dir=root,
        )
    with pytest.raises(ValueError, match="positive integer"):
        executor.submit(
            model, local, operation="extend", output_dir=root, n_synth_samples=0
        )
    with pytest.raises(ValueError, match="operation must"):
        executor.submit(model, evaluation, operation="unknown", output_dir=root)
    with pytest.raises(TypeError):
        executor.submit(
            model, evaluation, operation="predict", output_dir=root, train_fraction=0.8
        )
    assert not root.exists()
    assert not scheduler.calls


@pytest.mark.parametrize("shared_fit", ["hbr-multi"], indirect=True)
def test_detached_simulation_reopen_and_retry(shared_fit, scheduler, tmp_path):
    parent = Share.load(shared_fit[1])
    options = dict(
        groups=[
            dict(n=4, batch_effects={"site": "A"}),
            dict(n=6, batch_effects={"site": "B"}),
        ],
        covariates={"age": (20, 30)},
        responses=["other", "roi"],
        random_state=321,
        verbosity="quiet",
    )
    expected = parent.simulate(**options)
    root = tmp_path / "synthetic"
    run = SlurmExecutor().submit(
        parent, operation="simulate", output_dir=root, batch_size=1, **options
    )
    scheduler.execute("1")
    scheduler.states["2"] = "FAILED"
    with pytest.raises(CoordinationError, match="Incomplete simulate"):
        run.collect()
    run.resubmit()
    assert run.status().job_id.tolist() == ["1", "3"]
    scheduler.execute("3")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from meganorm.API import SlurmExecutor; SlurmExecutor.open_run(sys.argv[1]).collect().to_pickle(sys.argv[2])",
            str(root),
            str(tmp_path / "result.pkl"),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    actual = pd.read_pickle(tmp_path / "result.pkl")
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.site.tolist() == ["A"] * 4 + ["B"] * 6
    assert actual.attrs == json.loads((root / "simulation.json").read_text())
    assert (root / "simulation.csv").is_file()
