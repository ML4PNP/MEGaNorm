"""Model jobs, submitter and collector run in separate Python processes."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pcntoolkit import HBR
from meganorm.API import NormativeModel, Share, SlurmExecutor
from meganorm.API._executors.checkpoint import CoordinationError
from support.features import PUBLIC, features

RESPONSES = ["zeta", "alpha", "beta"]


def test_detached_hbr_multibatch_roundtrip(tmp_path, monkeypatch):
    commands = tmp_path / "scheduler"
    commands.mkdir()
    script = commands / "shim"
    script.write_text("#!" + sys.executable + "\n" + """import json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
if Path(sys.argv[0]).name=='sbatch':
    number=str(1+len(list(root.glob('*.sh'))))
    (root/(number+'.sh')).write_text(sys.stdin.read())
    name=next(arg.split('=',1)[1] for arg in sys.argv if arg.startswith('--job-name='))
    (root/(number+'.json')).write_text(json.dumps([name,'PENDING']))
    print(number)
elif Path(sys.argv[0]).name=='sacct':
    for number in sys.argv[sys.argv.index('--jobs')+1].split(','):
        name,state=json.loads((root/(number+'.json')).read_text())
        print('|'.join([number,state,name]))
elif Path(sys.argv[0]).name=='scancel':
    f=root/(sys.argv[-1]+'.json')
    name,_=json.loads(f.read_text())
    f.write_text(json.dumps([name,'CANCELLED']))
""")
    script.chmod(0o700)
    for name in ("sbatch", "sacct", "squeue", "scancel"):
        (commands / name).symlink_to(script)
    monkeypatch.setenv("PATH", str(commands) + os.pathsep + os.environ["PATH"])
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (repo, repo / "tests"))))
    setup = """
from pathlib import Path
from pcntoolkit import HBR
from meganorm.API import NormativeModel,SlurmExecutor
from support.features import features
names=['zeta','alpha','beta']
data=features(Path('features').resolve(),responses=names)
model=NormativeModel(estimator=HBR(chains=2,cores=1,draws=12,tune=12,progressbar=False),
                     covariates=['age'],batch_effects=['sex','site'],output_dir='models/reference',save_plots=False,save_native_results=True)
"""

    def process(code):
        subprocess.run(
            [sys.executable, "-c", code], cwd=tmp_path, check=True, timeout=360
        )

    process(setup + """
run=SlurmExecutor().submit(model,data,responses=names,batch_size=2,verbosity="quiet")
assert run.status().job_id.tolist()==['1','2']
""")
    root = tmp_path / "models" / "reference"
    run = SlurmExecutor.open_run(root)
    assert (
        json.loads((run.directory / "state.json").read_text())["verbosity"] == "quiet"
    )
    assert run.status().responses.tolist() == [("zeta", "beta"), ("alpha",)]
    assert run.status().state.tolist() == ["PENDING", "PENDING"]
    worker = subprocess.run(
        ["sh", str(commands / "1.sh")],
        check=True,
        cwd=tmp_path,
        timeout=360,
        capture_output=True,
        text=True,
    )
    assert "Sampling: []" not in worker.stderr
    assert "Fitting models" not in worker.stdout
    assert "MEGaNorm:" not in worker.stdout
    job = commands / "2.json"
    job.write_text(json.dumps([json.loads(job.read_text())[0], "OUT_OF_MEMORY"]))
    with pytest.raises(CoordinationError, match="Incomplete fit"):
        run.collect()
    run.resubmit(executor=SlurmExecutor(memory="16G"))
    assert run.status().job_id.tolist() == ["1", "3"]
    subprocess.run(
        ["sh", str(commands / "3.sh")], check=True, cwd=tmp_path, timeout=360
    )
    process("""
from meganorm.API import SlurmExecutor
run=SlurmExecutor.open_run('models/reference')
model,results=run.collect()
assert list(results.responses)==list(run.responses)==list(results.metrics.index)
assert list(results.predictions)==list(run.responses)
assert model.diagnostics().divergences.notna().all()
""")
    model, result = run.collect()
    for split in ("train", "test"):
        path = result.paths[f"z_scores_{split}"]
        assert path == root / "results" / f"z_scores_{split}.csv"
        assert pd.read_csv(path, index_col=0).columns.tolist() == RESPONSES
        assert (root / "results" / "native" / f"statistics_{split}.csv").is_file()
    assert not list((root / "results").rglob("*.lock"))
    assert (root / "model" / "normative_model.json").is_file()
    assert not (root / "Normative_models").exists()

    # Pre-layout submissions used version 1 and had no export option.
    # Replay completed worker receipts in that format, then reopen again.
    import shutil
    import cloudpickle

    legacy_root = tmp_path / "old-fit"
    old = legacy_root / ".meganorm-fit"
    shutil.copytree(run.directory, old)
    state_path = old / "state.json"
    old_state = json.loads(state_path.read_text())
    old_state.update(version=1, root=str(legacy_root))
    old_state.pop("collected")
    state_path.write_text(json.dumps(old_state))
    checkpoint = old / "plan.pkl"
    original_model, plan, runtime = cloudpickle.loads(checkpoint.read_bytes())
    original_model.output_dir = legacy_root
    del original_model.save_native_results
    checkpoint.write_bytes(cloudpickle.dumps((original_model, plan, runtime)))
    _, legacy = SlurmExecutor.open_run(legacy_root).collect()
    assert legacy.paths["predictions"] == legacy_root / "predictions.csv"
    assert (legacy_root / "Normative_models" / "results" / "Z_train.csv").is_file()
    timestamp = legacy.paths["predictions"].stat().st_mtime_ns
    _, reopened = SlurmExecutor.open_run(legacy_root).collect()
    assert reopened.paths == legacy.paths
    assert legacy.paths["predictions"].stat().st_mtime_ns == timestamp
    assert not (legacy_root / "results").exists()
    data = features(tmp_path / "features", responses=RESPONSES)
    local = NormativeModel(
        estimator=HBR(chains=2, cores=1, draws=12, tune=12, progressbar=False),
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=tmp_path / "serial",
        save_native_results=True,
        save_plots=False,
    )
    reference = local.fit(data, responses=RESPONSES)
    pd.testing.assert_frame_equal(result.participants, reference.participants)
    assert result.summary == reference.summary
    assert result.paths.keys() == reference.paths.keys()
    assert model._fit_provenance == local._fit_provenance
    assert result.training_runtime == reference.training_runtime
    assert result.test.Yhat.dims == reference.test.Yhat.dims
    assert list(result.metrics.index) == RESPONSES
    assert np.isfinite(result.predictions.to_numpy()).all()
    # Different chains sample independent posteriors. Compare identical fitted
    # states across serialization, rather than expecting independently fitted means to agree.
    calibration, evaluation = features(
        tmp_path / "new", seed=91, responses=RESPONSES
    ).train_test_split()

    def roundtrip(parent, name):
        before = parent.predict(evaluation).predictions
        bundle = Share.export(
            parent,
            output_dir=tmp_path / name,
            model_id="test/" + name,
            version="0.1.0",
            metadata=PUBLIC,
            metadata_reviewed=True,
        )
        loaded = Share.load(bundle)
        after = loaded.predict(evaluation).predictions
        assert list(after) == list(before) == RESPONSES
        assert after.index.equals(before.index) and before.index.equals(
            evaluation.data.index
        )
        for response in RESPONSES:
            np.testing.assert_allclose(
                before[response], after[response], rtol=1e-6, atol=1e-8
            )
        return loaded

    loaded = roundtrip(model, "parent")
    roundtrip(loaded.transfer(calibration, output_dir=tmp_path / "adapt"), "child")
    receipt = run.directory / "0" / "1" / "complete.json"
    saved = json.loads(receipt.read_text())
    for invalid in (["zeta"], ["zeta", "zeta"], ["beta", "zeta"]):
        receipt.write_text(json.dumps(dict(saved, responses=invalid)))
        with pytest.raises(CoordinationError):
            run.collect()
    receipt.write_text(json.dumps(saved))
    import hashlib

    checkpoint = receipt.parent / "results.pkl"
    part, train, test = cloudpickle.loads(checkpoint.read_bytes())
    part.regression_models["zeta"] = part["beta"]
    checkpoint.write_bytes(cloudpickle.dumps((part, train, test)))
    saved["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(saved))
    with pytest.raises(CoordinationError, match="batch 0"):
        run.collect()
    run.resubmit()
    assert run.status().job_id.tolist() == ["4", "3"]
    run.cancel()
    assert run.status().state.tolist() == ["CANCELLED", "COMPLETED"]


def test_submit_dispatch_and_run_directory(tmp_path):
    from typing import get_overloads
    from meganorm.API import Config, Pipeline

    executor = SlurmExecutor()
    project = tmp_path / "project"
    pipe = Pipeline(config=Config(), output_dir=project / "features" / "reference")
    model = NormativeModel(
        estimator=HBR(),
        covariates=["age"],
        output_dir=project / "models" / "reference",
    )
    assert len(get_overloads(SlurmExecutor.submit)) == 4
    with pytest.raises(TypeError, match="batch_size"):
        executor.submit(pipeline=pipe, datasets=[], batch_size=1)
    with pytest.raises(TypeError, match="coordinator_time"):
        executor.submit(
            model=model, features=None, responses=["alpha"], coordinator_time="01:00:00"
        )
    with pytest.raises(TypeError, match="FeatureDataset"):
        executor.submit(model=model, features=None, responses=["alpha"])
    with pytest.raises(TypeError, match="Pipeline or NormativeModel"):
        executor.submit(object(), [])
    with pytest.raises(ValueError, match="No detached SLURM run"):
        executor.open_run(project)
    root = model.output_dir
    (root / ".meganorm-fit").mkdir(parents=True)
    (root / ".meganorm-slurm").mkdir()
    (root / ".meganorm-slurm" / "current.json").write_text("{}")
    with pytest.raises(ValueError, match="Ambiguous"):
        executor.open_run(root)
