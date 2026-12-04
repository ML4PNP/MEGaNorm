"""Local HBR adaptation and portable children, with bounded shared fixtures."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
from pcntoolkit import NormativeModel as Native

from meganorm.API import Dataset, Share
from meganorm.API._provenance import capture_provenance
from meganorm.sharing.errors import SharingError
from meganorm.sharing.pcn_adapter import primitive
from sharing.test_share import features, PUBLIC


def local_features(root, model, *, seed=44, sites=("C",)):
    """One or several local cohorts, using the existing synthetic feature fixture."""
    result = features(root, seed=seed, responses=tuple(model._backend.response_vars))
    n = len(result.data)
    result.data["site"] = [sites[i % len(sites)] for i in range(n)]
    result.data["dataset"] = [f"local_{i % len(sites)}" for i in range(n)]
    cohorts = [
        Dataset(
            name=f"local_{i}",
            root=root / f"cohort_{i}",
            task="rest",
            extension=".fif",
            device="MEGIN",
            units=model.units,
        )
        for i in range(len(sites))
    ]
    result._provenance = capture_provenance(
        model.config, cohorts, result.data, result.feature_names
    )
    return result


def export_child(model, root, name):
    return Share.export(
        model,
        output_dir=root,
        model_id=f"test/{name}",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )


def assert_roundtrip(child, bundle, evaluation, parent):
    restored = Share.load(bundle)
    assert restored.recipe == child.recipe == parent.recipe
    assert restored.units == parent.units
    assert restored._fit_provenance is None
    diagnostics = child.diagnostics()
    restored_diagnostics = restored.diagnostics()
    assert restored_diagnostics.divergences.isna().all()
    pd.testing.assert_frame_equal(
        diagnostics.drop(columns="divergences"),
        restored_diagnostics.drop(columns="divergences"),
    )
    before, after = child.predict(evaluation), restored.predict(evaluation)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            getattr(before, field), getattr(after, field), rtol=1e-6, atol=1e-8
        )
    with zipfile.ZipFile(bundle.path) as archive:
        for name in archive.namelist():
            contents = archive.read(name)
            assert b"PRIVATE_" not in contents
            assert str(child.output_dir).encode() not in contents
            assert b"fitting_keys" not in contents
    return restored


@pytest.mark.parametrize("shared_fit", ["hbr-multi"], indirect=True)
def test_transfer_preserves_transforms_and_parent_and_roundtrips_all_responses(
    shared_fit, tmp_path
):
    parent, parent_bundle, _ = shared_fit
    local = local_features(tmp_path / "local", parent)
    evaluation = local_features(tmp_path / "evaluation", parent, seed=45)
    before = primitive(parent._backend.to_dict())
    posterior = {
        name: parent._backend[name].idata["posterior"].to_dataset().copy(deep=True)
        for name in parent._backend.response_vars
    }
    local_before = local.data.copy(deep=True)
    child = parent.transfer(local, output_dir=tmp_path / "child")
    assert child.capabilities == ("predict",)
    assert child._fit_provenance.training is local._provenance
    assert child._backend.unique_batch_effects == {"sex": ["F", "M"], "site": ["C"]}
    assert list(child._backend.response_vars) == ["roi", "other"]
    for label in ("inscalers", "outscalers"):
        assert {k: v.to_dict() for k, v in getattr(child._backend, label).items()} == {
            k: v.to_dict() for k, v in getattr(parent._backend, label).items()
        }
    for name in parent._backend.response_vars:
        assert posterior[name].identical(
            parent._backend[name].idata["posterior"].to_dataset()
        )
        for parameter in ("mu", "sigma"):
            old = getattr(
                parent._backend[name].likelihood, parameter
            ).basis_function.to_dict()
            new = getattr(
                child._backend[name].likelihood, parameter
            ).basis_function.to_dict()
            expected = dict(old, compute_min=False, compute_max=False)
            assert primitive(new) == primitive(expected)
    assert primitive(parent._backend.to_dict()) == before
    pd.testing.assert_frame_equal(local.data, local_before)
    # Releasing the parent under another identity cannot change the captured parent.
    alternate = export_child(
        parent, tmp_path / "alternate-parent", "alternate-reference"
    )
    bundle = export_child(child, tmp_path / "bundle", "transferred")
    restored = assert_roundtrip(child, bundle, evaluation, parent)
    assert restored.manifest.lineage.parent.bundle_sha256 == parent_bundle.bundle_sha256
    assert restored.manifest.lineage.parent.bundle_sha256 != alternate.bundle_sha256
    assert restored.manifest.lineage.operation == "transfer"
    assert parent._fit_provenance.known_ids <= child._fit_provenance.known_ids
    with pytest.raises(SharingError):
        Share.export(
            child,
            output_dir=tmp_path / "self-parent",
            model_id=parent_bundle.model_id,
            version=parent_bundle.version,
            metadata=PUBLIC,
            metadata_reviewed=True,
        )
    again = Share.export(
        restored, output_dir=tmp_path / "again", metadata_reviewed=True
    )
    assert again.bundle_sha256 == bundle.bundle_sha256
    # Bounds are tied to the fitted basis, even after payload hashes are updated.
    from sharing.test_bundle import rewrite_bundle

    for case in ("short_vector", "negative_scale", "scalar_as_vector"):

        def mutate(contents):
            path = "model/response_0000/regression_model.json"
            state = json.loads(contents[path])
            mu = state["model"]["likelihood"]["mu"]
            if case == "short_vector":
                mu["slope"]["dist_params"][0].pop()
            elif case == "negative_scale":
                mu["slope"]["dist_params"][1][0] = -1
            else:
                mu["intercept"]["mu"]["dist_params"] = [[0.0], [1.0]]
            contents[path] = json.dumps(state).encode()

        bad = tmp_path / f"{case}.zip"
        rewrite_bundle(bundle.path, bad, mutate)
        assert not Share.validate(bad).valid
    for method in (restored.transfer, restored.extend):
        with pytest.raises(ValueError, match="Transferred"):
            method(evaluation, output_dir=tmp_path / "invalid-follow-on")
    # The child can load and predict in a fresh process with no parent files.
    import shutil

    isolated = tmp_path / "isolated"
    isolated.mkdir()
    shutil.copyfile(bundle.path, isolated / "model.zip")
    evaluation.data.to_csv(isolated / "evaluation.csv")
    code = """
from pathlib import Path
import pandas as pd
import numpy as np
from meganorm.API import Share, Dataset, FeatureDataset
from meganorm.API._provenance import capture_provenance
model = Share.load('model.zip')
frame = pd.read_csv('evaluation.csv', index_col='participant_id')
ds = Dataset(name='local_0', root=Path.cwd()/'recordings', task='rest', extension='.fif', device='MEGIN', units=model.units)
record = capture_provenance(model.config, [ds], frame, tuple(model._backend.response_vars))
features = FeatureDataset(frame, tuple(model._backend.response_vars), pd.DataFrame(), pd.DataFrame(), {}, Path.cwd(), {}, record)
result = model.predict(features)
np.savez('actual.npz', predictions=result.predictions, z_scores=result.z_scores)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=isolated,
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2])),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    actual = np.load(isolated / "actual.npz")
    expected = child.predict(evaluation)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            actual[field], getattr(expected, field), rtol=1e-6, atol=1e-8
        )


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_extension_uses_native_synthesis_and_supports_a_sequential_release(
    shared_fit, tmp_path, monkeypatch
):
    original, parent_bundle, _ = shared_fit
    parent = Share.load(parent_bundle)
    local = local_features(tmp_path / "local", parent, sites=("C", "D"))
    evaluation = local_features(
        tmp_path / "evaluation", parent, seed=45, sites=("C", "D")
    )
    calls = []
    synthesize, fit = Native.synthesize, Native.fit

    def observe_synthesis(self, *args, **kwargs):
        calls.append(("synthesize", kwargs))
        return synthesize(self, *args, **kwargs)

    def observe_fit(self, data):
        calls.append(("fit", data.sizes["observations"]))
        return fit(self, data)

    monkeypatch.setattr(Native, "synthesize", observe_synthesis)
    monkeypatch.setattr(Native, "fit", observe_fit)
    np.random.seed(100)
    child = parent.extend(local, output_dir=tmp_path / "extended", n_synth_samples=64)
    assert calls == [
        ("synthesize", dict(n_samples=64, covariate_range_per_batch_effect=True)),
        ("fit", 96),
    ]
    assert set(child._backend.unique_batch_effects["site"]) == {"A", "B", "C", "D"}
    assert (
        child._backend.inscalers["age"].to_dict()
        != parent._backend.inscalers["age"].to_dict()
    )
    assert child.capabilities == ("predict", "transfer", "extend")
    summary = json.loads((child.output_dir / "analysis_summary.json").read_text())
    assert (
        summary["local_participants"] == 32
        and summary["synthetic_reference_participants"] == 64
    )
    assert len(pd.read_csv(child.output_dir / "participants.csv")) == 32
    bundle = export_child(child, tmp_path / "bundle", "extended")
    restored = assert_roundtrip(child, bundle, evaluation, parent)
    assert restored.manifest.lineage.n_synth_samples == 64
    assert restored.manifest.lineage.parent.bundle_sha256 == parent_bundle.bundle_sha256
    with pytest.raises(ValueError, match="overlap"):
        child.extend(local, output_dir=tmp_path / "overlap")
    next_local = local_features(tmp_path / "next-local", child, seed=46, sites=("E",))
    np.random.seed(101)
    grandchild = child.extend(next_local, output_dir=tmp_path / "next-model")
    assert json.loads(grandchild._lineage_json)["n_synth_samples"] == 96
    next_bundle = export_child(grandchild, tmp_path / "next-bundle", "extended-again")
    assert (
        Share.load(next_bundle).manifest.lineage.parent.bundle_sha256
        == bundle.bundle_sha256
    )
    assert original.recipe == grandchild.recipe


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_adaptation_rejects_bad_inputs_before_native_work_and_cleans_failed_output(
    shared_fit, tmp_path, monkeypatch
):
    from meganorm.API import _adaptation

    parent, bundle, _ = shared_fit
    local = local_features(tmp_path / "local", parent)
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        (kwargs["work"] / "partial").write_text("private")
        raise RuntimeError("injected native failure")

    monkeypatch.setattr(_adaptation, "_native_update", fail)
    for operation in ("transfer", "extend"):
        method = getattr(parent, operation)
        altered = copy.deepcopy(local)
        altered.data.loc[altered.data.index[0], "roi"] = np.nan
        with pytest.raises(ValueError, match="changed"):
            method(altered, output_dir=tmp_path / "bad")
        altered = copy.deepcopy(local)
        altered.data.drop(columns="roi", inplace=True)
        with pytest.raises(ValueError, match="provenance"):
            method(altered, output_dir=tmp_path / "bad")
        with pytest.raises(FileExistsError):
            method(local, output_dir=local.output_dir.parent)
        with pytest.raises(ValueError, match="outside"):
            method(local, output_dir=parent.output_dir / "nested")
    for count in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            parent.extend(local, output_dir=tmp_path / "bad", n_synth_samples=count)
    assert not calls
    changed = copy.deepcopy(parent)
    changed._backend.inscalers["age"].m += 0.1
    with pytest.raises(ValueError, match="changed after its release"):
        changed.transfer(local, output_dir=tmp_path / "changed-reference")
    assert not calls
    before = primitive(parent._backend.to_dict())
    frame = local.data.copy(deep=True)
    with pytest.raises(RuntimeError, match="injected"):
        parent.transfer(local, output_dir=tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".failed-*"))
    pd.testing.assert_frame_equal(frame, local.data)
    assert primitive(parent._backend.to_dict()) == before
    assert Share.validate(bundle).valid


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
def test_blr_adaptation_is_explicitly_deferred(shared_fit, tmp_path):
    model, bundle, evaluation = shared_fit
    for parent in (model, Share.load(bundle)):
        for method in (parent.transfer, parent.extend):
            with pytest.raises(SharingError, match="HBR"):
                method(evaluation, output_dir=tmp_path / "child")
    assert not (tmp_path / "child").exists()


def test_plain_dataframe_adaptation_stays_local_and_rejects_reused_participants(
    tmp_path,
):
    from meganorm.API import NormativeModel
    from pcntoolkit import HBR

    model = NormativeModel(
        estimator=HBR(cores=1, chains=2, draws=20, tune=20, progressbar=False),
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=tmp_path / "reference",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    reference = features(tmp_path / "reference-data").data
    model.fit(reference, responses=["roi"], train_fraction=None)
    with pytest.raises(ValueError, match="overlap"):
        model.transfer(reference, output_dir=tmp_path / "overlap")
    local = features(tmp_path / "local-data", seed=44).data
    local["site"] = "C"
    child = model.transfer(local, output_dir=tmp_path / "local-model")
    assert child.recipe is None
    assert child.predict(local).predictions.shape == (32, 1)
    with pytest.raises(ValueError, match="provenance"):
        export_child(child, tmp_path / "bundle", "dataframe-local")


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_unreleased_reference_allows_local_transfer_but_cannot_be_relabelled_later(
    shared_fit, tmp_path
):
    original, _, _ = shared_fit
    parent = copy.deepcopy(original)
    parent._release_json = parent._bundle_sha256 = None
    local = local_features(tmp_path / "local", parent)
    child = parent.transfer(local, output_dir=tmp_path / "child")
    assert child.predict(local).predictions.shape == (32, 1)
    for before_or_after in ("before", "after"):
        with pytest.raises(ValueError, match="Export the reference first"):
            export_child(child, tmp_path / before_or_after, "unreleased-child")
        if before_or_after == "before":
            export_child(parent, tmp_path / "parent", "late-reference")
    assert not (tmp_path / "before").exists() and not (tmp_path / "after").exists()


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_extension_missing_synthetic_category_fails_before_fit(
    shared_fit, tmp_path, monkeypatch
):
    from meganorm.API._pcntoolkit import prepare_data

    parent, _, _ = shared_fit
    reference = features(tmp_path / "reference")
    prepared = prepare_data(
        reference.data.reset_index(),
        responses=["roi"],
        covariates=["age"],
        batch_effects=["sex", "site"],
        participant_id="participant_id",
        train_fraction=None,
        random_state=0,
    )
    synth = prepared.isel(observations=slice(0, 16))
    monkeypatch.setattr(Native, "synthesize", lambda *a, **k: synth.copy(deep=True))

    def no_fit(*args, **kwargs):
        raise AssertionError("Missing synthetic categories reached fitting")

    monkeypatch.setattr(Native, "fit", no_fit)
    local = local_features(tmp_path / "local", parent)
    with pytest.raises(ValueError, match="omitted a batch category"):
        parent.extend(local, output_dir=tmp_path / "child", n_synth_samples=16)
    assert not (tmp_path / "child").exists()
