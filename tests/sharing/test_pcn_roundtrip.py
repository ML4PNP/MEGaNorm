"""Same public prediction API and native numerical parity, including a fresh process."""

import copy
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from meganorm.API import Share
from meganorm.API._pcntoolkit import prepare_data, extract_test_outputs


def test_native_original_and_loaded_parity_without_refitting(
    shared_fit, tmp_path, monkeypatch
):
    model, bundle, features = shared_fit
    original = copy.deepcopy(model._backend.to_dict())
    frame = features.data.copy(deep=True)
    responses = list(model._backend.response_vars)
    native = copy.deepcopy(model._backend)
    native.save_dir = str(tmp_path / "native")
    prepared = prepare_data(
        frame.reset_index(),
        responses=responses,
        covariates=model.covariates,
        batch_effects=model.batch_effects,
        participant_id="participant_id",
        train_fraction=None,
        random_state=0,
    )
    native.predict(prepared)
    expected, z, _ = extract_test_outputs(native, prepared, responses, evaluate=False)

    def no_fit(*args, **kwargs):
        raise AssertionError("Prediction must not fit models, scalers or bases")

    monkeypatch.setattr(type(model._backend), "fit", no_fit)
    for scaler in (
        *model._backend.inscalers.values(),
        *model._backend.outscalers.values(),
    ):
        monkeypatch.setattr(type(scaler), "fit", no_fit)
    from pcntoolkit.math_functions.basis_function import BasisFunction

    monkeypatch.setattr(BasisFunction, "fit", no_fit)
    for candidate in (model, Share.load(bundle)):
        result = candidate.predict(features)
        np.testing.assert_allclose(result.predictions, expected, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(result.z_scores, z, rtol=1e-6, atol=1e-8)
        assert tuple(result.predictions.index) == tuple(frame.index)
        assert list(result.predictions.columns) == responses
    assert model._backend.to_dict() == original
    pd.testing.assert_frame_equal(features.data, frame)


def test_fresh_process_load_after_producer_directory_is_unavailable(
    shared_fit, tmp_path
):
    model, bundle, features = shared_fit
    import shutil

    shutil.copyfile(bundle.path, tmp_path / "model.zip")
    features.data.to_pickle(
        tmp_path / "features.pkl"
    )  # trusted local fixture; never part of bundle
    (tmp_path / "recipe.json").write_text(features.recipe._json)
    expected = model.predict(features)
    np.savez(
        tmp_path / "expected.npz",
        predictions=expected.predictions,
        z_scores=expected.z_scores,
    )
    code = """
import json
from pathlib import Path
import numpy as np
import pandas as pd
from meganorm.API import Share, Dataset, FeatureDataset
from meganorm.API._provenance import capture_provenance
model=Share.load('model.zip')
frame=pd.read_pickle('features.pkl')
record=capture_provenance(model.config,[Dataset(name=n,root=Path.cwd()/n,task='rest',extension='.fif',device='MEGIN',units={'age':'years','weight':'kg'}) for n in ['reference_a','reference_b']],frame,tuple(model._backend.response_vars))
features=FeatureDataset(frame,tuple(model._backend.response_vars),pd.DataFrame(),pd.DataFrame(),{},Path.cwd(),{},record)
result=model.predict(features)
expected=np.load('expected.npz')
np.testing.assert_allclose(result.predictions,expected['predictions'],rtol=1e-6,atol=1e-8)
np.testing.assert_allclose(result.z_scores,expected['z_scores'],rtol=1e-6,atol=1e-8)
assert model._fit_provenance is None
"""
    # Original native output folder is unavailable throughout reconstruction.
    directory = model.output_dir
    moved = directory.with_name(directory.name + "-unavailable")
    directory.rename(moved)
    try:
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        moved.rename(directory)
    assert result.returncode == 0, result.stderr


def test_shashb_preserves_native_likelihood_and_parameter_state(tmp_path):
    from pcntoolkit import HBR, SHASHbLikelihood, make_prior
    from meganorm.API import NormativeModel
    from support.features import features, PUBLIC

    likelihood = SHASHbLikelihood(
        mu=make_prior(
            linear=True,
            intercept=make_prior(random=True),
            slope=make_prior(dist_name="Normal", dist_params=(0.0, 1.0)),
        ),
        sigma=make_prior(
            dist_name="Normal", dist_params=(0.0, 1.0), mapping="softplus"
        ),
        epsilon=make_prior(dist_name="Normal", dist_params=(0.0, 0.5)),
        delta=make_prior(
            dist_name="Normal",
            dist_params=(1.0, 0.5),
            mapping="softplus",
            mapping_params=(0.0, 1.0, 0.6),
        ),
    )
    model = NormativeModel(
        estimator=HBR(
            likelihood=likelihood,
            cores=1,
            chains=2,
            draws=20,
            tune=20,
            progressbar=False,
        ),
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(features(tmp_path), responses=["roi"], train_fraction=None)
    bundle = Share.export(
        model,
        output_dir=tmp_path / "bundle",
        model_id="test/shash",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    loaded = Share.load(bundle)
    from meganorm.sharing.pcn_adapter import primitive

    assert primitive(loaded._backend["roi"].likelihood.to_dict()) == primitive(
        model._backend["roi"].likelihood.to_dict()
    )
    evaluation = features(tmp_path / "test", seed=43)
    original = model.predict(evaluation)
    restored = loaded.predict(evaluation)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            getattr(restored, field), getattr(original, field), rtol=1e-6, atol=1e-8
        )
    again = Share.export(loaded, output_dir=tmp_path / "again", metadata_reviewed=True)
    assert again.bundle_sha256 == bundle.bundle_sha256

    # Reuse this fitted SHASHb fixture to cover transfer without another base fit.
    from support.adaptation import local_features, export_child, assert_roundtrip

    local = local_features(tmp_path / "local", loaded)
    child = loaded.transfer(local, output_dir=tmp_path / "local-model")
    child_bundle = export_child(child, tmp_path / "local-bundle", "shash-local")
    restored_child = assert_roundtrip(
        child,
        child_bundle,
        local_features(tmp_path / "local-evaluation", loaded, seed=45),
        loaded,
    )
    assert restored_child._backend["roi"].likelihood.to_dict()["name"] == "SHASHb"


import pytest


@pytest.mark.parametrize("setting", ["identity", "polynomial"])
def test_blr_scaler_and_basis_definitions_roundtrip(tmp_path, setting):
    from pcntoolkit import BLR
    from pcntoolkit.math_functions.basis_function import PolynomialBasisFunction
    from meganorm.API import NormativeModel
    from support.features import features, PUBLIC

    estimator = (
        BLR(basis_function_mean=PolynomialBasisFunction(degree=2))
        if setting == "polynomial"
        else BLR()
    )
    model = NormativeModel(
        estimator=estimator,
        covariates=["age"],
        batch_effects=["site"],
        input_scaler="none" if setting == "identity" else "standardize",
        output_scaler="none" if setting == "identity" else "standardize",
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(features(tmp_path), responses=["roi"], train_fraction=None)
    bundle = Share.export(
        model,
        output_dir=tmp_path / "bundle",
        model_id="test/blr",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    loaded = Share.load(bundle)
    evaluation = features(tmp_path / "test", seed=43)
    np.testing.assert_allclose(
        loaded.predict(evaluation).z_scores,
        model.predict(evaluation).z_scores,
        rtol=1e-6,
        atol=1e-8,
    )


def test_two_idp_reference_and_single_cohort_child(tmp_path):
    from pcntoolkit import HBR
    from meganorm.API import NormativeModel
    from meganorm.sharing.errors import PrivacyError
    from support.features import PUBLIC, features
    from support.adaptation import local_features

    names = ["Exponent____all", "Offset____all"]
    reference = features(tmp_path / "cohorts", responses=names)
    train, test = reference.train_test_split(stratify=["sex", "site"])
    model = NormativeModel(
        estimator=HBR(chains=2, cores=1, draws=15, tune=15, progressbar=False),
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=tmp_path / "reference",
        save_plots=False,
    )
    model.fit(train, responses=names, test_data=test, train_fraction=None)

    def verify_bundle(model, held_out, version_name):
        original = model.predict(held_out)
        bundle = Share.export(
            model,
            output_dir=tmp_path / version_name,
            model_id="test/" + version_name,
            version="0.1.0",
            metadata=PUBLIC,
            metadata_reviewed=True,
        )
        loaded = Share.load(bundle)
        assert [response.name for response in loaded.manifest.responses] == names
        restored = loaded.predict(held_out)
        for label in ("predictions", "z_scores"):
            before, after = getattr(original, label), getattr(restored, label)
            assert before.index.equals(held_out.data.index) and before.index.equals(
                after.index
            )
            assert list(after) == list(before) == names
            for name in names:
                np.testing.assert_allclose(
                    before[name], after[name], rtol=1e-6, atol=1e-8, equal_nan=False
                )
        return loaded

    loaded = verify_bundle(model, test, "parent")
    local = local_features(tmp_path / "local", loaded)
    calibration, evaluation = local.train_test_split(stratify=["sex", "site"])
    child = loaded.transfer(calibration, output_dir=tmp_path / "adapt")
    verify_bundle(child, evaluation, "child")
    model._backend.regression_models[names[0]] = model._backend[names[1]]
    with pytest.raises(PrivacyError):
        Share.export(
            model,
            output_dir=tmp_path / "swapped",
            model_id="test/swapped",
            version="0.1.0",
            metadata=PUBLIC,
            metadata_reviewed=True,
        )
