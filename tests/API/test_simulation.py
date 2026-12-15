"""Simulation uses the fitted response mappings and portable design metadata."""

import numpy as np
import pandas as pd
import pytest

from meganorm.API import Share


@pytest.mark.parametrize("shared_fit", ["blr", "hbr-multi"], indirect=True)
def test_seeded_simulation_roundtrip(shared_fit):
    model, bundle, _ = shared_fit
    loaded = Share.load(bundle)
    options = dict(
        n=50, covariates={"age": (20, 30)}, random_state=42, verbosity="quiet"
    )
    sample = model.simulate(**options)
    assert sample.age.between(20, 30).all() and sample.age.nunique() == 50
    assert set(sample.site) == {"A", "B"}
    assert sample.index.is_unique and sample.index.name == "synthetic_id"
    names = model.response_table.response.tolist()
    pd.testing.assert_frame_equal(
        sample[names], loaded.simulate(responses=names[::-1], **options)[names]
    )
    design = sample.loc[:, [*model.covariates, *model.batch_effects]]
    pd.testing.assert_frame_equal(
        sample, model.simulate(design, random_state=42, verbosity="quiet")
    )
    one = loaded.simulate(design.iloc[:1], verbosity="quiet")
    assert len(one) == 1 and np.isfinite(one[names]).all().all()


def test_numeric_categories_and_spatial_selection(tmp_path):
    from pcntoolkit import BLR
    from meganorm.API import Config, NormativeModel
    from support.features import features, PUBLIC

    names = ["Exponent____Cz", "Exponent____Pz", "Offset____Cz"]
    data = features(
        tmp_path, responses=names, config=Config(which_layout=None), numeric_sex=True
    )
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age", "sex"],
        batch_effects=["site"],
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(data, responses=names, train_fraction=None, verbosity="quiet")
    bundle = Share.export(
        model,
        output_dir=tmp_path / "bundles",
        model_id="test/categories",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    loaded = Share.load(bundle)
    assert loaded.simulation_inputs["categorical_levels"] == {"sex": [0, 1]}
    both = loaded.select_responses(feature="Exponent", channels=["Cz", "Pz"])
    assert both == names[:2]
    frame = loaded.simulate(n=2, responses=both, random_state=10)
    assert set(frame.sex) == {0, 1} and set(frame.site) == {"A", "B"}
    assert frame.age.between(20, 70).all()
    assert frame.columns.tolist() == ["age", "sex", "site", *both]
    for options in [
        dict(covariates={"sex": [0, 2]}),
        dict(batch_effects={"site": "unknown"}),
        dict(responses=[names[0]] * 2),
    ]:
        with pytest.raises(ValueError):
            loaded.simulate(n=2, **options)
    with pytest.raises(ValueError, match="region"):
        loaded.select_responses(regions="occipital")


def test_region_selection():
    from meganorm.API._simulation import response_table
    from types import SimpleNamespace

    names = [
        "Power__Alpha__frontal",
        "ERP__rare__P600__mean_amplitude_uV__ROI:posterior",
    ]
    model = SimpleNamespace(
        is_fitted=True,
        _validate_fitted_contract=lambda **kwargs: None,
        recipe=SimpleNamespace(to_dict=lambda: {"config": {"which_layout": "lobe"}}),
        _backend=SimpleNamespace(response_vars=names),
        manifest=None,
    )
    assert response_table(model).region.tolist() == ["frontal", "posterior"]


def test_batch_free_model_matches_native_synthesis(tmp_path, monkeypatch):
    from pcntoolkit import BLR
    from meganorm.API import NormativeModel
    from meganorm.API._simulation import native_design
    from support.features import features
    import hashlib

    data = features(tmp_path)
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(data, responses=["roi"], train_fraction=None, verbosity="quiet")
    design = pd.DataFrame({"age": [22.0, 25.0, 30.0]})
    simulated = model.simulate(design, random_state=10, verbosity="quiet")
    key = int.from_bytes(hashlib.sha256(b"roi").digest()[:16], "big")
    rng = np.random.default_rng([10, key])
    monkeypatch.setattr(np.random, "randn", lambda *shape: rng.standard_normal(shape))
    native = model._backend.synthesize(
        data=native_design(simulated[["age"]], model._backend, ["roi"])
    )
    np.testing.assert_allclose(simulated.roi, native.Y.values[:, 0])
