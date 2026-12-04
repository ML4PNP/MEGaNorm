"""Complete MEGaNorm models: Dataset metadata, portable recipes and same-type load."""

import copy
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from pcntoolkit import BLR, HBR
from meganorm.API import Config, Dataset, FeatureDataset, NormativeModel, Share
from meganorm.API._provenance import capture_provenance

PUBLIC = dict(
    title="Synthetic reference",
    description="Software verification fixture.",
    authors=["Test group"],
    license="CC-BY-4.0",
    datasets=[
        dict(
            name="Reference A",
            description="Synthetic cohort A",
            input_profiles=["input_001"],
        ),
        dict(
            name="Reference B",
            description="Synthetic cohort B",
            input_profiles=["input_001"],
        ),
    ],
)


def features(
    root, *, seed=42, responses=("roi",), units=None, config=None, multi=False
):
    rng = np.random.default_rng(seed)
    n = 32
    frame = pd.DataFrame(
        dict(
            age=np.tile(np.linspace(20, 70, 16), 2),
            site=np.repeat(["A", "B"], 16),
            sex=["F", "M"] * 16,
            dataset=np.repeat(["reference_a", "reference_b"], 16),
            weight=rng.uniform(50, 90, n),
        ),
        index=pd.Index(
            [f"PRIVATE_{seed}_{i:03}" for i in range(n)], name="participant_id"
        ),
    )
    for i, name in enumerate(responses):
        frame[name] = (i + 1) * (1 + 0.03 * frame.age + rng.normal(0, 0.3, n))
    datasets = [
        Dataset(
            name=name,
            root=root / name,
            task="rest",
            extension=".fif",
            device="MEGIN",
            units={"age": "years", "weight": "kg"} if units is None else units,
        )
        for name in ("reference_a", "reference_b")
    ]
    record = capture_provenance(config or Config(), datasets, frame, responses)
    return FeatureDataset(
        frame, tuple(responses), pd.DataFrame(), pd.DataFrame(), {}, root, {}, record
    )


def test_bundle_owns_complete_recipe_and_safe_public_metadata(shared_fit):
    model, bundle, _ = shared_fit
    assert Share.validate(bundle).valid
    loaded = Share.load(bundle)
    assert type(loaded) is NormativeModel and loaded.is_fitted
    assert loaded.recipe == model.recipe and loaded.units == model.units
    assert loaded._fit_provenance is None
    expected = (
        ("predict", "transfer", "extend")
        if type(model.estimator) is HBR
        else ("predict",)
    )
    assert loaded.capabilities == model.capabilities == expected
    with zipfile.ZipFile(bundle.path) as archive:
        assert {"recipe.json", "datasets.json"} <= set(archive.namelist())
        assert all(b"PRIVATE_" not in archive.read(n) for n in archive.namelist())
        assert all(
            str(model.output_dir).encode() not in archive.read(n)
            for n in archive.namelist()
        )
        public = json.loads(archive.read("datasets.json"))
        assert [d["name"] for d in public] == ["Reference A", "Reference B"]
        assert all(r["unit"] is None for r in loaded.manifest.model_dump()["responses"])
    config = loaded.config
    config.freq_bands["Alpha"] = (9, 12)
    assert loaded.config.freq_bands["Alpha"] == model.config.freq_bands["Alpha"]


def test_repeated_and_loaded_export_are_identical(shared_fit, tmp_path):
    model, bundle, _ = shared_fit
    first = Share.export(
        model,
        output_dir=tmp_path / "repeat",
        model_id="test/pipeline",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    second = Share.export(
        Share.load(bundle), output_dir=tmp_path / "loaded", metadata_reviewed=True
    )
    assert first.bundle_sha256 == second.bundle_sha256 == bundle.bundle_sha256


def test_diagnostics_use_available_posterior_without_changing_shared_state(shared_fit):
    from meganorm.sharing.pcn_adapter import fitted_state_digest
    from meganorm.src.normative_modeling import _parameter_diagnostics

    model, bundle, _ = shared_fit
    if type(model.estimator) is BLR:
        with pytest.raises(ValueError, match="HBR"):
            model.diagnostics()
        unfitted = copy.deepcopy(model)
        unfitted._fitted = False
        with pytest.raises(RuntimeError, match="Fit or load"):
            unfitted.diagnostics()
        return
    before = fitted_state_digest(model._backend)
    actual = model.diagnostics()
    assert list(actual.response) == list(model._backend.response_vars)
    for row in actual.itertuples():
        idata = model._backend[row.response].idata
        expected = _parameter_diagnostics(idata)
        assert row.chains == 2 and row.draws == 20
        np.testing.assert_allclose(
            row.r_hat_max, expected.r_hat.max(skipna=False), equal_nan=True
        )
        assert row.divergences == int(idata["sample_stats"]["diverging"].sum())
    assert fitted_state_digest(model._backend) == before
    loaded = Share.load(bundle)
    after = loaded.diagnostics()
    assert after.divergences.isna().all()
    pd.testing.assert_frame_equal(
        actual.drop(columns="divergences"), after.drop(columns="divergences")
    )


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_diagnostics_report_undefined_single_chain_rhat(shared_fit):
    model = copy.deepcopy(shared_fit[0])
    for response in model._backend.response_vars:
        model._backend[response].idata = model._backend[response].idata.isel(chain=[0])
    result = model.diagnostics()
    assert result.chains.eq(1).all() and result.r_hat_max.isna().all()


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
def test_export_checks_provenance_review_and_fitted_contract(shared_fit, tmp_path):
    model, _, _ = shared_fit
    from meganorm.sharing.errors import PrivacyError

    with pytest.raises(PrivacyError):
        Share.export(model, output_dir=tmp_path / "out")
    broken = copy.deepcopy(model)
    broken._provenance = None
    with pytest.raises(ValueError, match="provenance"):
        Share.export(broken, output_dir=tmp_path / "out", metadata_reviewed=True)
    broken = copy.deepcopy(model)
    broken.covariates = ("weight",)
    with pytest.raises(ValueError, match="changed"):
        Share.export(broken, output_dir=tmp_path / "out", metadata_reviewed=True)
    assert not (tmp_path / "out").exists()


def test_replaced_public_apis_are_removed():
    import meganorm.API as api
    import meganorm.sharing as sharing

    assert not hasattr(api, "SharedNormativeModel")
    assert not hasattr(sharing, "hbr_template")
    assert not hasattr(sharing, "export_model")


def test_units_are_optional_dataset_metadata_and_conflicts_are_fatal(tmp_path):
    f = features(tmp_path, units={})
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(f, responses=["roi"], train_fraction=None)
    assert model.units == {"age": None}
    bundle = Share.export(
        model,
        output_dir=tmp_path / "export",
        model_id="test/no-units",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    Share.load(bundle).predict(features(tmp_path / "test", units={}, seed=43))
    with pytest.raises(ValueError, match="units"):
        model.predict(features(tmp_path / "test", seed=43))
    cohorts = [
        Dataset(name=n, root=tmp_path / n, task="rest", extension=".fif", units=u)
        for n, u in [("a", {"age": "years"}), ("b", {"age": "months"})]
    ]
    record = capture_provenance(Config(), cohorts, f.data, f.feature_names)
    with pytest.raises(ValueError, match="units"):
        record.units_for(["age"])


def test_source_recipe_restores_unbound_resources_without_changing_science(tmp_path):
    atlas = tmp_path / "PRIVATE_ATLAS.annot"
    atlas.write_bytes(b"public atlas fixture")
    template = tmp_path / "PRIVATE_TEMPLATE"
    template.mkdir()
    (template / "surface").write_bytes(b"geometry")
    config = Config(
        apply_source_localization=True,
        apply_mri_template=True,
        freesurfer_template_path=str(template),
        parcellation_parc=None,
        parcellation_annot_fname=str(atlas),
    )
    f = features(tmp_path, config=config)
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(f, responses=["roi"], train_fraction=None)
    options = dict(
        model_id="test/source", version="0.1.0", metadata=PUBLIC, metadata_reviewed=True
    )
    resources = {
        k: dict(identifier="doi:10.0000/example", version="1.0")
        for k in f.recipe.to_dict()["resources"]
    }
    from meganorm.sharing.errors import SharingError

    with pytest.raises(SharingError):
        Share.export(model, output_dir=tmp_path / "missing", **options)
    bundle = Share.export(
        model, output_dir=tmp_path / "bundle", resources=resources, **options
    )
    loaded = Share.load(bundle)
    assert loaded.recipe == model.recipe
    assert loaded.config.apply_source_localization and loaded.config.apply_mri_template
    assert loaded.config.parcellation_parc is None
    assert (
        loaded.config.parcellation_annot_fname is None
        and loaded.config.freesurfer_template_path is None
    )
    with pytest.raises(ValueError):
        Config(apply_mri_template=True)
    atlas.write_bytes(b"changed")
    with pytest.raises(SharingError):
        Share.export(
            model, output_dir=tmp_path / "changed", resources=resources, **options
        )
    # Re-export of validated loaded state does not require producer resource paths.
    Share.export(loaded, output_dir=tmp_path / "recipient", metadata_reviewed=True)


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
def test_rehashed_recipe_and_dataset_payloads_are_checked_before_native_load(
    shared_fit, tmp_path, monkeypatch
):
    import hashlib
    from .test_bundle import rewrite_bundle
    from meganorm.sharing.errors import SharingError
    from pcntoolkit import NormativeModel as Native

    _, bundle, _ = shared_fit

    def no_load(*args, **kwargs):
        raise AssertionError("Invalid recipe reached the native loader")

    monkeypatch.setattr(Native, "load", no_load)
    for case in ("private_field", "schema", "feature", "datasets", "unit"):

        def mutate(contents):
            manifest = json.loads(contents["manifest.json"])
            recipe = json.loads(contents["recipe.json"])
            if case == "private_field":
                recipe["config"]["freesurfer_home"] = "/PRIVATE_INSTALL"
            elif case == "schema":
                recipe["recipe_version"] = True
            elif case == "feature":
                recipe["feature_names"] = ["other"]
            elif case == "datasets":
                contents["datasets.json"] = b'[{"participants":["PRIVATE_ID"]}]'
            else:
                manifest["responses"][0]["unit"] = "invented"
            from meganorm.sharing.recipe import canonical

            contents["recipe.json"] = canonical(recipe)
            manifest["recipe_sha256"] = hashlib.sha256(
                contents["recipe.json"]
            ).hexdigest()
            contents["manifest.json"] = canonical(manifest)

        target = tmp_path / (case + ".zip")
        rewrite_bundle(bundle.path, target, mutate)
        assert not Share.validate(target).valid
        with pytest.raises(SharingError):
            Share.load(target)


def test_legacy_model_only_manifest_is_not_a_pipeline_bundle(manifest):
    from meganorm.sharing.schema import validate_manifest

    assert validate_manifest(manifest).valid
    manifest.pop("format")
    manifest["preprocessing"] = {}
    assert not validate_manifest(manifest).valid


def test_recipe_covers_eeg_erp_and_source_settings_without_manual_units(tmp_path):
    from meganorm.sharing.recipe import restore_config, feature_unit
    from meganorm.API._provenance import capture_provenance
    from meganorm.utils.erp import ERPEventSpec

    config = Config(
        analysis_type="erp",
        which_sensor="eeg",
        erp={
            "components": {
                "P600": {
                    "conditions": ["target"],
                    "channels": ["Pz"],
                    "window": [0.5, 0.8],
                    "polarity": "pos",
                }
            }
        },
    )
    dataset = Dataset(
        name="eeg",
        root=tmp_path,
        task="erp",
        extension=".fif",
        erp_events=ERPEventSpec(
            mode="stim", stim_channel="STI101", event_id={"target": 1}
        ),
    )
    names = (
        "ERP__target__P600__peak_latency_ms__Pz",
        "ERP__target__P600__peak_amplitude_uV__Pz",
    )
    recipe = capture_provenance(
        config, [dataset], pd.DataFrame(), names
    ).recipe.to_dict()
    assert restore_config(recipe).model_dump() == config.model_dump()
    assert [feature_unit(name, recipe) for name in names] == ["ms", "uV"]
    assert feature_unit("unrecognized", recipe) is None


@pytest.mark.parametrize("shared_fit", ["hbr-multi"], indirect=True)
def test_posterior_budget_covers_all_responses_together(shared_fit):
    from meganorm.sharing import BundleLimits

    model, bundle, _ = shared_fit
    sizes = [
        model._backend[name].idata["posterior"].to_dataset().nbytes
        for name in model._backend.response_vars
    ]
    assert max(sizes) + 1 < sum(sizes)
    assert not Share.validate(
        bundle, limits=BundleLimits(max_array_bytes=max(sizes) + 1)
    ).valid
