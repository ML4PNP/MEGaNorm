"""Public local sharing workflow through real MEGaNorm fits."""

import copy
import json
import zipfile

import numpy as np
import pytest

from meganorm.API import NormativeModel
from meganorm.sharing import hbr_template, validate_bundle
from meganorm.sharing.errors import PrivacyError
from meganorm.utils.synthetic import make_cohort

CONFIG = {
    "age_range": [20.0, 70.0],
    "site_offsets": {"A": 0.0, "B": 0.7, "C": 1.4},
    "responses": {
        "feature_1": {"intercept": 1.0, "slope": 0.1, "noise_sd": 0.3},
        "feature_2": {"intercept": 4.0, "slope": 0.04, "noise_sd": 0.25},
    },
}
UNITS = {"age": "years", "feature_1": "a.u.", "feature_2": "a.u."}


def share():
    import meganorm.API as api

    assert hasattr(api, "Share"), "Public Share API is missing"
    return api.Share


@pytest.fixture(scope="module")
def fit_results(tmp_path_factory):
    model = NormativeModel(
        estimator=hbr_template(draws=20, tune=20, progressbar=False),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path_factory.mktemp("share-fit"),
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    frame = make_cohort("PRIVATE_TRAIN", ["A", "B"], 12, 2026, config=CONFIG)
    return model.fit(frame, responses=["feature_1", "feature_2"], train_fraction=None)


@pytest.fixture
def options(tmp_path):
    return dict(
        model_id="publisher/example",
        version="1.0.0",
        units=UNITS,
        preprocessing={
            "modality": "EEG",
            "paradigm": "rest",
            "space": "sensor",
            "pipeline_version": "1.0.0",
            "config": CONFIG,
            "description": "Synthetic example only.",
        },
        metadata={
            "title": "Synthetic reference",
            "description": "API demonstration.",
            "authors": ["Example Researcher"],
            "license": "CC-BY-4.0",
        },
        output_dir=tmp_path / "bundle",
        metadata_reviewed=True,
    )


def test_share_export_infers_model_contract_and_excludes_participants(
    fit_results, options
):
    api = share()
    bundle = api.export(fit_results, **options)
    assert validate_bundle(bundle.path).valid
    loaded = api.load(bundle)
    assert loaded.manifest.adapter.profile == "hbr-shashb-linear-site"
    assert [r.name for r in loaded.manifest.responses] == ["feature_1", "feature_2"]
    assert [c.label for c in loaded.manifest.batch_effects[0].categories] == ["A", "B"]
    assert (
        loaded.manifest.software.meganorm_version
        == fit_results.training_runtime.meganorm_version
    )
    with zipfile.ZipFile(bundle.path) as z:
        assert len([n for n in z.namelist() if n.endswith("/idata.nc")]) == 2
        assert b"PRIVATE_TRAIN" not in b"".join(z.read(n) for n in z.namelist())
    frame = make_cohort("test", ["A", "B"], 3, 2027, config=CONFIG)
    assert api.load(bundle.path).predict(frame, units=UNITS).z_scores.shape == (6, 2)


def test_fit_retains_training_software_versions(fit_results):
    assert hasattr(
        fit_results, "training_runtime"
    ), "Fit must capture training provenance"
    assert fit_results.training_runtime.pcntoolkit_version == "1.4.0"


@pytest.mark.parametrize("problem", ["review", "units", "provenance", "data_container"])
def test_export_rejects_missing_contract_before_writing(fit_results, options, problem):
    api = share()
    results = copy.copy(fit_results)
    if problem == "review":
        options["metadata_reviewed"] = False
    if problem == "units":
        options["units"] = {"age": "years"}
    if problem == "provenance":
        results.training_runtime = None
    if problem == "data_container":
        results = fit_results.train
    with pytest.raises((ValueError, TypeError)):
        api.export(results, **options)
    assert not options["output_dir"].exists()


def test_export_preserves_supplied_metadata_and_config(fit_results, options):
    api = share()
    before = copy.deepcopy(options)
    api.export(fit_results, **options)
    assert options == before


def test_child_export_retains_parent_and_capabilities(fit_results, options, tmp_path):
    api = share()
    original = api.load(api.export(fit_results, **options))
    child = original.calibrate(
        make_cohort("calibration", ["C"], 10, 2028, config=CONFIG),
        units=UNITS,
        output_dir=tmp_path / "child",
        model_id="publisher/child",
        version="1.0.0",
        metadata_reviewed=True,
    )
    saved = api.export(
        child, output_dir=tmp_path / "child-copy", metadata_reviewed=True
    )
    reloaded = api.load(saved)
    assert reloaded.manifest.lineage.parent.bundle_sha256 == original.bundle_sha256
    assert reloaded.capabilities == ("predict",)
    assert reloaded.manifest.lineage.operation == "calibrate"
    assert saved.bundle_sha256 == child.bundle_sha256


def test_export_rejects_unsupported_hbr_profile(fit_results, options):
    from pcntoolkit import HBR
    from meganorm.sharing.errors import CompatibilityError

    results = copy.copy(fit_results)
    results.model = copy.copy(fit_results.model)
    results.model.template_regression_model = HBR()
    with pytest.raises(CompatibilityError):
        share().export(results, **options)
    assert not options["output_dir"].exists()


def _small_fit(tmp_path, *, labels=None, participant_site=False):
    from pcntoolkit import BLR

    frame = make_cohort("known_subject", ["A", "B"], 8, 81, config=CONFIG)
    if participant_site:
        frame.loc[frame.site == "A", "site"] = frame.loc[0, "participant_id"]
    names = labels or list(CONFIG["responses"])
    frame = frame.rename(columns=dict(zip(CONFIG["responses"], names)))
    return NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    ).fit(frame, responses=names, train_fraction=None)


def test_export_rejects_known_participant_site_label_before_writing(options, tmp_path):
    results = _small_fit(tmp_path, participant_site=True)
    with pytest.raises(PrivacyError) as caught:
        share().export(results, **options)
    assert "known_subject" not in str(caught.value)
    assert not options["output_dir"].exists()


def test_export_preserves_scientific_names_with_distinct_portable_keys(
    options, tmp_path
):
    labels = ["ERP [P300]", "ERP (P300)"]
    results = _small_fit(tmp_path, labels=labels)
    options["units"] = {"age": "years", **dict.fromkeys(labels, "a.u.")}
    model = share().load(share().export(results, **options))
    assert [r.name for r in model.manifest.responses] == labels
    assert len({r.storage_key for r in model.manifest.responses}) == 2
    frame = make_cohort("eval", ["A", "B"], 3, 82, config=CONFIG).rename(
        columns=dict(zip(CONFIG["responses"], labels))
    )
    assert list(model.predict(frame, units=options["units"]).z_scores.columns) == labels


def test_reexport_honors_explicit_and_retained_resource_limits(options, tmp_path):
    from meganorm.sharing import BundleLimits
    from meganorm.sharing.errors import IntegrityError

    original = share().export(_small_fit(tmp_path), **options)
    model = share().load(original)
    with pytest.raises(IntegrityError):
        share().export(
            model,
            output_dir=tmp_path / "too-small",
            metadata_reviewed=True,
            limits=BundleLimits(max_archive_bytes=1),
        )
    assert not (tmp_path / "too-small").exists()
    retained = BundleLimits(max_archive_bytes=original.path.stat().st_size + 1)
    model = share().load(original, limits=retained)
    copy_bundle = share().export(
        model, output_dir=tmp_path / "copy", metadata_reviewed=True
    )
    assert copy_bundle.bundle_sha256 == original.bundle_sha256
    assert model._limits == retained
