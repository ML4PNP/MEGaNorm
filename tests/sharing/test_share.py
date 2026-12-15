"""Complete MEGaNorm models: Dataset metadata, portable recipes and same-type load."""

import copy
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from pcntoolkit import BLR, HBR
from meganorm.API import Config, Dataset, NormativeModel, Share
from meganorm.API._provenance import capture_provenance

from support.features import PUBLIC, features


def test_bundle_owns_complete_recipe_and_safe_public_metadata(shared_fit):
    model, bundle, _ = shared_fit
    assert Share.validate(bundle).valid
    loaded = Share.load(bundle)
    assert type(loaded) is NormativeModel and loaded.is_fitted
    assert loaded.recipe == model.recipe and loaded.units == model.units
    assert loaded._fit_provenance is None
    expected = (
        ("predict", "transfer", "extend", "simulate")
        if type(model.estimator) is HBR
        else ("predict", "simulate")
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
    assert (
        first.path.read_bytes() == second.path.read_bytes() == bundle.path.read_bytes()
    )
    assert first.bundle_sha256 == second.bundle_sha256 == bundle.bundle_sha256
    assert first.bundle_sha256 == hashlib.sha256(first.path.read_bytes()).hexdigest()
    assert Share.validate(first).valid
    with zipfile.ZipFile(first.path) as archive:
        assert set(archive.namelist()) == {
            "manifest.json",
            *[
                entry["path"]
                for entry in json.loads(archive.read("manifest.json"))["files"]
            ],
        }
        assert all(b"PRIVATE_" not in archive.read(name) for name in archive.namelist())


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_local_export_reuses_parent_and_replaces_only_requested_archive(
    shared_fit, tmp_path
):
    from meganorm.sharing.errors import VersionConflictError

    model = Share.load(shared_fit[1])
    parent = tmp_path / "bundles"
    parent.mkdir()
    sentinel = parent / "keep.txt"
    sentinel.write_bytes(b"Unrelated project file")
    parent_inode = parent.stat().st_ino
    metadata = copy.deepcopy(PUBLIC)
    options = dict(
        output_dir=parent,
        model_id="mkia83/test",
        version="0.1.0",
        metadata=metadata,
        metadata_reviewed=True,
    )
    first = Share.export(model, overwrite=False, **options)
    expected = parent / "mkia83" / "test" / "test-0.1.0.zip"
    assert first.path == expected
    repeated = Share.export(model, **options)
    assert repeated == first

    metadata["description"] = "Updated public description."
    previous = expected.read_bytes()
    release = model._release_json
    with pytest.raises(VersionConflictError) as error:
        Share.export(model, overwrite=False, **options)
    assert str(expected) in str(error.value)
    assert expected.read_bytes() == previous
    assert model._release_json == release

    replaced = Share.export(model, **options)
    assert replaced.path == first.path
    assert replaced.bundle_sha256 != first.bundle_sha256
    assert Share.load(replaced).manifest.metadata.description == metadata["description"]
    assert json.loads(model._release_json)["bundle_sha256"] == replaced.bundle_sha256
    assert parent.stat().st_ino == parent_inode
    assert sentinel.read_bytes() == b"Unrelated project file"
    assert set(parent.rglob("*.zip")) == {expected}
    assert list(expected.parent.iterdir()) == [expected]


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_local_model_ids_and_versions_coexist_with_legacy_bundle(shared_fit, tmp_path):
    import shutil

    model = Share.load(shared_fit[1])
    parent = tmp_path / "bundles"
    parent.mkdir()
    legacy = parent / "model.zip"
    shutil.copyfile(shared_fit[1].path, legacy)
    originals = {legacy: legacy.read_bytes()}
    for model_id, version in (
        ("mkia83/test", "0.1.0"),
        ("mkia83/test", "0.2.0"),
        ("mkia83/other", "0.1.0"),
        ("another/test", "0.1.0"),
    ):
        bundle = Share.export(
            model,
            output_dir=parent,
            model_id=model_id,
            version=version,
            metadata=PUBLIC,
            metadata_reviewed=True,
            overwrite=False,
        )
        name = model_id.split("/")[1]
        assert bundle.path == parent / model_id / f"{name}-{version}.zip"
        restored = Share.load(bundle)
        assert (restored.manifest.model_id, restored.manifest.version) == (
            model_id,
            version,
        )
        originals[bundle.path] = bundle.path.read_bytes()
        assert all(path.read_bytes() == content for path, content in originals.items())
    assert set(parent.rglob("*.zip")) == set(originals)
    assert Share.load(legacy).bundle_sha256 == shared_fit[1].bundle_sha256


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
@pytest.mark.parametrize("failure", ["state", "payload", "validation", "install"])
def test_failed_local_replacement_preserves_archive_and_release(
    shared_fit, tmp_path, monkeypatch, failure
):
    import tempfile
    from meganorm.API import sharing
    from meganorm.sharing import bundle as bundles, pcn_adapter
    from meganorm.sharing.errors import IntegrityError, PrivacyError

    model = Share.load(shared_fit[1])
    options = dict(
        output_dir=tmp_path / "bundles",
        model_id="mkia83/test",
        version="0.1.0",
        metadata=copy.deepcopy(PUBLIC),
        metadata_reviewed=True,
    )
    first = Share.export(model, **options)
    previous = first.path.read_bytes()
    state = {
        key: copy.deepcopy(getattr(model, key))
        for key in (
            "_release_json",
            "_bundle_sha256",
            "_release_state_digest",
            "_resource_descriptions",
        )
    }
    options["metadata"]["description"] = "Replacement that must not be installed."
    scratch = tmp_path / "temporary"
    scratch.mkdir()

    def fail(*args, **kwargs):
        if failure == "validation":
            archive = args[0]
            assert archive.parent.parent == first.path.parent
            assert zipfile.is_zipfile(archive)
        raise (
            PrivacyError("Invalid fitted state.")
            if failure == "state"
            else IntegrityError("Injected export failure.")
        )

    target, name = {
        "state": (sharing, "fitted_state_digest"),
        "payload": (pcn_adapter, "export_state"),
        "validation": (bundles, "staged"),
        "install": (bundles.os, "replace"),
    }[failure]
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(scratch))
        patch.setattr(target, name, fail)
        with pytest.raises(PrivacyError if failure == "state" else IntegrityError):
            Share.export(model, **options)
    assert first.path.read_bytes() == previous
    assert Share.load(first).bundle_sha256 == first.bundle_sha256
    assert all(getattr(model, key) == value for key, value in state.items())
    assert list(first.path.parent.iterdir()) == [first.path]
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
def test_concurrent_exclusive_exports_install_exactly_one_bundle(
    shared_fit, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Barrier
    from meganorm.sharing import bundle as bundles
    from meganorm.sharing.errors import VersionConflictError

    models = [Share.load(shared_fit[1]), Share.load(shared_fit[1])]
    old_releases = [model._release_json for model in models]
    ready = Barrier(2)
    validate = bundles.staged

    @contextmanager
    def rendezvous(*args, **kwargs):
        with validate(*args, **kwargs) as result:
            ready.wait(timeout=30)
            yield result

    def export(index):
        metadata = copy.deepcopy(PUBLIC)
        metadata["description"] = f"Concurrent candidate {index}."
        return Share.export(
            models[index],
            output_dir=tmp_path,
            model_id="mkia83/race",
            version="0.1.0",
            metadata=metadata,
            metadata_reviewed=True,
            overwrite=False,
        )

    winners, conflicts = [], []
    with monkeypatch.context() as patch:
        patch.setattr(bundles, "staged", rendezvous)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(export, index) for index in range(2)]
            for index, future in enumerate(futures):
                try:
                    winners.append((index, future.result(timeout=60)))
                except VersionConflictError as exc:
                    conflicts.append((index, str(exc)))
    assert len(winners) == len(conflicts) == 1
    index, winner = winners[0]
    loser, message = conflicts[0]
    expected = tmp_path / "mkia83" / "race" / "race-0.1.0.zip"
    assert winner.path == expected and str(expected) in message
    assert (
        Share.load(winner).manifest.metadata.description
        == f"Concurrent candidate {index}."
    )
    assert models[loser]._release_json == old_releases[loser]
    assert list(expected.parent.iterdir()) == [expected]


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
@pytest.mark.parametrize(
    "model_id, version", [("mkia83/../escape", "0.1.0"), ("mkia83/test", "../0.1.0")]
)
def test_export_validates_identity_before_deriving_destination(
    shared_fit, tmp_path, model_id, version
):
    from meganorm.sharing.errors import ManifestValidationError

    with pytest.raises(ManifestValidationError):
        Share.export(
            shared_fit[0],
            output_dir=tmp_path / "bundles",
            model_id=model_id,
            version=version,
            metadata=PUBLIC,
            metadata_reviewed=True,
        )
    assert not list(tmp_path.iterdir())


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
    from support.bundles import rewrite_bundle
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
