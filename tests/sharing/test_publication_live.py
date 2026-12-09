"""Opt-in public API acceptance with synthetic features and real provider clients.

Keep MEGANORM_SHARING_TEST_OUTPUT across retries. The same saved bundles and
publication journals are reconciled; published records are never deleted here.
See docs/source/sharing_acceptance.rst for destinations and publication counts.
"""

import json
import os
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from pcntoolkit import HBR

from support.pipeline import dataset, FEATURE
from meganorm.API import Config, NormativeModel, Pipeline, Share
from meganorm.sharing.schema import ModelBundle
from support.features import PUBLIC


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def retained_bundle(output, name, create):
    """Never regenerate fitted bytes under a previously attempted version."""
    folder = output / name
    receipt = output / f"{name}.json"
    if receipt.exists():
        bundle = ModelBundle.model_validate_json(receipt.read_text())
        assert Share.validate(bundle).valid
        return bundle
    archives = sorted(folder.glob("*/*/*.zip"))
    if (folder / "model.zip").exists():
        archives.append(folder / "model.zip")
    if archives:
        # Export succeeded but the local receipt was interrupted: verify those bytes.
        assert (
            len(archives) == 1
        ), "Ambiguous retained export; inspect the saved bundles."
        path = archives[0]
        model = Share.load(path)
        bundle = ModelBundle(
            path=path,
            model_id=model.manifest.model_id,
            version=model.manifest.version,
            schema_version=model.manifest.schema_version,
            bundle_sha256=model.bundle_sha256,
        )
    else:
        bundle = create(folder)
    save_json(receipt, bundle.model_dump(mode="json"))
    return bundle


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
@pytest.mark.parametrize("legacy_path", [False, True])
def test_retained_export_recovers_without_refitting(shared_fit, tmp_path, legacy_path):
    import shutil

    original = shared_fit[1]
    folder = tmp_path / "reference"
    path = (
        folder / "model.zip"
        if legacy_path
        else folder / "test" / "pipeline" / "pipeline-0.1.0.zip"
    )
    path.parent.mkdir(parents=True)
    shutil.copyfile(original.path, path)

    def forbid_refit(folder):
        pytest.fail("A retained archive must not be fitted or exported again.")

    restored = retained_bundle(tmp_path, "reference", forbid_refit)
    assert restored.path == path
    assert restored.bundle_sha256 == original.bundle_sha256
    assert retained_bundle(tmp_path, "reference", forbid_refit) == restored


@pytest.mark.hf_live
@pytest.mark.parametrize(
    "destination", [None, pytest.param("sandbox", marks=pytest.mark.zenodo_live)]
)
def test_live_public_hbr_reference_and_child(
    tmp_path, cohorts, monkeypatch, destination
):
    if os.environ.get("MEGANORM_HF_LIVE") != "1":
        pytest.skip("Set MEGANORM_HF_LIVE=1 for designated synthetic repositories.")
    if destination and os.environ.get("MEGANORM_ZENODO_LIVE") != "1":
        pytest.skip("Set MEGANORM_ZENODO_LIVE=1 to publish sandbox records too.")
    keys = (
        "MEGANORM_HF_TEST_REPO",
        "MEGANORM_HF_TEST_CHILD_REPO",
        "MEGANORM_SHARING_TEST_OUTPUT",
    )
    if not all(os.environ.get(key) for key in keys):
        pytest.fail("Live acceptance requires " + ", ".join(keys))
    reference_id, child_id, directory = (os.environ[key] for key in keys)
    if reference_id == child_id:
        pytest.fail("Reference and child require distinct designated repositories.")
    if destination and not os.environ.get("ZENODO_SANDBOX_TOKEN"):
        pytest.fail("Sandbox acceptance requires ZENODO_SANDBOX_TOKEN.")
    output = Path(directory).expanduser().resolve() / (destination or "hub")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    settings_file = output / "run.json"
    identity = dict(reference=reference_id, child=child_id, destination=destination)
    if settings_file.exists():
        settings = json.loads(settings_file.read_text())
        assert all(settings[key] == value for key, value in identity.items())
    else:
        settings = dict(identity, version=f"0.0.{time.time_ns()}")
        save_json(settings_file, settings)
    version = settings["version"]

    def export(model, folder, model_id, release_version=version):
        return Share.export(
            model,
            output_dir=folder,
            model_id=model_id,
            version=release_version,
            metadata=PUBLIC,
            metadata_reviewed=True,
            overwrite=False,
        )

    def fit_reference(folder):
        with TemporaryDirectory(dir=output) as temporary:
            work = Path(temporary)
            features = Pipeline(
                config=Config(), output_dir=work / "features", progress=False
            ).run(cohorts)
            model = NormativeModel(
                estimator=HBR(cores=1, chains=2, draws=20, tune=20, progressbar=False),
                covariates=["age"],
                batch_effects=["sex", "site"],
                output_dir=work / "model",
                save_models=False,
                save_plots=False,
                evaluate=False,
            )
            model.fit(features, responses=[FEATURE], train_fraction=None)
            model.diagnostics().to_csv(
                output / "reference-diagnostics.csv", index=False
            )
            return export(model, folder, reference_id)

    def publish(bundle, name, previous=None):
        release = Share.push(
            bundle,
            zenodo=destination,
            previous=previous,
            metadata_reviewed=True,
            state_dir=output / "publication",
        )
        save_json(output / f"{name}-release.json", release.model_dump(mode="json"))
        assert release.bundle_sha256 == bundle.bundle_sha256
        return release

    bundle = retained_bundle(output, "reference", fit_reference)
    release = publish(bundle, "reference")
    # Fresh cache per test invocation, including a retry of the same publication.
    cache = tmp_path / "downloaded_models"
    loaded = Share.fetch(reference_id, version=version, cache_dir=cache)
    assert type(loaded) is NormativeModel
    assert loaded.bundle_sha256 == bundle.bundle_sha256
    assert loaded.recipe == Share.load(bundle).recipe
    local = Pipeline(
        config=loaded.config, output_dir=tmp_path / "features", progress=False
    ).run(dataset(tmp_path, "local", site="site_c", offset=100))
    train, test = local.train_test_split(
        train_fraction=0.75, stratify=loaded.batch_effects
    )
    assert not train._provenance.overlaps(test._provenance)

    def fit_child(folder):
        with TemporaryDirectory(dir=output) as temporary:
            child = loaded.transfer(train, output_dir=Path(temporary) / "model")
            child.diagnostics().to_csv(output / "child-diagnostics.csv", index=False)
            return export(child, folder, child_id)

    child_bundle = retained_bundle(output, "child", fit_child)
    expected = Share.load(child_bundle).predict(test)
    child_release = publish(child_bundle, "child")
    restored = Share.fetch(child_release, cache_dir=cache)
    assert restored.recipe == loaded.recipe
    parent = restored.manifest.lineage.parent
    assert restored.manifest.lineage.operation == "transfer"
    assert (parent.model_id, parent.version, parent.bundle_sha256, parent.source) == (
        reference_id,
        version,
        bundle.bundle_sha256,
        release.huggingface,
    )
    actual = restored.predict(test)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            getattr(actual, field), getattr(expected, field), rtol=1e-6, atol=1e-8
        )
    if destination:
        from_doi = Share.fetch(release.zenodo.version_doi, cache_dir=cache)
        assert from_doi.bundle_sha256 == bundle.bundle_sha256
        next_bundle = retained_bundle(
            output,
            "next-reference",
            lambda folder: export(
                loaded,
                folder,
                reference_id,
                f"0.0.{int(version.rsplit('.', 1)[1]) + 1}",
            ),
        )
        next_release = publish(next_bundle, "next-reference", previous=release)
        assert next_release.zenodo.record_id != release.zenodo.record_id
    assert publish(bundle, "reference") == release
    assert publish(child_bundle, "child") == child_release

    # Forbid every socket connection during offline reuse, including SDK side effects.
    import socket

    def forbidden(*args, **kwargs):
        pytest.fail("Offline model reuse attempted network access.")

    with monkeypatch.context() as offline:
        offline.setattr(socket.socket, "connect", forbidden)
        offline.setattr(socket.socket, "connect_ex", forbidden)
        for receipt in (release, child_release):
            cached = Share.fetch(receipt, cache_dir=cache, offline=True)
            assert cached.bundle_sha256 == receipt.bundle_sha256
