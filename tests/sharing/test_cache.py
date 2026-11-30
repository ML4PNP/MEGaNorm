"""Exact-version cache, offline reuse and constrained archival fallback."""

import json
from pathlib import Path

import pytest

from meganorm.API import Share
from meganorm.sharing.errors import AuthorizationError, IntegrityError, TransportError
from .test_publication import providers, push, native, bundles


def fetch(reference, tmp_path, **kwargs):
    assert hasattr(Share, "fetch"), "Verified public fetch is missing"
    return Share.fetch(reference, cache_dir=tmp_path / "cache", **kwargs)


def test_fetch_pins_version_and_offline_reuse_calls_neither_provider(
    providers, bundles, tmp_path
):
    hub, archive = providers
    bundle = bundles()
    release = push(bundle, tmp_path)
    result = fetch(release.model_id, tmp_path, version=release.version)
    assert result.path.read_bytes() == bundle.path.read_bytes()
    assert result.source.commit == release.huggingface.commit
    assert Share.load(result).manifest.model_id == release.model_id
    calls = (len(hub.calls), len(archive.calls))
    assert (
        fetch(release.model_id, tmp_path, version=release.version, offline=True)
        == result
    )
    assert (len(hub.calls), len(archive.calls)) == calls


def test_exact_receipt_can_fall_back_to_its_verified_archive(
    providers, bundles, tmp_path, monkeypatch
):
    from meganorm.sharing.huggingface import HuggingFaceTransport

    _, archive = providers
    bundle = bundles()
    release = push(bundle, tmp_path)

    def unavailable(*a, **k):
        raise TransportError("Provider unavailable")

    monkeypatch.setattr(HuggingFaceTransport, "read_descriptor", unavailable)
    result = fetch(release, tmp_path)
    assert result.path.read_bytes() == bundle.path.read_bytes()
    assert result.source == release.zenodo


@pytest.mark.parametrize("error", [AuthorizationError, IntegrityError])
def test_fallback_never_bypasses_access_or_integrity_failure(
    providers, bundles, tmp_path, monkeypatch, error
):
    from meganorm.sharing.huggingface import HuggingFaceTransport

    _, archive = providers
    release = push(bundles(), tmp_path)
    calls = len(archive.calls)

    def reject(*a, **k):
        raise error("Rejected")

    monkeypatch.setattr(HuggingFaceTransport, "read_descriptor", reject)
    with pytest.raises(error):
        fetch(release, tmp_path)
    assert len(archive.calls) == calls


def test_corrupt_cached_archive_is_rejected_offline(providers, bundles, tmp_path):
    result = fetch(push(bundles(), tmp_path), tmp_path)
    result.path.write_bytes(b"corrupt")
    with pytest.raises(IntegrityError):
        fetch("publisher/example", tmp_path, version="1.0.0", offline=True)
    with pytest.raises(IntegrityError):
        Share.load(result)


def test_missing_version_and_offline_miss_do_not_contact_providers(providers, tmp_path):
    hub, archive = providers
    with pytest.raises(ValueError):
        fetch("publisher/example", tmp_path)
    with pytest.raises(TransportError):
        fetch("publisher/example", tmp_path, version="1.0.0", offline=True)
    assert not hub.calls and not archive.calls


def test_exact_zenodo_doi_resolves_to_same_model_bytes(providers, bundles, tmp_path):
    bundle = bundles()
    release = push(bundle, tmp_path)
    result = fetch(release.zenodo.version_doi, tmp_path)
    assert result.source == release.zenodo
    assert result.path.read_bytes() == bundle.path.read_bytes()


def test_cache_symlink_never_redirects_writes(providers, bundles, tmp_path):
    release = push(bundles(), tmp_path)
    victim = tmp_path / "victim"
    victim.mkdir()
    (tmp_path / "cache").symlink_to(victim, target_is_directory=True)
    with pytest.raises(IntegrityError):
        fetch(release, tmp_path)
    assert list(victim.iterdir()) == []


def test_receipt_fallback_rejects_other_version(
    providers, bundles, tmp_path, monkeypatch
):
    from meganorm.sharing.huggingface import HuggingFaceTransport

    first = push(bundles(), tmp_path)
    second = push(bundles(version="2.0.0"), tmp_path, previous=first.zenodo)
    forged = first.model_copy(update={"zenodo": second.zenodo})

    def unavailable(*a, **k):
        raise TransportError("Provider unavailable")

    monkeypatch.setattr(HuggingFaceTransport, "read_descriptor", unavailable)
    with pytest.raises(IntegrityError):
        fetch(forged, tmp_path)
    assert not list((tmp_path / "cache").rglob("model.zip"))


def test_cache_receipt_cannot_relabel_a_different_repository(
    providers, bundles, tmp_path
):
    from meganorm.sharing._storage import key

    result = fetch(push(bundles(), tmp_path), tmp_path)
    document = json.loads(result.lock_receipt.read_text())
    document["request"] = ["huggingface", "other/model", "1.0.0"]
    forged = result.lock_receipt.parent / (key(*document["request"]) + ".json")
    forged.write_text(json.dumps(document))
    with pytest.raises(IntegrityError):
        fetch("other/model", tmp_path, version="1.0.0", offline=True)


def test_loading_fetch_result_checks_the_stored_source_receipt(
    providers, bundles, tmp_path
):
    from meganorm.sharing.schema import HuggingFaceReference

    result = fetch(push(bundles(), tmp_path), tmp_path)
    forged = result.model_copy(
        update={"source": HuggingFaceReference(repo_id="other/model", commit="a" * 40)}
    )
    with pytest.raises(IntegrityError):
        Share.load(forged)


def test_adaptation_retains_fetched_source_and_leaves_cache_unchanged(
    providers, bundles, tmp_path
):
    import pandas as pd

    result = fetch(push(bundles(), tmp_path), tmp_path)
    original_bytes = result.path.read_bytes()
    loaded = Share.load(result)
    frame = pd.DataFrame(
        {
            "participant_id": [f"cal_{i}" for i in range(12)],
            "age": list(range(25, 37)),
            "site": ["C"] * 12,
            "roi": [4 + i * 0.15 for i in range(12)],
        }
    )
    child = loaded.calibrate(
        frame,
        units={"age": "years", "roi": "V"},
        output_dir=tmp_path / "child",
        model_id="publisher/child",
        version="1.0.0",
        metadata_reviewed=True,
    )
    assert child.manifest.lineage.parent.source == result.source
    assert result.path.read_bytes() == original_bytes
    assert (
        Share.load(
            Share.export(
                child, output_dir=tmp_path / "child-copy", metadata_reviewed=True
            )
        ).manifest.lineage.parent.source
        == result.source
    )


def test_offline_fetch_does_not_construct_provider_clients(
    providers, bundles, tmp_path, monkeypatch
):
    from meganorm.sharing.huggingface import HuggingFaceTransport
    from meganorm.sharing.zenodo import ZenodoTransport

    release = push(bundles(), tmp_path)
    expected = fetch(release, tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline operation constructed a network client")

    monkeypatch.setattr(HuggingFaceTransport, "__init__", forbidden)
    monkeypatch.setattr(ZenodoTransport, "__init__", forbidden)
    assert fetch(release, tmp_path, offline=True) == expected
    assert Share.load(expected).manifest.version == release.version


def test_interrupted_cache_promotion_exposes_no_partial_entry(
    providers, bundles, tmp_path, monkeypatch
):
    import meganorm.sharing.cache as cache

    release = push(bundles(), tmp_path)

    def fail(*args, **kwargs):
        raise OSError("PRIVATE_STORAGE_PATH")

    monkeypatch.setattr(cache.os, "rename", fail)
    with pytest.raises(IntegrityError) as caught:
        fetch(release, tmp_path)
    assert "PRIVATE_STORAGE_PATH" not in str(caught.value)
    assert caught.value.__context__ is None
    assert not list((tmp_path / "cache").rglob("model.zip"))
    assert not list((tmp_path / "cache" / "refs").glob("*.json"))


def test_warm_blob_does_not_attest_to_an_unverified_new_archive_source(
    providers, bundles, tmp_path
):
    _, archive = providers
    bundle = bundles()
    release = push(bundle, tmp_path)
    existing = fetch(release, tmp_path)
    before = existing.path.read_bytes()
    payload = bytearray(archive.bytes[release.zenodo.record_id])
    payload[-1] ^= 1
    archive.bytes[release.zenodo.record_id] = bytes(payload)
    with pytest.raises(IntegrityError):
        fetch(release.zenodo.version_doi, tmp_path)
    assert existing.path.read_bytes() == before
    assert len(list((tmp_path / "cache" / "refs").glob("*.json"))) == 1


def test_offline_receipt_requires_its_exact_descriptor_commit(
    providers, bundles, tmp_path
):
    release = push(bundles(), tmp_path)
    fetch(release, tmp_path)
    wrong = release.model_copy(update={"descriptor_commit": "f" * 40})
    with pytest.raises(IntegrityError):
        fetch(wrong, tmp_path, offline=True)


def test_resolved_descriptor_allows_archive_fallback_without_caller_receipt(
    providers, bundles, tmp_path, monkeypatch
):
    from meganorm.sharing.huggingface import HuggingFaceTransport

    release = push(bundles(), tmp_path)

    def unavailable(*args, **kwargs):
        raise TransportError("Unavailable after descriptor resolution")

    monkeypatch.setattr(HuggingFaceTransport, "_payload_receipt", unavailable)
    result = fetch(release.model_id, tmp_path, version=release.version)
    assert result.source == release.zenodo
    assert result.bundle_sha256 == release.bundle_sha256
