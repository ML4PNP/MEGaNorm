"""Coordinator contracts at the existing SDK and HTTP transport boundaries."""

import copy
import importlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from meganorm.API import Share
from meganorm.sharing.errors import (
    AuthorizationError,
    IncompletePublicationError,
    IntegrityError,
    PrivacyError,
    VersionConflictError,
)
from .test_zenodo import native, bundles, ZenodoService, Response, TOKEN as ZTOKEN
from .test_huggingface import HubService


class ArchiveService(ZenodoService):
    def open(self, request, timeout):
        parsed = urlsplit(request.full_url)
        if request.get_method() == "GET" and parsed.path == "/api/deposit/depositions":
            assert request.get_header("Authorization") == "Bearer " + ZTOKEN
            self.calls.append(("GET", parsed.path))
            args = parse_qs(parsed.query)
            assert args["all_versions"] == ["true"]
            page, size = int(args["page"][0]), int(args["size"][0])
            values = list(self.deposits.values())
            return Response(values[(page - 1) * size : page * size])
        return super().open(request, timeout=timeout)


@pytest.fixture
def providers(monkeypatch, tmp_path):
    import huggingface_hub
    from meganorm.sharing import huggingface, zenodo

    hub = HubService(tmp_path)
    archive = ArchiveService()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: hub)
    monkeypatch.setattr(huggingface, "_open_public", hub.download)
    monkeypatch.setattr(
        huggingface.HuggingFaceTransport,
        "_create_commit",
        lambda self, *a, **kw: self._call(hub.create_commit, *a, **kw),
    )
    monkeypatch.setattr(zenodo, "build_opener", lambda *args: archive)
    monkeypatch.setenv("ZENODO_SANDBOX_TOKEN", ZTOKEN)
    return hub, archive


def push(bundle, tmp_path, **kwargs):
    assert hasattr(Share, "push"), "Coordinated public push is missing"
    return Share.push(
        bundle, state_dir=tmp_path / "state", metadata_reviewed=True, **kwargs
    )


def mutations(archive):
    return [c for c in archive.calls if c[0] != "GET"]


def test_publication_returns_matching_exact_provider_receipts(
    providers, bundles, tmp_path
):
    hub, archive = providers
    bundle = bundles()
    release = push(bundle, tmp_path)
    assert release.status == "complete"
    assert release.bundle_sha256 == bundle.bundle_sha256
    assert archive.bytes[release.zenodo.record_id] == bundle.path.read_bytes()
    assert (
        hub.snapshots[release.huggingface.commit]["releases/1.0.0/model.zip"]
        == bundle.path.read_bytes()
    )
    record = archive.deposits[release.zenodo.record_id]
    assert (
        release.huggingface.commit
        in record["metadata"]["related_identifiers"][0]["identifier"]
    )
    writes = len(mutations(archive))
    assert push(bundle, tmp_path) == release
    assert len(mutations(archive)) == writes
    journal = b"".join(p.read_bytes() for p in (tmp_path / "state").rglob("*.json"))
    assert ZTOKEN.encode() not in journal
    assert b"PRIVATE_" not in journal


def test_dry_run_and_unreviewed_metadata_never_mutate(providers, bundles, tmp_path):
    hub, archive = providers
    assert hasattr(Share, "push"), "Coordinated public push is missing"
    bundle = bundles()
    preview = Share.push(bundle, dry_run=True)
    assert preview.bundle_sha256 == bundle.bundle_sha256
    assert not preview.metadata_ready
    with pytest.raises(PrivacyError):
        Share.push(bundle, state_dir=tmp_path / "state")
    assert hub.attempts == 0 and mutations(archive) == []


@pytest.mark.parametrize(
    "point", ["create", "payload", "upload", "publish", "descriptor", "receipt"]
)
def test_interrupted_mutations_resume_without_duplicate_archive(
    providers, bundles, tmp_path, point
):
    hub, archive = providers
    bundle = bundles()
    fired = []

    def stop(method, path):
        match = (
            (
                point == "create"
                and method == "POST"
                and path == "/api/deposit/depositions"
            )
            or (point == "upload" and method == "PUT" and "/api/files/" in path)
            or (point == "publish" and method == "POST" and path.endswith("/publish"))
        )
        if match and not fired:
            fired.append(True)
            raise KeyboardInterrupt("simulated process interruption")

    archive.after = stop
    original = hub.create_commit

    def commit(*args, **kwargs):
        operations = args[1]
        result = original(*args, **kwargs)
        suffix = {"payload": "/model.zip", "receipt": "/receipt.json"}.get(
            point, "/release.json"
        )
        if (
            point in ("payload", "descriptor", "receipt")
            and any(op.path_in_repo.endswith(suffix) for op in operations)
            and not fired
        ):
            fired.append(True)
            raise KeyboardInterrupt("simulated process interruption")
        return result

    hub.create_commit = commit
    with pytest.raises(KeyboardInterrupt):
        push(bundle, tmp_path)
    archive.after = None
    release = push(bundle, tmp_path)
    assert release.status == "complete"
    assert len(archive.deposits) == 1
    assert (
        sum(
            method == "POST" and path.endswith("/publish")
            for method, path in archive.calls
        )
        == 1
    )


def test_changed_bundle_version_conflicts_before_new_archive(
    providers, bundles, tmp_path
):
    _, archive = providers
    push(bundles(), tmp_path)
    count = len(mutations(archive))
    with pytest.raises(VersionConflictError):
        push(bundles(description="Changed"), tmp_path)
    assert len(mutations(archive)) == count


def test_permission_denial_precedes_archival_mutation(providers, bundles, tmp_path):
    hub, archive = providers
    hub.allow_write = False
    with pytest.raises(AuthorizationError):
        push(bundles(), tmp_path)
    assert not mutations(archive)


def test_lost_journal_does_not_start_another_active_publication(
    providers, bundles, tmp_path
):
    hub, archive = providers
    bundle = bundles()

    def stop(method, path):
        if method == "POST" and path == "/api/deposit/depositions":
            raise KeyboardInterrupt()

    archive.after = stop
    with pytest.raises(KeyboardInterrupt):
        push(bundle, tmp_path)
    archive.after = None
    with pytest.raises(IncompletePublicationError):
        push(bundle, tmp_path / "other-machine")
    assert len(archive.deposits) == 1
    release = push(bundle, tmp_path / "other-machine", draft_id="101")
    assert release.status == "complete" and len(archive.deposits) == 1


def test_second_version_uses_existing_archive_and_rejects_older_version_conflict(
    providers, bundles, tmp_path
):
    _, archive = providers
    first = push(bundles(), tmp_path)
    second = push(bundles(version="2.0.0"), tmp_path, previous=first.zenodo)
    assert second.zenodo.record_id != first.zenodo.record_id
    assert len(archive.deposits) == 2
    with pytest.raises(VersionConflictError):
        push(
            bundles(description="Conflicting historical version"),
            tmp_path,
            previous=second.zenodo,
        )
    assert len(archive.deposits) == 2


@pytest.mark.parametrize("point", ["create", "publish"])
def test_definite_mutation_denial_can_be_retried_after_permission_fix(
    providers, bundles, tmp_path, point
):
    _, archive = providers
    bundle = bundles()

    def deny(request):
        path = urlsplit(request.full_url).path
        if request.method == "POST" and (
            (point == "create" and path == "/api/deposit/depositions")
            or (point == "publish" and path.endswith("/publish"))
        ):
            archive.error(403)
        archive.mutate = deny

    archive.mutate = deny
    with pytest.raises(AuthorizationError):
        push(bundle, tmp_path)
    archive.mutate = None
    assert push(bundle, tmp_path).status == "complete"
    assert len(archive.deposits) == 1


def test_unconfirmed_publish_is_read_only_until_provider_confirms(
    providers, bundles, tmp_path
):
    _, archive = providers
    bundle = bundles()
    archive.pending = True
    with pytest.raises(IncompletePublicationError):
        push(bundle, tmp_path)
    with pytest.raises(IncompletePublicationError):
        push(bundle, tmp_path)
    assert (
        sum(
            method == "POST" and path.endswith("/publish")
            for method, path in archive.calls
        )
        == 1
    )
    doc = archive.deposits["101"]
    doc.update(
        submitted=True, state="done", doi=doc["metadata"]["prereserve_doi"]["doi"]
    )
    assert push(bundle, tmp_path).status == "complete"


def test_local_process_lock_prevents_second_writer(providers, bundles, tmp_path):
    from filelock import FileLock
    from meganorm.sharing._storage import key

    _, archive = providers
    bundle = bundles()
    state = tmp_path / "state"
    state.mkdir()
    with FileLock(state / (key(bundle.model_id) + ".lock")):
        with pytest.raises(IncompletePublicationError):
            push(bundle, tmp_path)
    assert not mutations(archive)


def test_remote_owner_blocks_writer_with_different_state_directory(
    providers, bundles, tmp_path
):
    hub, archive = providers
    bundle = bundles()
    original = hub.create_commit
    attempted = []

    def compete(*args, **kwargs):
        result = original(*args, **kwargs)
        if not attempted and any(
            op.path_in_repo == "meganorm-publication.json" for op in args[1]
        ):
            attempted.append(True)
            with pytest.raises(IncompletePublicationError):
                push(bundle, tmp_path / "competitor")
        return result

    hub.create_commit = compete
    assert push(bundle, tmp_path).status == "complete"
    assert len(archive.deposits) == 1


@pytest.mark.parametrize("lost_journal", [False, True])
def test_interrupted_inherited_version_draft_recovers_exact_id(
    providers, bundles, tmp_path, lost_journal
):
    _, archive = providers
    first = push(bundles(), tmp_path)
    second_bundle = bundles(version="2.0.0")

    def stop(method, path):
        if method == "POST" and path.endswith("/newversion"):
            raise KeyboardInterrupt()

    archive.after = stop
    with pytest.raises(KeyboardInterrupt):
        push(second_bundle, tmp_path, previous=first.zenodo)
    archive.after = None
    assert archive.deposits["102"]["metadata"]["version"] == "1.0.0"
    destination = tmp_path / "other-machine" if lost_journal else tmp_path
    recovered = push(second_bundle, destination, draft_id="102", previous=first.zenodo)
    assert recovered.version == "2.0.0"
    assert len(archive.deposits) == 2
    assert sum(m == "POST" and p.endswith("/newversion") for m, p in archive.calls) == 1


def test_lost_reserved_journal_can_be_conditionally_reclaimed_without_a_draft(
    providers, bundles, tmp_path
):
    from meganorm.sharing.huggingface import HuggingFaceTransport

    hub, archive = providers
    bundle = bundles()
    original = hub.create_commit

    def stop(*args, **kwargs):
        result = original(*args, **kwargs)
        if any(op.path_in_repo == "meganorm-publication.json" for op in args[1]):
            raise KeyboardInterrupt()
        return result

    hub.create_commit = stop
    with pytest.raises(KeyboardInterrupt):
        push(bundle, tmp_path)
    hub.create_commit = original
    stale = HuggingFaceTransport().read_publication_intent(bundle.model_id)
    assert stale.phase == "reserved" and not archive.deposits
    recovered = push(bundle, tmp_path / "other-machine", recover_reserved=True)
    assert recovered.status == "complete" and len(archive.deposits) == 1
    with pytest.raises(VersionConflictError):
        HuggingFaceTransport().write_publication_intent(
            stale.model_copy(update={"phase": "creating"}), expected=stale
        )


def test_archive_license_is_preflighted_before_claiming_repository(
    providers, bundles, tmp_path
):
    hub, archive = providers
    with pytest.raises(IntegrityError):
        push(bundles(license="GPL-3.0-only"), tmp_path)
    assert hub.attempts == 0 and mutations(archive) == []
    assert push(bundles(), tmp_path).status == "complete"


def test_existing_payload_conflict_is_preflighted_before_archival_mutations(
    providers, bundles, tmp_path
):
    from meganorm.sharing.huggingface import HuggingFaceTransport

    hub, archive = providers
    original = bundles()
    HuggingFaceTransport().upload_bundle(
        original.path,
        repo_id=original.model_id,
        version=original.version,
        metadata_reviewed=True,
    )
    count = hub.attempts
    with pytest.raises(VersionConflictError):
        push(bundles(description="Different bytes"), tmp_path)
    assert hub.attempts == count and mutations(archive) == []
    assert push(original, tmp_path).status == "complete"


def test_empty_archive_account_cannot_start_another_model_family(
    providers, bundles, tmp_path, monkeypatch
):
    from meganorm.sharing.zenodo import ZenodoTransport

    hub, archive = providers
    first = push(bundles(), tmp_path)
    monkeypatch.setattr(ZenodoTransport, "list_model_versions", lambda *args: [])
    count = hub.attempts
    for previous in [None, first.zenodo]:
        with pytest.raises((VersionConflictError, IntegrityError)):
            push(bundles(version="2.0.0"), tmp_path, previous=previous)
    assert hub.attempts == count and len(archive.deposits) == 1


def test_completed_receipt_is_stable_after_other_versions_and_journal_loss(
    providers, bundles, tmp_path
):
    hub, _ = providers
    first_bundle = bundles()
    first = push(first_bundle, tmp_path)
    push(bundles(version="2.0.0"), tmp_path, previous=first.zenodo)
    hub.advance(hub.snapshots[hub.head])
    assert push(first_bundle, tmp_path) == first
    assert push(first_bundle, tmp_path / "other-machine") == first
