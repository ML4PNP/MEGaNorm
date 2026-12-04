"""Coordinator contracts at the existing SDK and HTTP transport boundaries."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
import numpy as np
from pcntoolkit import HBR
from API.test_pipeline_provenance import cohorts, dataset, FEATURE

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


def install_hub(monkeypatch, hub):
    import huggingface_hub
    from meganorm.sharing import huggingface

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: hub)
    monkeypatch.setattr(huggingface, "_open_public", hub.download)
    monkeypatch.setattr(
        huggingface.HuggingFaceTransport,
        "_create_commit",
        lambda self, *a, **kw: self._call(hub.create_commit, *a, **kw),
    )


@pytest.fixture
def providers(monkeypatch, tmp_path):
    from meganorm.sharing import zenodo

    hub = HubService(tmp_path)
    archive = ArchiveService()
    install_hub(monkeypatch, hub)
    monkeypatch.setattr(zenodo, "build_opener", lambda *args: archive)
    monkeypatch.setenv("ZENODO_SANDBOX_TOKEN", ZTOKEN)
    return hub, archive


def push(bundle, tmp_path, **kwargs):
    return Share.push(
        bundle,
        state_dir=tmp_path / "state",
        metadata_reviewed=True,
        zenodo=kwargs.pop("zenodo", "sandbox"),
        **kwargs,
    )


def mutations(archive):
    return [c for c in archive.calls if c[0] != "GET"]


@pytest.mark.parametrize("destination", [None, "sandbox"])
def test_publication_returns_matching_exact_provider_receipts(
    providers, bundles, tmp_path, monkeypatch, destination
):
    hub, archive = providers
    bundle = bundles()
    if destination is None:
        from meganorm.sharing.zenodo import ZenodoTransport

        def forbidden(*args, **kwargs):
            pytest.fail("Hub-only publication constructed a Zenodo client")

        monkeypatch.setattr(ZenodoTransport, "__init__", forbidden)
    release = push(bundle, tmp_path, zenodo=destination)
    assert release.status == "complete"
    assert release.bundle_sha256 == bundle.bundle_sha256
    assert (
        hub.snapshots[release.huggingface.commit]["releases/1.0.0/model.zip"]
        == bundle.path.read_bytes()
    )
    if destination is not None:
        assert archive.bytes[release.zenodo.record_id] == bundle.path.read_bytes()
        record = archive.deposits[release.zenodo.record_id]
        assert (
            release.huggingface.commit
            in record["metadata"]["related_identifiers"][0]["identifier"]
        )
    else:
        assert release.zenodo is None and not archive.calls
    writes = len(mutations(archive))
    assert push(bundle, tmp_path, zenodo=destination) == release
    assert push(bundle, tmp_path / "other-machine", zenodo=destination) == release
    assert len(mutations(archive)) == writes
    journal = b"".join(p.read_bytes() for p in (tmp_path / "state").rglob("*.json"))
    assert ZTOKEN.encode() not in journal
    assert b"PRIVATE_" not in journal


@pytest.mark.parametrize("destination", [None, "sandbox", "production"])
def test_dry_run_and_unreviewed_metadata_never_mutate(
    providers, bundles, tmp_path, monkeypatch, destination
):
    from meganorm.API import Share
    from meganorm.sharing.huggingface import HuggingFaceTransport
    from meganorm.sharing.zenodo import ZenodoTransport

    hub, archive = providers
    bundle = bundles()

    def forbidden(*args, **kwargs):
        pytest.fail("Dry run or unreviewed publication constructed a provider client")

    monkeypatch.setattr(HuggingFaceTransport, "__init__", forbidden)
    monkeypatch.setattr(ZenodoTransport, "__init__", forbidden)
    preview = Share.push(
        bundle, dry_run=True, zenodo=destination, state_dir=tmp_path / "state"
    )
    assert preview.bundle_sha256 == bundle.bundle_sha256
    assert preview.zenodo == destination
    assert not preview.metadata_ready
    with pytest.raises(PrivacyError):
        Share.push(bundle, zenodo=destination, state_dir=tmp_path / "state")
    assert not (tmp_path / "state").exists()
    assert not hub.calls and not archive.calls


@pytest.mark.parametrize(
    "destination,point",
    [
        ("sandbox", point)
        for point in ("create", "payload", "upload", "publish", "descriptor", "receipt")
    ]
    + [(None, point) for point in ("payload", "descriptor", "receipt")],
)
def test_interrupted_mutations_resume_without_duplicate_archive(
    providers, bundles, tmp_path, point, destination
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
        push(bundle, tmp_path, zenodo=destination)
    archive.after = None
    release = push(bundle, tmp_path, zenodo=destination)
    assert release.status == "complete"
    assert len(archive.deposits) == (destination is not None)
    assert sum(
        method == "POST" and path.endswith("/publish") for method, path in archive.calls
    ) == (destination is not None)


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
    second = push(bundles(version="2.0.0"), tmp_path, previous=first)
    assert second.zenodo.record_id != first.zenodo.record_id
    assert len(archive.deposits) == 2
    with pytest.raises(VersionConflictError):
        push(
            bundles(description="Conflicting historical version"),
            tmp_path,
            previous=second,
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
        push(second_bundle, tmp_path, previous=first)
    archive.after = None
    assert archive.deposits["102"]["metadata"]["version"] == "1.0.0"
    destination = tmp_path / "other-machine" if lost_journal else tmp_path
    recovered = push(second_bundle, destination, draft_id="102", previous=first)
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
    for previous in [None, first]:
        with pytest.raises((VersionConflictError, IntegrityError)):
            push(bundles(version="2.0.0"), tmp_path, previous=previous)
    assert hub.attempts == count and len(archive.deposits) == 1


def test_completed_receipt_is_stable_after_other_versions_and_journal_loss(
    providers, bundles, tmp_path
):
    hub, _ = providers
    first_bundle = bundles()
    first = push(first_bundle, tmp_path)
    push(bundles(version="2.0.0"), tmp_path, previous=first)
    hub.advance(hub.snapshots[hub.head])
    assert push(first_bundle, tmp_path) == first
    assert push(first_bundle, tmp_path / "other-machine") == first


@pytest.mark.parametrize("destination", [None, "sandbox"])
def test_release_destination_cannot_change_during_recovery_or_after_completion(
    providers, bundles, tmp_path, destination
):
    hub, archive = providers
    bundle = bundles()
    original = hub.create_commit

    def stop_after_payload(*args, **kwargs):
        result = original(*args, **kwargs)
        if any(op.path_in_repo.endswith("/model.zip") for op in args[1]):
            raise KeyboardInterrupt()
        return result

    hub.create_commit = stop_after_payload
    with pytest.raises(KeyboardInterrupt):
        push(bundle, tmp_path, zenodo=destination)
    hub.create_commit = original
    other = "sandbox" if destination is None else None
    for completed in (False, True):
        if completed:
            push(bundle, tmp_path, zenodo=destination)
        writes = hub.attempts, len(mutations(archive))
        for directory in (tmp_path, tmp_path / "other-machine"):
            with pytest.raises((VersionConflictError, IncompletePublicationError)):
                push(bundle, directory, zenodo=other)
        assert (hub.attempts, len(mutations(archive))) == writes


def test_hub_payload_can_finish_after_losing_local_state(providers, bundles, tmp_path):
    hub, archive = providers
    bundle = bundles()
    original = hub.create_commit

    def stop_after_payload_receipt(*args, **kwargs):
        result = original(*args, **kwargs)
        document = hub.snapshots[hub.head].get("meganorm-publication.json")
        if document and json.loads(document)["phase"] == "payload":
            raise KeyboardInterrupt()
        return result

    hub.create_commit = stop_after_payload_receipt
    with pytest.raises(KeyboardInterrupt):
        push(bundle, tmp_path, zenodo=None)
    payload = next(
        commit
        for commit, files in hub.snapshots.items()
        if "releases/1.0.0/model.zip" in files
    )
    hub.create_commit = original
    release = push(bundle, tmp_path / "other-machine", zenodo=None)
    assert release.huggingface.commit == payload
    assert release.zenodo is None and not archive.calls


@pytest.mark.parametrize(
    "destination,operation", [(None, "transfer"), ("sandbox", "extend")]
)
def test_fetched_model_runs_pipeline_adapts_and_publishes_a_self_contained_child(
    tmp_path, providers, cohorts, monkeypatch, destination, operation
):
    from meganorm.API import Config, NormativeModel, Pipeline
    from .test_share import PUBLIC
    from meganorm.sharing.huggingface import HuggingFaceTransport
    from meganorm.sharing.zenodo import ZenodoTransport

    hub, _ = providers
    reference_features = Pipeline(
        config=Config(), output_dir=tmp_path / "reference_features", progress=False
    ).run(cohorts)
    model = NormativeModel(
        estimator=HBR(cores=1, chains=2, draws=20, tune=20, progressbar=False),
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=tmp_path / "reference_model",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(reference_features, responses=[FEATURE], train_fraction=None)
    bundle = Share.export(
        model,
        output_dir=tmp_path / "reference_bundle",
        model_id=hub.repo_id,
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    release = Share.push(
        bundle,
        zenodo=destination,
        state_dir=tmp_path / "publication",
        metadata_reviewed=True,
    )
    loaded = Share.fetch(
        release.model_id, version=release.version, cache_dir=tmp_path / "cache"
    )
    assert type(loaded) is NormativeModel
    assert loaded.recipe == model.recipe and loaded.capabilities == model.capabilities
    original_predictions = model.predict(reference_features)
    fetched_predictions = loaded.predict(reference_features)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            getattr(original_predictions, field), getattr(fetched_predictions, field)
        )
    local = Pipeline(
        config=loaded.config, output_dir=tmp_path / "local_features", progress=False
    ).run(dataset(tmp_path, "local", site="site_c", offset=100))
    local_train, evaluation = local.train_test_split(
        train_fraction=0.75,
        stratify=loaded.batch_effects,
    )
    settings = {"n_synth_samples": 48} if operation == "extend" else {}
    child = getattr(loaded, operation)(
        local_train, output_dir=tmp_path / "child", **settings
    )
    assert child._fit_provenance.training is local_train._provenance
    assert not local_train._provenance.overlaps(evaluation._provenance)
    expected = child.predict(evaluation)
    child_bundle = Share.export(
        child,
        output_dir=tmp_path / "child_bundle",
        model_id="consumer/local",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    child_hub = HubService(tmp_path)
    child_hub.repo_id = child_bundle.model_id
    install_hub(monkeypatch, child_hub)
    child_release = Share.push(
        child_bundle,
        zenodo=destination,
        state_dir=tmp_path / "publication",
        metadata_reviewed=True,
    )
    restored = Share.fetch(child_release, cache_dir=tmp_path / "cache")
    assert type(restored) is NormativeModel
    assert restored.recipe == model.recipe == child.recipe
    assert restored.manifest.lineage.operation == operation
    parent = restored.manifest.lineage.parent
    assert (parent.model_id, parent.version, parent.bundle_sha256, parent.source) == (
        release.model_id,
        release.version,
        release.bundle_sha256,
        release.huggingface,
    )
    actual = restored.predict(evaluation)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            getattr(expected, field), getattr(actual, field), rtol=1e-6, atol=1e-8
        )
    assert restored._fit_provenance is None

    def forbidden(*args, **kwargs):
        pytest.fail("Offline fetch constructed a provider client")

    monkeypatch.setattr(HuggingFaceTransport, "__init__", forbidden)
    monkeypatch.setattr(ZenodoTransport, "__init__", forbidden)
    offline = Share.fetch(child_release, cache_dir=tmp_path / "cache", offline=True)
    assert offline.bundle_sha256 == child_release.bundle_sha256
    assert (
        Share.fetch(release, cache_dir=tmp_path / "cache", offline=True).recipe
        == model.recipe
    )
