"""First-push repository preparation and credentials, with no live providers."""

import logging

import pytest

pytest.importorskip("huggingface_hub")
from huggingface_hub.errors import (
    GatedRepoError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from meganorm.API import Share
from meganorm.sharing.errors import (
    AuthorizationError,
    IncompletePublicationError,
    IntegrityError,
    PrivacyError,
    TransportError,
    VersionConflictError,
)
from support.hub import TOKEN, api_error
from support.publication import push


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_first_push_creates_exact_public_model_and_retains_versions(
    shared_fit, providers, tmp_path
):
    hub, archive = providers
    bundle = shared_fit[1]
    hub.repo_id = bundle.model_id
    hub.exists = False
    first = push(bundle, tmp_path, zenodo=None)
    assert first.model_id == bundle.model_id
    assert hub.calls[:3] == [
        ("info", "main"),
        ("create", bundle.model_id, False, True),
        ("info", "main"),
    ]
    attempts = hub.attempts
    assert push(bundle, tmp_path, zenodo=None, create_repo=False) == first
    assert hub.attempts == attempts
    second_bundle = Share.export(
        Share.load(bundle),
        output_dir=tmp_path / "bundles",
        version="0.2.0",
        metadata_reviewed=True,
    )
    second = push(second_bundle, tmp_path, zenodo=None)
    assert second.version == "0.2.0"
    assert (
        hub.snapshots[hub.head]["releases/0.1.0/model.zip"] == bundle.path.read_bytes()
    )
    assert (
        hub.snapshots[hub.head]["releases/0.2.0/model.zip"]
        == second_bundle.path.read_bytes()
    )
    assert push(bundle, tmp_path, zenodo=None) == first
    changed = Share.export(
        Share.load(bundle),
        output_dir=tmp_path / "changed",
        metadata={
            **Share.load(bundle).manifest.metadata.model_dump(mode="json"),
            "description": "Changed public description.",
        },
        metadata_reviewed=True,
    )
    head = hub.head
    with pytest.raises(VersionConflictError):
        push(changed, tmp_path / "other-machine", zenodo=None)
    assert hub.head == head
    assert len([c for c in hub.calls if c[0] == "create"]) == 1
    assert not archive.calls


@pytest.mark.parametrize("create_repo", [False, True])
def test_existing_repository_needs_no_creation_permission(
    providers, bundles, tmp_path, create_repo
):
    hub, _ = providers
    hub.allow_create = False
    release = push(bundles(), tmp_path, zenodo=None, create_repo=create_repo)
    assert release.status == "complete"
    assert not any(c[0] == "create" for c in hub.calls)


def test_missing_repository_with_creation_disabled_is_actionable(
    providers, bundles, tmp_path
):
    hub, archive = providers
    hub.exists = False
    with pytest.raises(AuthorizationError, match="manually or enable create_repo=True"):
        push(bundles(), tmp_path, create_repo=False)
    assert not hub.exists and hub.attempts == 0
    assert hub.calls == [("info", "main")] and not archive.calls


@pytest.mark.parametrize(
    "failure,expected",
    [
        (api_error(401, RepositoryNotFoundError), AuthorizationError),
        (api_error(403, RepositoryNotFoundError), AuthorizationError),
        (api_error(403, GatedRepoError), AuthorizationError),
        (api_error(404, RevisionNotFoundError), AuthorizationError),
        (api_error(404), AuthorizationError),
        (api_error(503), TransportError),
        (TimeoutError(TOKEN), TransportError),
    ],
    ids=[
        "unauthenticated",
        "forbidden",
        "gated",
        "revision",
        "generic-404",
        "server",
        "network",
    ],
)
def test_lookup_failures_do_not_trigger_creation(
    providers, bundles, tmp_path, failure, expected, caplog
):
    hub, archive = providers
    hub.fail_info = failure
    caplog.set_level(logging.DEBUG)
    with pytest.raises(expected) as error:
        push(bundles(), tmp_path, token=TOKEN)
    assert TOKEN not in str(error.value) and error.value.__context__ is None
    assert TOKEN not in caplog.text
    assert hub.calls == [("info", "main")] and hub.attempts == 0
    assert not archive.calls
    assert not list((tmp_path / "state").glob("*.json"))


def test_creation_permission_failure_is_sanitized(providers, bundles, tmp_path):
    hub, archive = providers
    hub.exists = hub.allow_create = False
    with pytest.raises(AuthorizationError, match="destination namespace") as error:
        push(bundles(), tmp_path, token=TOKEN)
    assert TOKEN not in str(error.value) and error.value.__context__ is None
    assert not hub.exists and hub.attempts == 0 and not archive.calls
    assert not list((tmp_path / "state").glob("*.json"))


@pytest.mark.parametrize("restriction", [None, "private", "gated", "write", "identity"])
def test_concurrent_creation_rechecks_repository_before_publication(
    providers, bundles, tmp_path, restriction
):
    hub, archive = providers
    hub.exists = False

    def concurrent_create():
        hub.exists = True
        if restriction == "private":
            hub.private = True
        elif restriction == "gated":
            hub.gated = "auto"
        elif restriction == "write":
            hub.allow_write = False
        elif restriction == "identity":
            original = hub.repo_info

            def moved(*args, **kwargs):
                info = original(*args, **kwargs)
                info.id = "another-owner/example"
                return info

            hub.repo_info = moved
        raise api_error(409)

    hub.before_create = concurrent_create
    bundle = bundles()
    if restriction is None:
        assert push(bundle, tmp_path, zenodo=None).status == "complete"
    else:
        with pytest.raises(AuthorizationError):
            push(bundle, tmp_path, zenodo=None)
        assert hub.attempts == 0
        assert hub.private is (restriction == "private")
        assert hub.gated == ("auto" if restriction == "gated" else False)
    assert not archive.calls


def test_upload_failure_after_creation_resumes_same_release(
    providers, bundles, tmp_path, monkeypatch
):
    hub, _ = providers
    hub.exists = False
    bundle = bundles()
    commit = hub.create_commit
    failed = False

    def interrupt(repo, operations, **kwargs):
        nonlocal failed
        if not failed and any(
            op.path_in_repo.endswith("/model.zip") for op in operations
        ):
            failed = True
            raise api_error(503)
        return commit(repo, operations, **kwargs)

    monkeypatch.setattr(hub, "create_commit", interrupt)
    with pytest.raises(IncompletePublicationError):
        push(bundle, tmp_path, zenodo=None)
    assert hub.exists and failed
    release = push(bundle, tmp_path, zenodo=None)
    assert release.status == "complete"
    assert len([c for c in hub.calls if c[0] == "create"]) == 1


@pytest.mark.parametrize("token", [None, TOKEN], ids=["discovery", "explicit"])
def test_push_credentials_are_ephemeral_and_never_reach_zenodo(
    providers, bundles, tmp_path, monkeypatch, caplog, token
):
    import huggingface_hub

    def forbidden(*args, **kwargs):
        pytest.fail("Publication must not log in or change stored credentials.")

    monkeypatch.setattr(huggingface_hub, "login", forbidden)
    monkeypatch.setattr(huggingface_hub, "logout", forbidden)
    caplog.set_level(logging.DEBUG)
    hub, archive = providers
    hub.exists = False
    bundle = bundles()
    release = push(bundle, tmp_path, token=token)
    assert push(bundle, tmp_path, token=token) == release
    assert hub.client_tokens == [token, token]
    assert hub.download_tokens and set(hub.download_tokens) == {token}
    assert archive.calls  # The fixture checks its separate Zenodo credential.
    assert TOKEN not in caplog.text and TOKEN not in release.model_dump_json()
    assert TOKEN.encode() not in bundle.path.read_bytes()
    for path in (tmp_path / "state").rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes()
    assert all(TOKEN.encode() not in data for data in hub.snapshots[hub.head].values())
    assert all(TOKEN.encode() not in data for data in archive.bytes.values())


@pytest.mark.parametrize("invalid", ["review", "bundle"])
def test_review_and_validation_precede_repository_creation(
    providers, bundles, tmp_path, invalid
):
    hub, archive = providers
    hub.exists = False
    bundle = bundles()
    if invalid == "bundle":
        bundle.path.write_bytes(b"not a bundle")
    with pytest.raises(PrivacyError if invalid == "review" else IntegrityError):
        Share.push(bundle, metadata_reviewed=invalid != "review", token=TOKEN)
    assert not hub.client_tokens and not hub.calls and not archive.calls


def test_dry_run_with_creation_and_token_never_constructs_clients(
    providers, bundles, tmp_path, monkeypatch
):
    from meganorm.sharing.huggingface import HuggingFaceTransport
    from meganorm.sharing.zenodo import ZenodoTransport

    def forbidden(*args, **kwargs):
        pytest.fail("A local preview must not construct a provider client.")

    monkeypatch.setattr(HuggingFaceTransport, "__init__", forbidden)
    monkeypatch.setattr(ZenodoTransport, "__init__", forbidden)
    hub, archive = providers
    preview = Share.push(
        bundles(),
        token=TOKEN,
        create_repo=True,
        dry_run=True,
        zenodo="sandbox",
        state_dir=tmp_path / "state",
    )
    assert not preview.metadata_ready and TOKEN not in preview.model_dump_json()
    assert not hub.calls and not archive.calls
    assert not (tmp_path / "state").exists()
