"""Resumable Hub publication with optional archiving of the same snapshot."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .bundle import DEFAULT_LIMITS, staged
from .errors import (
    IncompletePublicationError,
    IntegrityError,
    PrivacyError,
    VersionConflictError,
)
from .huggingface import (
    HuggingFaceTransport,
    HubDescriptor,
    PayloadReceipt,
    PayloadRecord,
    PublicationIntent,
    _parse,
)
from .schema import (
    HuggingFaceReference,
    ModelBundle,
    PublicationPreview,
    PublishedRelease,
)
from .zenodo import ZenodoTransport, BundleIdentity, _metadata, _MutationDenied
from ._storage import key, locked, private_root, read_state, write_state


def _release(descriptor, archive, limits):
    doc = descriptor.descriptor
    source = HuggingFaceReference(repo_id=doc.repo_id, commit=doc.payload_commit)
    if doc.zenodo is not None:
        record = archive.get_record(doc.zenodo)
        if (
            record.model_id,
            record.version,
            record.bundle_sha256,
            record.huggingface,
        ) != (
            doc.repo_id,
            doc.version,
            doc.bundle_sha256,
            source,
        ):
            raise IntegrityError(
                "Published providers disagree about model identity or linkage."
            )
        with TemporaryDirectory(prefix="meganorm-verify-release-") as temp:
            archive.download_bundle(
                doc.zenodo,
                expected_sha256=doc.bundle_sha256,
                output_dir=Path(temp) / "verified",
            )
    return PublishedRelease(
        model_id=doc.repo_id,
        version=doc.version,
        huggingface=source,
        descriptor_commit=descriptor.commit,
        zenodo=doc.zenodo,
        bundle_sha256=doc.bundle_sha256,
        status="complete",
    )


def push(
    bundle,
    *,
    create_repo=True,
    token=None,
    state_dir=None,
    zenodo=None,
    previous=None,
    draft_id=None,
    metadata_reviewed=False,
    dry_run=False,
    recover_reserved=False,
    limits=DEFAULT_LIMITS,
):
    """Publish an exact bundle to the selected services, recovering known work.

    Remote intent is conditional and repository-wide. An uncertain create is
    reconciled by identity; an uncertain publish is read-only until confirmed.
    A missing local journal requires an explicit existing draft_id to recover an
    unfinished remote owner. A reserved (pre-create) owner can instead be
    conditionally reclaimed with recover_reserved=True. No lease expires and no
    published artifact is deleted.
    """
    path = bundle.path if isinstance(bundle, ModelBundle) else bundle
    expected_digest = bundle.bundle_sha256 if isinstance(bundle, ModelBundle) else None
    if any(
        type(value) is not bool for value in (create_repo, dry_run, recover_reserved)
    ):
        raise ValueError("create_repo, dry_run and recover_reserved must be booleans.")
    if token is not None and (not isinstance(token, str) or not token.strip()):
        raise ValueError("token must be a non-empty string or None.")
    if not dry_run and metadata_reviewed is not True:
        raise PrivacyError("Review public metadata before publication.")
    if zenodo not in (None, "sandbox", "production"):
        raise ValueError("Choose zenodo=None, 'sandbox' or 'production'.")
    if zenodo is None and (previous is not None or draft_id is not None):
        raise ValueError("previous and draft_id apply only to Zenodo publication.")
    previous_release = None if previous is None else _parse(PublishedRelease, previous)
    if previous_release is not None:
        previous = previous_release.zenodo
        if previous is None or previous.environment != zenodo:
            raise IntegrityError(
                "Previous release must have an archive in the selected environment."
            )
    with staged(path, limits, expected_digest) as (root, manifest, digest):
        snapshot = root.parent / "archive.zip"
        model_id, version = manifest.model_id, manifest.version
        if previous_release is not None and previous_release.model_id != model_id:
            raise IntegrityError(
                "Previous release belongs to another model; child ancestry is recorded automatically."
            )
        if zenodo is not None:
            _metadata(
                BundleIdentity(
                    model_id=model_id,
                    version=version,
                    bundle_sha256=digest,
                    size_bytes=snapshot.stat().st_size,
                ),
                manifest.metadata,
            )
        if dry_run:
            return PublicationPreview(
                repo_id=model_id,
                version=version,
                files=manifest.files,
                bundle_sha256=digest,
                metadata_ready=metadata_reviewed is True,
                zenodo=zenodo,
            )
        hub = HuggingFaceTransport(token=token, limits=limits)
        archive = (
            ZenodoTransport(environment=zenodo, limits=limits)
            if zenodo is not None
            else None
        )
        state = private_root(
            state_dir or Path.home() / ".cache" / "meganorm" / "publication"
        )
        journal_path = state / (key(model_id, version) + ".json")
        with locked(state, key(model_id)):
            saved = read_state(journal_path)
            journal = None if saved is None else _parse(PublicationIntent, saved)
            identity = (model_id, version, digest, zenodo)

            def matches(intent):
                return (
                    intent.repo_id,
                    intent.version,
                    intent.bundle_sha256,
                    intent.environment,
                ) == identity

            if journal is not None and not matches(journal):
                raise VersionConflictError(
                    "Local publication state belongs to different content or destination."
                )
            if journal is not None:
                if previous is not None and journal.previous != previous:
                    raise VersionConflictError(
                        "Previous archive differs from the saved operation."
                    )
                previous = journal.previous
            head = hub.prepare_repository(
                model_id, create_repo=create_repo, metadata_reviewed=True
            )
            current = hub.read_publication_intent(model_id)
            completion = hub.read_completion(model_id, version)
            descriptor = hub.read_descriptor(
                model_id,
                version,
                revision=completion.descriptor_commit if completion else None,
            )
            if completion is not None and descriptor is None:
                raise IntegrityError("The completed descriptor is missing.")
            if descriptor is not None:
                if (
                    descriptor.descriptor.bundle_sha256 != digest
                    or getattr(descriptor.descriptor.zenodo, "environment", None)
                    != zenodo
                ):
                    raise VersionConflictError(
                        "This version already has a different complete publication."
                    )
                release = _release(descriptor, archive, limits)
                if completion is not None and completion != release:
                    raise IntegrityError(
                        "Completion receipt differs from the verified providers."
                    )
                if completion is None:
                    completion = hub.write_completion(release)
                if (
                    current is not None
                    and matches(current)
                    and current.phase != "complete"
                ):
                    history = dict(current.archives)
                    if release.zenodo is not None:
                        history[zenodo] = release.zenodo
                    done = current.model_copy(
                        update={
                            "phase": "complete",
                            "mutation_id": uuid4().hex,
                            "descriptor_commit": release.descriptor_commit,
                            "archives": history,
                        }
                    )
                    write_state(journal_path, done.model_dump(mode="json"))
                    hub.write_publication_intent(done, expected=current)
                return completion
            # Validate any pre-existing payload before claiming the repository or
            # creating an archive. A recoverable payload-only upload is allowed.
            hub._payload_receipt(
                model_id,
                version,
                head,
                PayloadRecord(
                    repo_id=model_id,
                    version=version,
                    bundle_sha256=digest,
                    size_bytes=snapshot.stat().st_size,
                ),
            )
            history = dict(current.archives) if current is not None else {}
            if current is not None and current.phase == "complete" and current.zenodo:
                history[current.environment] = current.zenodo
            if (
                current is not None
                and current.phase != "complete"
                and not matches(current)
            ):
                raise IncompletePublicationError(
                    "Another publication owns this repository; finish it with its original destination choice."
                )
            if current is not None and matches(current) and current.phase != "complete":
                if previous is not None and previous != current.previous:
                    raise VersionConflictError(
                        "Previous archive differs from the remote operation."
                    )
                previous = current.previous
            anchor = history.get(zenodo)
            if anchor is not None and previous != anchor:
                raise VersionConflictError(
                    "Continue the repository's existing archive family using its previous exact version."
                )
            if archive is not None:
                versions = archive.list_model_versions(model_id)
                same = [v for v in versions if v.version == version]
                if len(same) > 1 or any(
                    v.bundle_sha256 != digest or v.size_bytes != snapshot.stat().st_size
                    for v in same
                ):
                    raise VersionConflictError(
                        "An archived version conflicts with this bundle or is ambiguous."
                    )
                if versions and not same and previous is None:
                    raise VersionConflictError(
                        "Supply the previous exact Zenodo version when adding a model version."
                    )
                parents = []
                if previous is not None:
                    parents = [
                        v for v in versions if v.reference == previous and v.submitted
                    ]
                    if len(parents) != 1:
                        raise IntegrityError(
                            "Previous archive is not an owned published model version."
                        )
                    if previous_release is not None and (
                        parents[0].version != previous_release.version
                        or parents[0].bundle_sha256 != previous_release.bundle_sha256
                    ):
                        raise IntegrityError(
                            "Previous release differs from its archived version."
                        )
                    if any(v.concept_id != parents[0].concept_id for v in versions):
                        raise VersionConflictError(
                            "Model versions occupy multiple archive families."
                        )
                if draft_id is not None:
                    draft_id = str(draft_id)
                    candidates = [
                        v for v in versions if v.reference.record_id == draft_id
                    ]
                    inherited = bool(
                        parents
                        and len(candidates) == 1
                        and not candidates[0].submitted
                        and candidates[0].concept_id == parents[0].concept_id
                        and (
                            candidates[0].version,
                            candidates[0].bundle_sha256,
                            candidates[0].size_bytes,
                        )
                        == (
                            parents[0].version,
                            parents[0].bundle_sha256,
                            parents[0].size_bytes,
                        )
                    )
                    if len(candidates) != 1 or (
                        candidates[0] not in same and not inherited
                    ):
                        raise IntegrityError(
                            "Recovery ID must identify the exact bundle or its inherited version draft."
                        )
            if current is not None and current.phase != "complete":
                if journal is None or journal.operation_id != current.operation_id:
                    if current.phase == "reserved" and recover_reserved:
                        replacement = current.model_copy(
                            update={
                                "operation_id": uuid4().hex,
                                "mutation_id": uuid4().hex,
                            }
                        )
                        write_state(journal_path, replacement.model_dump(mode="json"))
                        current = hub.write_publication_intent(
                            replacement, expected=current
                        )
                    elif archive is None and current.phase == "payload":
                        # Only immutable Hub writes remain. Verify the pinned
                        # payload below and reconcile completion even if the
                        # local journal was lost; conditional writes still apply.
                        pass
                    elif draft_id is None:
                        raise IncompletePublicationError(
                            "Restore the original state directory, recover an archive with its exact draft_id, or use recover_reserved=True for an unstarted reservation."
                        )
                    journal = current
                    previous = current.previous
            else:
                if journal is None:
                    journal = PublicationIntent(
                        operation_id=uuid4().hex,
                        mutation_id=uuid4().hex,
                        repo_id=model_id,
                        version=version,
                        bundle_sha256=digest,
                        environment=zenodo,
                        phase="reserved",
                        previous=previous,
                        archives=history,
                    )
                elif journal.phase != "reserved":
                    raise IncompletePublicationError(
                        "Remote operation state is missing; reconcile the existing archive before restarting."
                    )
                write_state(journal_path, journal.model_dump(mode="json"))
                current = hub.write_publication_intent(journal, expected=current)
            write_state(journal_path, current.model_dump(mode="json"))

            def advance(phase, **values):
                nonlocal current
                candidate = current.model_copy(
                    update=dict(phase=phase, mutation_id=uuid4().hex, **values)
                )
                write_state(journal_path, candidate.model_dump(mode="json"))
                current = hub.write_publication_intent(candidate, expected=current)

            if archive is not None:
                creating_now = current.phase == "reserved"
                if creating_now:
                    advance("creating")
                known_id = (
                    current.zenodo.record_id
                    if current.zenodo
                    else (draft_id or (same[0].reference.record_id if same else None))
                )
                if known_id is None and not creating_now:
                    raise IncompletePublicationError(
                        "Draft creation is uncertain; recover its exact ID before any new create."
                    )
                try:
                    draft = archive.prepare_draft(
                        snapshot,
                        metadata_reviewed=True,
                        draft_id=known_id,
                        previous=previous,
                    )
                except _MutationDenied:
                    if current.phase == "creating":
                        advance("reserved")
                    raise
                if current.zenodo is not None and current.zenodo != draft.reference:
                    raise IntegrityError(
                        "Recovered archive differs from the reserved operation."
                    )
                if current.phase == "creating":
                    advance("draft", zenodo=draft.reference)
            if current.payload_commit is None:
                payload = hub.upload_bundle(
                    snapshot, repo_id=model_id, version=version, metadata_reviewed=True
                )
                advance("payload", payload_commit=payload.commit)
            else:
                payload = PayloadReceipt(
                    repo_id=model_id,
                    version=version,
                    bundle_sha256=digest,
                    size_bytes=snapshot.stat().st_size,
                    commit=current.payload_commit,
                )
                with TemporaryDirectory(prefix="meganorm-resume-payload-") as temp:
                    hub.download_bundle(payload, output_dir=Path(temp) / "verified")
            if archive is not None:
                draft = archive.link_payload(draft, payload)
                if current.phase == "payload":
                    advance("linked")
                if current.phase in ("linked", "draft"):
                    archive.upload_bundle(draft, snapshot)
                    advance("uploaded")
                publishing_now = current.phase == "uploaded"
                if publishing_now:
                    advance("publishing")
                try:
                    record = archive.publish(draft, reconcile_only=not publishing_now)
                except _MutationDenied:
                    advance("uploaded")
                    raise
                if record.huggingface != HuggingFaceReference(
                    repo_id=model_id, commit=payload.commit
                ):
                    raise IntegrityError(
                        "Archive does not reference the verified payload."
                    )
            descriptor = hub.write_descriptor(
                HubDescriptor(
                    repo_id=model_id,
                    version=version,
                    payload_commit=payload.commit,
                    bundle_sha256=digest,
                    zenodo=record.reference if archive is not None else None,
                ),
                metadata_reviewed=True,
            )
            release = _release(descriptor, archive, limits)
            release = hub.write_completion(release)
            history = dict(current.archives)
            if release.zenodo is not None:
                history[zenodo] = release.zenodo
            advance(
                "complete",
                descriptor_commit=release.descriptor_commit,
                archives=history,
            )
            return release
