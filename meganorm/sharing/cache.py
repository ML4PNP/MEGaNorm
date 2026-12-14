"""Exact-reference downloads, verified atomic cache entries and offline reuse."""

import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from pydantic import Field, model_validator

from ._storage import key, locked, private_root, read_state, sanitized, write_state
from .bundle import DEFAULT_LIMITS, staged
from .errors import IncompletePublicationError, IntegrityError, TransportError
from .huggingface import HuggingFaceTransport, PayloadReceipt, _parse
from .schema import (
    SHA256,
    FetchedModel,
    HuggingFaceReference,
    ModelId,
    PublishedRelease,
    ReleaseVersion,
    SourceReference,
    ZenodoReference,
    _StrictModel,
)
from .zenodo import ZenodoTransport


class CacheReceipt(_StrictModel):
    """Bound the resolved source to the validated local bytes; never stores paths."""

    schema_version: int = 1
    request: list[str]
    model_id: ModelId
    version: ReleaseVersion
    source: SourceReference
    bundle_sha256: SHA256
    size_bytes: Annotated[int, Field(gt=0)]
    release: PublishedRelease | None = None

    @model_validator(mode="after")
    def coherent(self):
        if self.schema_version != 1:
            raise ValueError("Unsupported cache receipt.")
        if self.request == ["huggingface", self.model_id, self.version]:
            if self.release is None:
                raise ValueError(
                    "A repository cache entry requires its release receipt."
                )
        elif isinstance(self.source, ZenodoReference) and self.request == [
            "zenodo",
            self.source.environment,
            self.source.record_id,
            self.source.version_doi,
        ]:
            pass
        else:
            raise ValueError("Cache request and resolved identity disagree.")
        if (
            isinstance(self.source, HuggingFaceReference)
            and self.source.repo_id != self.model_id
        ):
            raise ValueError("Cache source does not match the model.")
        if self.release is not None:
            r = self.release
            if (r.model_id, r.version, r.bundle_sha256) != (
                self.model_id,
                self.version,
                self.bundle_sha256,
            ) or self.source not in (r.huggingface, r.zenodo):
                raise ValueError("Cache release and source disagree.")
        return self


def _request(reference, version):
    if isinstance(reference, PublishedRelease):
        release = _parse(PublishedRelease, reference)
        if version is not None and version != release.version:
            raise IntegrityError("Requested version differs from the receipt.")
        return ["huggingface", release.model_id, release.version], release
    if isinstance(reference, ZenodoReference):
        ref = _parse(ZenodoReference, reference)
    elif isinstance(reference, str) and re.fullmatch(
        r"10\.(5281|5072)/zenodo\.[1-9][0-9]*", reference
    ):
        ref = ZenodoReference(
            environment="sandbox" if reference.startswith("10.5072/") else "production",
            record_id=reference.rsplit(".", 1)[1],
            version_doi=reference,
        )
    else:
        return [
            "huggingface",
            _parse(ModelId, reference),
            _parse(ReleaseVersion, version),
        ], None
    if version is not None:
        raise ValueError("A version DOI already pins its exact record; omit version.")
    return ["zenodo", ref.environment, ref.record_id, ref.version_doi], ref


def _archive_entry(reference, request, limits, release=None):
    archive = ZenodoTransport(environment=reference.environment, limits=limits)
    record = archive.get_record(reference)
    if release is not None and (
        record.model_id,
        record.version,
        record.bundle_sha256,
        record.huggingface,
    ) != (
        release.model_id,
        release.version,
        release.bundle_sha256,
        release.huggingface,
    ):
        raise IntegrityError(
            "Archival fallback does not match the exact requested release."
        )
    return CacheReceipt(
        request=request,
        model_id=record.model_id,
        version=record.version,
        source=reference,
        bundle_sha256=record.bundle_sha256,
        size_bytes=record.size_bytes,
        release=release,
    )


def _resolve(request, pinned, limits):
    if request[0] == "zenodo":
        return _archive_entry(pinned, request, limits)
    hub = HuggingFaceTransport(token=False, limits=limits)
    release = pinned
    try:
        if pinned is None:
            pinned = hub.read_completion(request[1], request[2])
            release = pinned
        resolved = hub.read_descriptor(
            request[1],
            request[2],
            revision=pinned.descriptor_commit if pinned else None,
        )
        if resolved is None:
            raise IncompletePublicationError(
                "This version has no completed release descriptor."
            )
        d = resolved.descriptor
        release = PublishedRelease(
            model_id=d.repo_id,
            version=d.version,
            huggingface=HuggingFaceReference(
                repo_id=d.repo_id, commit=d.payload_commit
            ),
            descriptor_commit=resolved.commit,
            zenodo=d.zenodo,
            bundle_sha256=d.bundle_sha256,
            status="complete",
        )
        if pinned is not None and release != pinned:
            raise IntegrityError(
                "Remote descriptor differs from the exact release receipt."
            )
        payload = hub._payload_receipt(d.repo_id, d.version, d.payload_commit, None)
        if payload is None or payload.bundle_sha256 != d.bundle_sha256:
            raise IntegrityError("Descriptor does not identify a verified payload.")
        return CacheReceipt(
            request=request,
            model_id=d.repo_id,
            version=d.version,
            source=release.huggingface,
            bundle_sha256=d.bundle_sha256,
            size_bytes=payload.size_bytes,
            release=release,
        )
    except TransportError:
        if release is None or release.zenodo is None:
            raise
        return _archive_entry(release.zenodo, request, limits, release)


def _verify(path, entry, limits):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise IntegrityError("Cache paths must not traverse symbolic links.")
    with staged(path, limits, entry.bundle_sha256) as (_, manifest, digest):
        if (manifest.model_id, manifest.version) != (
            entry.model_id,
            entry.version,
        ) or path.stat().st_size != entry.size_bytes:
            raise IntegrityError(
                "Cached bytes have a different model identity or size."
            )


def _archive_path(root, entry):
    owner, name = entry.model_id.split("/")
    return root / owner / f"{name}-{entry.version}.zip"


def _cached_path(root, entry):
    path = _archive_path(root, entry)
    if path.exists() or path.is_symlink():
        return path
    # Previously downloaded archives keep their verified receipt and remain
    # usable offline. New downloads always use the readable model/version path.
    legacy = root / "blobs" / entry.bundle_sha256 / "model.zip"
    return legacy if legacy.exists() or legacy.is_symlink() else path


def verify_fetched(value, limits=DEFAULT_LIMITS):
    """Verify a fetch result and its stored source receipt before model loading."""
    value = _parse(FetchedModel, value)
    with sanitized():
        receipt_path = value.lock_receipt.absolute()
        document = read_state(receipt_path)
        if document is None:
            raise IntegrityError("The fetch lock receipt is missing.")
        entry = _parse(CacheReceipt, document)
        root = receipt_path.parent.parent
        expected = value.path.absolute()
        allowed = (
            _archive_path(root, entry),
            root / "blobs" / entry.bundle_sha256 / "model.zip",
        )
        if (
            expected not in allowed
            or receipt_path.parent.name != "refs"
            or value.source != entry.source
            or value.bundle_sha256 != entry.bundle_sha256
            or receipt_path.name != key(*entry.request) + ".json"
        ):
            raise IntegrityError(
                "Fetch result differs from its validated lock receipt."
            )
        _verify(expected, entry, limits)
    return entry


def _promote(output, target, entry, limits):
    # Raise outside the OS exception handler so private paths are not retained
    # in an exception context (including by a generator context manager).
    exists = False
    try:
        os.link(output, target)
    except FileExistsError:
        exists = True
    except OSError:
        pass
    else:
        return
    if exists:
        _verify(target, entry, limits)
        return
    raise IntegrityError("The verified cache entry could not be stored.") from None


def fetch(
    reference, *, version=None, cache_dir=None, offline=False, limits=DEFAULT_LIMITS
):
    """Fetch an exact model version or DOI; reuse only fully verified cache bytes.

    A repo reference requires version. A completed release receipt permits exact
    archival fallback if Hugging Face is unavailable. Offline mode resolves only
    saved receipts, without importing or calling either provider's client.
    New archives are stored at cache_dir/owner/model-version.zip; receipts and
    locks live in cache_dir/refs. Older content-addressed caches remain readable.
    """
    if type(offline) is not bool:
        raise ValueError("offline must be a boolean.")
    request, pinned = _request(reference, version)
    root = private_root(cache_dir or Path.home() / ".cache" / "meganorm" / "models")
    refs = private_root(root / "refs")
    receipt_path = refs / (key(*request) + ".json")
    with locked(refs, key(*request)):
        document = read_state(receipt_path)
        entry = None if document is None else _parse(CacheReceipt, document)
        if entry is not None:
            if entry.request != request:
                raise IntegrityError("Cache receipt belongs to another request.")
            if isinstance(pinned, PublishedRelease) and entry.release != pinned:
                raise IntegrityError(
                    "Cached reference differs from the requested release."
                )
            path = _cached_path(root, entry)
            if path.exists() or path.is_symlink():
                _verify(path, entry, limits)
                return FetchedModel(
                    path=path,
                    source=entry.source,
                    bundle_sha256=entry.bundle_sha256,
                    lock_receipt=receipt_path,
                )
        if offline:
            raise TransportError(
                "No complete verified cache entry is available offline."
            )
        if entry is None:
            entry = _resolve(request, pinned, limits)
        path = _archive_path(root, entry)
        private_root(path.parent)
        with locked(refs, key("archive", entry.model_id.casefold(), entry.version)):
            if path.exists() or path.is_symlink():
                _verify(path, entry, limits)
            with TemporaryDirectory(prefix=".download-", dir=path.parent) as temp:
                output = Path(temp) / "ready"
                if isinstance(entry.source, HuggingFaceReference):
                    hub = HuggingFaceTransport(token=False, limits=limits)
                    payload = PayloadReceipt(
                        repo_id=entry.model_id,
                        version=entry.version,
                        bundle_sha256=entry.bundle_sha256,
                        size_bytes=entry.size_bytes,
                        commit=entry.source.commit,
                    )
                    try:
                        downloaded = hub.download_bundle(payload, output_dir=output)
                    except TransportError:
                        if entry.release is None or entry.release.zenodo is None:
                            raise
                        entry = _archive_entry(
                            entry.release.zenodo, request, limits, entry.release
                        )
                        archive = ZenodoTransport(
                            environment=entry.source.environment, limits=limits
                        )
                        downloaded = archive.download_bundle(
                            entry.source,
                            expected_sha256=entry.bundle_sha256,
                            output_dir=output,
                        )
                else:
                    archive = ZenodoTransport(
                        environment=entry.source.environment, limits=limits
                    )
                    downloaded = archive.download_bundle(
                        entry.source,
                        expected_sha256=entry.bundle_sha256,
                        output_dir=output,
                    )
                _verify(downloaded.path, entry, limits)
                _promote(downloaded.path, path, entry, limits)
            write_state(receipt_path, entry.model_dump(mode="json"))
            return FetchedModel(
                path=path,
                source=entry.source,
                bundle_sha256=entry.bundle_sha256,
                lock_receipt=receipt_path,
            )
