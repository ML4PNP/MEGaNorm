"""Internal Hugging Face transport for validated model bundles.

Only public, ungated model repositories are supported. The publication coordinator
can create a missing repository after bundle validation and metadata review.
Payload commits and release descriptors are separate. The coordinator verifies
any optional Zenodo archive before supplying its reference.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import base64
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from .bundle import (
    DEFAULT_LIMITS,
    BundleLimits,
    copy_stream,
    read_json,
    sanitized,
    staged,
)
from .errors import (
    AuthorizationError,
    IncompletePublicationError,
    IntegrityError,
    PrivacyError,
    SharingError,
    TransportError,
    VersionConflictError,
)
from .schema import (
    SCHEMA_VERSION,
    GitCommit,
    ModelBundle,
    ModelId,
    PublishedRelease,
    ReleaseVersion,
    SHA256,
    ZenodoReference,
    _StrictModel,
)

ENDPOINT = "https://huggingface.co"
DESCRIPTOR_LIMIT = 64 * 1024
PUBLICATION_INTENT = "meganorm-publication.json"


class PublicationIntent(_StrictModel):
    """Conditional repository-wide ownership and durable mutation intent."""

    schema_version: Literal[1] = 1
    operation_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    mutation_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    repo_id: ModelId
    version: ReleaseVersion
    bundle_sha256: SHA256
    environment: Literal["sandbox", "production"] | None
    phase: Literal[
        "reserved",
        "creating",
        "draft",
        "payload",
        "linked",
        "uploaded",
        "publishing",
        "complete",
    ]
    zenodo: ZenodoReference | None = None
    previous: ZenodoReference | None = None
    payload_commit: GitCommit | None = None
    descriptor_commit: GitCommit | None = None
    archives: dict[Literal["sandbox", "production"], ZenodoReference] = Field(
        default_factory=dict, max_length=2
    )

    @model_validator(mode="after")
    def archive_environments(self):
        if any(name != ref.environment for name, ref in self.archives.items()):
            raise ValueError("Archive history belongs to another environment.")
        if any(
            ref is not None and ref.environment != self.environment
            for ref in (self.zenodo, self.previous)
        ):
            raise ValueError("Archive reference differs from the selected destination.")
        if self.environment is None and self.phase not in (
            "reserved",
            "payload",
            "complete",
        ):
            raise ValueError("Hub-only publication cannot enter an archival phase.")
        return self


class _UploadPolicyError(IntegrityError):
    """The worker refused a known incomplete commit before submission."""


class _PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _public_url(newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        target = urlsplit(newurl)
        if redirected is not None and (
            target.hostname != "huggingface.co" or target.port not in (None, 443)
        ):
            redirected.remove_header("Authorization")
            redirected.remove_header("Cookie")
        return redirected


def _public_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise IntegrityError("Unsafe public download redirect.")
    return url


def _open_public(url):
    # A fresh opener has no cookies or SDK token store. urllib does not log
    # signed redirect URLs; only HTTPS targets without URL credentials are used.
    return build_opener(_PublicRedirect()).open(
        Request(_public_url(url), headers={"Accept-Encoding": "identity"}), timeout=60
    )


def _open_hub(url, *, token):
    """Use one-push credentials only at the Hub origin, including redirects."""
    from huggingface_hub.utils import build_hf_headers

    target = urlsplit(_public_url(url))
    if target.hostname != "huggingface.co" or target.port not in (None, 443):
        raise IntegrityError("Credentials may only be sent to the Hub origin.")
    headers = build_hf_headers(token=token, library_name="meganorm")
    headers["Accept-Encoding"] = "identity"
    return build_opener(_PublicRedirect()).open(
        Request(url, headers=headers), timeout=60
    )


class PayloadRecord(_StrictModel):
    """Identity record committed atomically with the version's model archive."""

    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    repo_id: ModelId
    version: ReleaseVersion
    bundle_sha256: SHA256
    size_bytes: Annotated[int, Field(gt=0)]


class PayloadReceipt(PayloadRecord):
    """An exact commit containing verified payload bytes; not a publication receipt."""

    commit: GitCommit


class HubDescriptor(_StrictModel):
    """Coordinator-supplied release identity, without a self-referential commit.

    Structural validity does not establish that the archive exists or is public.
    The publication coordinator verifies any optional archive independently.
    """

    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    repo_id: ModelId
    version: ReleaseVersion
    payload_commit: GitCommit
    bundle_sha256: SHA256
    zenodo: ZenodoReference | None = None


@dataclass(frozen=True)
class DescriptorReceipt:
    """A validated linkage document and the exact commit from which it was read."""

    descriptor: HubDescriptor
    commit: str


def _parse(kind, value):
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    try:
        return TypeAdapter(kind).validate_python(value, strict=True)
    except (ValidationError, TypeError, ValueError):
        pass
    raise IntegrityError("Invalid transport identity, revision, or descriptor.")


def _json(value):
    return json.dumps(
        value.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _paths(version):
    prefix = f"releases/{_parse(ReleaseVersion, version)}/"
    return prefix + "model.zip", prefix + "payload.json", prefix + "release.json"


def _reviewed(value):
    if value is not True:
        raise PrivacyError("Review public model metadata before uploading.")


class HuggingFaceTransport:
    """Internal versioned transport using the optional supported Hub SDK.

    Credentials use the SDK's token argument or its usual local credential store.
    The endpoint is fixed. An explicit token also authenticates verification
    downloads at the Hub origin; off-origin redirects never receive it.
    Repository creation is restricted to publication preparation. Existing
    visibility, gating and published versions are never overwritten.
    """

    def __init__(self, *, token=None, limits=DEFAULT_LIMITS):
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise ImportError(
                "Install the optional client with pip install 'meganorm[sharing]'."
            ) from None
        if not isinstance(limits, BundleLimits):
            raise ValueError("Use BundleLimits for transport budgets.")
        self.limits = limits
        self._token = token
        self._api = HfApi(endpoint=ENDPOINT, token=token, library_name="meganorm")

    @staticmethod
    def _repo(repo_id):
        from huggingface_hub.utils import validate_repo_id

        repo_id = _parse(ModelId, repo_id)
        try:
            validate_repo_id(repo_id)
        except ValueError:
            pass
        else:
            return repo_id
        raise IntegrityError("Invalid Hugging Face model repository identity.")

    @staticmethod
    def _call(method, *args, **kwargs):
        """Never retain provider messages, URLs, response objects or exception context."""
        try:
            return method(*args, **kwargs)
        except SharingError:
            raise
        except Exception as error:
            status = getattr(
                getattr(error, "response", None),
                "status_code",
                getattr(error, "code", None),
            )
            if status in (401, 403, 404):
                failure = AuthorizationError(
                    "Repository access or permission was denied; check local credentials and destination."
                )
            elif status in (409, 412):
                failure = VersionConflictError(
                    "Repository changed concurrently; reconcile the version before retrying."
                )
            else:
                failure = TransportError(
                    "Hugging Face request failed; check connectivity and retry the operation."
                )
        raise failure

    def _head(self, repo_id, revision="main", *, missing_ok=False):
        from huggingface_hub.errors import RepositoryNotFoundError

        missing = object()

        def lookup():
            try:
                return self._api.repo_info(
                    repo_id, revision=revision, repo_type="model", timeout=30
                )
            except RepositoryNotFoundError as error:
                # This SDK exception also covers 401 and has gated subclasses.
                # Only a repository-specific 404 permits a creation attempt.
                if (
                    missing_ok
                    and type(error) is RepositoryNotFoundError
                    and getattr(error.response, "status_code", None) == 404
                ):
                    return missing
                raise

        info = self._call(lookup)
        if info is missing:
            return None
        if (
            getattr(info, "id", None) != repo_id
            or getattr(info, "private", None) is not False
            or getattr(info, "gated", None) is not False
        ):
            raise AuthorizationError(
                "Only the exact requested public, ungated model repository is supported."
            )
        commit = _parse(GitCommit, getattr(info, "sha", None))
        if revision != "main" and revision != commit:
            raise IntegrityError(
                "The provider returned a different revision than requested."
            )
        return commit

    def prepare_repository(self, repo_id, *, create_repo, metadata_reviewed=False):
        """Prepare the validated bundle's exact destination before publication."""
        _reviewed(metadata_reviewed)
        repo_id = self._repo(repo_id)
        if type(create_repo) is not bool:
            raise ValueError("create_repo must be a boolean.")
        head = self._head(repo_id, missing_ok=True)
        if head is None:
            if not create_repo:
                raise AuthorizationError(
                    "Model repository is missing; create a public, ungated repository "
                    "matching the bundle's model_id manually or enable create_repo=True."
                )
            denied = False
            try:
                self._call(
                    self._api.create_repo,
                    repo_id,
                    repo_type="model",
                    private=False,
                    exist_ok=True,
                )
            except AuthorizationError:
                denied = True
            except VersionConflictError:
                # A concurrent creator may have won. Verify its repository below.
                pass
            if denied:
                raise AuthorizationError(
                    "Repository creation was denied; check credentials and permission "
                    "to create a model repository in the destination namespace, or "
                    "create it manually and grant write access."
                )
            head = self._head(repo_id)
        self._call(self._api.auth_check, repo_id, repo_type="model", write=True)
        return head

    def preflight(self, repo_id, *, write=False):
        """Check repository visibility and, when requested, server-side write access.

        This read-only operation returns the current main commit. Authorization
        is enforced again by the provider when committing; it is not inferred
        from the namespace name or a broad token role.
        """
        repo_id = self._repo(repo_id)
        if type(write) is not bool:
            raise ValueError("write must be a boolean.")
        head = self._head(repo_id)
        if write:
            self._call(self._api.auth_check, repo_id, repo_type="model", write=True)
        return head

    def _inventory(self, repo_id, version, commit):
        paths = _paths(version)
        entries = self._call(
            self._api.get_paths_info,
            repo_id,
            list(paths),
            revision=commit,
            repo_type="model",
        )
        result = {}
        for entry in entries:
            name, size = getattr(entry, "path", None), getattr(entry, "size", None)
            limit = (
                self.limits.max_archive_bytes
                if name == paths[0]
                else min(DESCRIPTOR_LIMIT, self.limits.max_json_bytes)
            )
            if (
                name not in paths
                or name in result
                or type(size) is not int
                or not 0 < size <= limit
            ):
                raise IntegrityError("Remote inventory or file size is invalid.")
            result[name] = size
        return result

    def _fetch(self, repo_id, name, commit, size, work):
        """Stream an exact commit, bounding bytes and scoping any explicit token."""
        from huggingface_hub import hf_hub_url

        url = hf_hub_url(
            repo_id, name, revision=commit, repo_type="model", endpoint=ENDPOINT
        )
        target = work / Path(name).name
        open_stream = (
            (lambda: _open_hub(url, token=self._token))
            if isinstance(self._token, str)
            else (lambda: _open_public(url))
        )
        try:
            with (
                sanitized(),
                self._call(open_stream) as src,
                target.open("xb") as dst,
            ):
                if src.headers.get("Content-Encoding", "identity") != "identity":
                    raise IntegrityError("Encoded download responses are unsupported.")
                actual, _ = self._call(copy_stream, src, dst, size)
                if actual != size:
                    raise IntegrityError(
                        "Downloaded size does not match the inventory."
                    )
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target

    @contextmanager
    def _payload(self, repo_id, version, commit, expected=None):
        archive_name, record_name, descriptor_name = _paths(version)
        entries = self._inventory(repo_id, version, commit)
        if (
            archive_name not in entries
            and record_name not in entries
            and descriptor_name not in entries
        ):
            yield None
            return
        if archive_name not in entries or record_name not in entries:
            raise IntegrityError("Remote version contains an incomplete payload.")
        with sanitized(), TemporaryDirectory(prefix="meganorm-hf-read-") as temp:
            work = Path(temp)
            path = self._fetch(repo_id, record_name, commit, entries[record_name], work)
            record = _parse(PayloadRecord, read_json(path, DESCRIPTOR_LIMIT))
            if (
                record.repo_id != repo_id
                or record.version != version
                or record.size_bytes != entries[archive_name]
            ):
                raise IntegrityError("Remote payload identity or size does not match.")
            if expected is not None and record != expected:
                raise VersionConflictError(
                    "This model version already contains different content."
                )
            archive = self._fetch(
                repo_id, archive_name, commit, entries[archive_name], work
            )
            with staged(archive, self.limits, record.bundle_sha256) as (
                root,
                manifest,
                digest,
            ):
                if manifest.model_id != repo_id or manifest.version != version:
                    raise IntegrityError(
                        "Bundle identity does not match the remote version."
                    )
                # staged owns this private, validated snapshot for the context's lifetime.
                yield record, root.parent / "archive.zip"

    def _payload_receipt(self, repo_id, version, commit, expected):
        with self._payload(repo_id, version, commit, expected) as payload:
            if payload is None:
                return None
            record, _ = payload
            return PayloadReceipt(**record.model_dump(), commit=commit)

    def _create_commit(self, repo_id, operations, **options):
        """Run the SDK's global transfer machinery in a private interpreter."""
        files = []
        for operation in operations:
            item = {"path": operation.path_in_repo}
            if isinstance(operation.path_or_fileobj, (str, Path)):
                item["local_path"] = str(operation.path_or_fileobj)
            else:
                with operation.as_file() as stream:
                    item["data"] = base64.b64encode(stream.read()).decode("ascii")
            files.append(item)
        payload = dict(
            repo_id=repo_id,
            token=self._token,
            parent_commit=options["parent_commit"],
            files=files,
        )
        result = self._call(
            subprocess.run,
            [sys.executable, str(Path(__file__).with_name("_hf_upload.py"))],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=600,
        )
        with sanitized():
            answer = json.loads(result.stdout) if result.returncode == 0 else {}
        kind = answer.get("error")
        if kind == "ignored":
            raise _UploadPolicyError(
                "Repository ignore rules exclude a required release file; adjust them before retrying."
            )
        if kind == "authorization":
            raise AuthorizationError("Repository access or permission was denied.")
        if kind == "conflict":
            raise VersionConflictError(
                "Repository changed concurrently; retry explicitly."
            )
        if kind or not answer.get("oid"):
            raise TransportError("Upload request failed; reconcile before retrying.")
        return SimpleNamespace(oid=answer["oid"])

    def _commit(self, repo_id, head, operations, reconcile):
        """One conditional mutation, followed by verification or status reconciliation."""
        failure = None
        try:
            info = self._create_commit(
                repo_id,
                operations,
                commit_message="Store validated MEGaNorm model-sharing artifact",
                repo_type="model",
                revision="main",
                parent_commit=head,
                create_pr=False,
                num_threads=1,
            )
            commit = _parse(GitCommit, getattr(info, "oid", None))
        except _UploadPolicyError:
            raise
        except (TransportError, VersionConflictError, IntegrityError) as error:
            failure = type(error)
        if failure is not None:
            try:
                commit = self.preflight(repo_id)
            except TransportError:
                commit = None
            if commit is None:
                raise IncompletePublicationError(
                    "Commit outcome is unknown; rerun to reconcile before any new write."
                )
        try:
            result = reconcile(commit)
        except TransportError:
            result = None
        if result is not None:
            return result
        if failure is VersionConflictError:
            raise VersionConflictError(
                "Repository changed concurrently; rerun after checking the version."
            )
        raise IncompletePublicationError(
            "Commit could not be verified; rerun to reconcile before any new write."
        )

    def upload_bundle(self, path, *, repo_id, version, metadata_reviewed=False):
        """Upload one fully validated snapshot, or verify an identical existing version.

        The receipt's commit identifies verified bytes at an exact snapshot. An
        idempotent retry can return a newer commit containing those same bytes.
        """
        from huggingface_hub import CommitOperationAdd

        _reviewed(metadata_reviewed)
        repo_id, version = self._repo(repo_id), _parse(ReleaseVersion, version)
        with staged(path, self.limits) as (root, manifest, digest):
            if manifest.model_id != repo_id or manifest.version != version:
                raise IntegrityError(
                    "Destination and version must match the validated bundle."
                )
            archive = root.parent / "archive.zip"
            record = PayloadRecord(
                repo_id=repo_id,
                version=version,
                bundle_sha256=digest,
                size_bytes=archive.stat().st_size,
            )
            head = self.preflight(repo_id, write=True)
            reconcile = lambda commit: self._payload_receipt(
                repo_id, version, commit, record
            )
            existing = reconcile(head)
            if existing is not None:
                return existing
            archive_name, record_name, _ = _paths(version)
            operations = [
                CommitOperationAdd(path_in_repo=archive_name, path_or_fileobj=archive),
                CommitOperationAdd(
                    path_in_repo=record_name, path_or_fileobj=_json(record)
                ),
            ]
            return self._commit(repo_id, head, operations, reconcile)

    @staticmethod
    def _output_path(output_dir):
        try:
            output = Path(output_dir).expanduser()
            occupied = output.is_symlink() or output.exists()
            resolved = output.resolve() if not occupied else None
        except (OSError, ValueError, TypeError, RuntimeError):
            pass
        else:
            if occupied:
                raise FileExistsError(
                    "Download output directory already exists or is a link."
                )
            return resolved
        # Raise outside the handler; suppressed display alone retains __context__.
        raise IntegrityError("Download output directory could not be safely resolved.")

    @staticmethod
    def _save_download(archive, output, limit):
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.mkdir(mode=0o700)
            try:
                with (
                    archive.open("rb") as src,
                    (output / "model.zip").open("xb") as dst,
                ):
                    copy_stream(src, dst, limit)
            except BaseException:
                (output / "model.zip").unlink(missing_ok=True)
                output.rmdir()
                raise
        except (OSError, ValueError, TypeError, RuntimeError):
            pass
        else:
            return
        raise IntegrityError(
            "Downloaded bundle could not be safely written to the output directory."
        )

    def download_bundle(self, receipt, *, output_dir):
        """Download and validate the exact receipt commit into a new local directory."""
        receipt = _parse(PayloadReceipt, receipt)
        repo_id = self._repo(receipt.repo_id)
        output = self._output_path(output_dir)
        self._head(repo_id, receipt.commit)
        expected = _parse(PayloadRecord, receipt.model_dump(exclude={"commit"}))
        with self._payload(
            repo_id, receipt.version, receipt.commit, expected
        ) as payload:
            if payload is None:
                raise IntegrityError("The pinned commit does not contain the payload.")
            _, archive = payload
            self._save_download(archive, output, self.limits.max_archive_bytes)
        return ModelBundle(
            path=output / "model.zip",
            model_id=repo_id,
            version=receipt.version,
            schema_version=SCHEMA_VERSION,
            bundle_sha256=receipt.bundle_sha256,
        )

    def _descriptor_at(self, repo_id, version, commit):
        _, _, name = _paths(version)
        entries = self._inventory(repo_id, version, commit)
        if name not in entries:
            return None
        with sanitized(), TemporaryDirectory(prefix="meganorm-hf-descriptor-") as temp:
            path = self._fetch(repo_id, name, commit, entries[name], Path(temp))
            descriptor = _parse(HubDescriptor, read_json(path, DESCRIPTOR_LIMIT))
        if descriptor.repo_id != repo_id or descriptor.version != version:
            raise IntegrityError(
                "Descriptor identity does not match its repository version."
            )
        self._verify_linkage(descriptor, commit)
        return DescriptorReceipt(descriptor, commit)

    def _verify_linkage(self, descriptor, current):
        self._head(descriptor.repo_id, descriptor.payload_commit)
        with self._payload(
            descriptor.repo_id, descriptor.version, descriptor.payload_commit
        ) as payload:
            if payload is None or payload[0].bundle_sha256 != descriptor.bundle_sha256:
                raise IntegrityError("Descriptor does not identify the pinned payload.")
            expected = payload[0]
        with self._payload(
            descriptor.repo_id, descriptor.version, current, expected
        ) as payload:
            if payload is None:
                raise IntegrityError(
                    "Current version no longer contains the referenced payload."
                )

    def read_descriptor(self, repo_id, version, *, revision=None):
        """Resolve main once or read an exact commit; return None when no linkage exists."""
        repo_id, version = self._repo(repo_id), _parse(ReleaseVersion, version)
        revision = "main" if revision is None else _parse(GitCommit, revision)
        commit = self._head(repo_id, revision)
        return self._descriptor_at(repo_id, version, commit)

    def write_descriptor(self, descriptor, *, metadata_reviewed=False):
        """Store an immutable release descriptor after checking its payload.

        The caller must establish optional Zenodo publication independently. This transport
        validates only the linkage structure and the referenced Hugging Face bytes.
        """
        from huggingface_hub import CommitOperationAdd

        _reviewed(metadata_reviewed)
        descriptor = _parse(HubDescriptor, descriptor)
        repo_id = self._repo(descriptor.repo_id)
        head = self.preflight(repo_id, write=True)
        self._verify_linkage(descriptor, head)

        def reconcile(commit):
            existing = self._descriptor_at(repo_id, descriptor.version, commit)
            if existing is not None and existing.descriptor != descriptor:
                raise VersionConflictError(
                    "This version already has different archival linkage."
                )
            return existing

        existing = reconcile(head)
        if existing is not None:
            return existing
        name = _paths(descriptor.version)[2]
        return self._commit(
            repo_id,
            head,
            [CommitOperationAdd(path_in_repo=name, path_or_fileobj=_json(descriptor))],
            reconcile,
        )

    def _intent_at(self, repo_id, commit):
        entries = self._call(
            self._api.get_paths_info,
            repo_id,
            [PUBLICATION_INTENT],
            revision=commit,
            repo_type="model",
        )
        if not entries:
            return None
        if (
            len(entries) != 1
            or entries[0].path != PUBLICATION_INTENT
            or type(entries[0].size) is not int
            or not 0 < entries[0].size <= DESCRIPTOR_LIMIT
        ):
            raise IntegrityError("Invalid publication intent inventory.")
        with TemporaryDirectory(prefix="meganorm-intent-") as temp:
            path = self._fetch(
                repo_id, PUBLICATION_INTENT, commit, entries[0].size, Path(temp)
            )
            intent = _parse(PublicationIntent, read_json(path, DESCRIPTOR_LIMIT))
        if intent.repo_id != repo_id:
            raise IntegrityError("Publication intent belongs to another repository.")
        return intent

    def _completion_at(self, repo_id, version, commit):
        name = f"releases/{version}/receipt.json"
        entries = self._call(
            self._api.get_paths_info,
            repo_id,
            [name],
            revision=commit,
            repo_type="model",
        )
        if not entries:
            return None
        if (
            len(entries) != 1
            or entries[0].path != name
            or type(entries[0].size) is not int
            or not 0 < entries[0].size <= DESCRIPTOR_LIMIT
        ):
            raise IntegrityError("Invalid completion receipt inventory.")
        with TemporaryDirectory(prefix="meganorm-completion-") as temp:
            path = self._fetch(repo_id, name, commit, entries[0].size, Path(temp))
            release = _parse(PublishedRelease, read_json(path, DESCRIPTOR_LIMIT))
        if (release.model_id, release.version) != (repo_id, version):
            raise IntegrityError("Completion receipt belongs to another model version.")
        return release

    def read_completion(self, repo_id, version):
        """Read the immutable exact release pin; provider bytes need verification."""
        repo_id, version = self._repo(repo_id), _parse(ReleaseVersion, version)
        return self._completion_at(repo_id, version, self.preflight(repo_id))

    def write_completion(self, release):
        """Persist a verified descriptor pin without a self-referential commit."""
        from huggingface_hub import CommitOperationAdd

        release = _parse(PublishedRelease, release)
        head = self.preflight(release.model_id, write=True)
        expected = HubDescriptor(
            repo_id=release.model_id,
            version=release.version,
            payload_commit=release.huggingface.commit,
            bundle_sha256=release.bundle_sha256,
            zenodo=release.zenodo,
        )
        actual = self.read_descriptor(
            release.model_id, release.version, revision=release.descriptor_commit
        )
        if actual is None or actual.descriptor != expected:
            raise IntegrityError(
                "Completion receipt does not pin the verified descriptor."
            )

        def reconcile(commit):
            existing = self._completion_at(release.model_id, release.version, commit)
            if existing is not None and existing != release:
                raise VersionConflictError(
                    "This version already has a different completed receipt."
                )
            return existing

        existing = reconcile(head)
        if existing is not None:
            return existing
        return self._commit(
            release.model_id,
            head,
            [
                CommitOperationAdd(
                    path_in_repo=f"releases/{release.version}/receipt.json",
                    path_or_fileobj=_json(release),
                )
            ],
            reconcile,
        )

    def read_publication_intent(self, repo_id):
        """Read the durable writer state; an unfinished owner never expires."""
        repo_id = self._repo(repo_id)
        return self._intent_at(repo_id, self.preflight(repo_id))

    def write_publication_intent(self, intent, *, expected):
        """Conditionally replace exactly the observed intent, including its nonce."""
        from huggingface_hub import CommitOperationAdd

        intent = _parse(PublicationIntent, intent)
        expected = None if expected is None else _parse(PublicationIntent, expected)
        head = self.preflight(intent.repo_id, write=True)
        current = self._intent_at(intent.repo_id, head)
        if current == intent:
            return current
        if current != expected:
            raise VersionConflictError(
                "Another publisher changed the operation; reconcile before retrying."
            )

        def reconcile(commit):
            actual = self._intent_at(intent.repo_id, commit)
            return actual if actual == intent else None

        return self._commit(
            intent.repo_id,
            head,
            [
                CommitOperationAdd(
                    path_in_repo=PUBLICATION_INTENT, path_or_fileobj=_json(intent)
                )
            ],
            reconcile,
        )
