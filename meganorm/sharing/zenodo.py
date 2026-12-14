"""Internal public-only Zenodo archival transport.

The documented deposition API has no conditional write or idempotency key.
Callers must serialize writers and durably save operation intent and returned
IDs. After an uncertain publish, use ``reconcile_only=True`` on restart; after
an uncertain initial create, recover its ID before creating anything else.
This transport never certifies completion of a two-provider publication.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from contextlib import contextmanager
from datetime import date
from functools import wraps
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import Field, TypeAdapter, ValidationError

from ._storage import copy_stream, pairs
from .bundle import DEFAULT_LIMITS, staged
from .errors import (
    AuthorizationError,
    IncompletePublicationError,
    IntegrityError,
    ManifestValidationError,
    PrivacyError,
    SharingError,
    TransportError,
    VersionConflictError,
)
from .schema import (
    SCHEMA_VERSION,
    SHA256,
    HuggingFaceReference,
    ModelBundle,
    ModelId,
    PublicationMetadata,
    ReleaseVersion,
    ZenodoReference,
    _StrictModel,
)

JSON_LIMIT = 1024 * 1024
IDENTITY_PREFIX = "MEGaNorm bundle identity: "
# Explicit mappings avoid silently substituting a provider's default license.
LICENSES = {
    "CC-BY-4.0": "cc-by-4.0",
    "CC0-1.0": "cc0-1.0",
    "CC-BY-SA-4.0": "cc-by-sa-4.0",
    "MIT": "mit",
    "Apache-2.0": "apache-2.0",
    "BSD-3-Clause": "bsd-3-clause",
}


class BundleIdentity(_StrictModel):
    """Exact archive identity stored in the approved Zenodo metadata notes."""

    model_id: ModelId
    version: ReleaseVersion
    bundle_sha256: SHA256
    size_bytes: Annotated[int, Field(gt=0)]


class ZenodoDraft(BundleIdentity):
    """Recoverable provider identity, not proof of an upload or publication."""

    reference: ZenodoReference
    deposition_url: str
    bucket_url: str
    publish_url: str
    metadata: PublicationMetadata
    previous: ZenodoReference | None = None
    huggingface: HuggingFaceReference | None = None


class ZenodoRecord(BundleIdentity):
    """Exact public record identity; bytes are checked by download_bundle."""

    reference: ZenodoReference
    record_url: str
    download_url: str
    huggingface: HuggingFaceReference | None = None


class ArchiveVersion(BundleIdentity):
    """An account-owned exact version; no raw provider metadata is retained."""

    reference: ZenodoReference
    concept_id: str
    submitted: bool


class _NotFound(TransportError):
    pass


class _MutationDenied(AuthorizationError):
    """The mutation request itself was denied, so no uncertain write occurred."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _safe(method):
    """Remove sensitive exception context as well as its displayed message."""

    @wraps(method)
    def wrapped(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except ManifestValidationError as exc:
            error = ManifestValidationError(exc.report)
        except SharingError as exc:
            error = type(exc)(str(exc))
        except (
            OSError,
            HTTPException,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
        ):
            error = IntegrityError("Zenodo operation could not be safely completed.")
        raise error

    return wrapped


def _parse(cls, value):
    try:
        return TypeAdapter(cls).validate_python(value)
    except (ValidationError, ValueError, TypeError):
        pass
    raise IntegrityError("Invalid Zenodo identity or metadata.")


def _number(value):
    if isinstance(value, bool) or not re.fullmatch(r"[1-9][0-9]{0,29}", str(value)):
        raise IntegrityError("Invalid Zenodo record identifier.")
    return str(value)


def _identity(value):
    return _parse(
        BundleIdentity, {k: getattr(value, k) for k in BundleIdentity.model_fields}
    )


def _metadata(identity, metadata):
    license_id = LICENSES.get(metadata.license)
    if license_id is None:
        raise IntegrityError("Bundle license has no supported Zenodo mapping.")
    return {
        "upload_type": "other",
        "title": metadata.title,
        "description": metadata.description,
        "creators": [{"name": name} for name in metadata.authors],
        "license": license_id,
        "access_right": "open",
        "version": identity.version,
        "notes": IDENTITY_PREFIX + identity.model_dump_json(),
        "prereserve_doi": True,
    }


def _remote_identity(document):
    metadata = document.get("metadata", {})
    if metadata.get("access_right") != "open":
        raise PrivacyError("Only explicitly open Zenodo records are supported.")
    notes = metadata.get("notes", "")
    if not isinstance(notes, str) or not notes.startswith(IDENTITY_PREFIX):
        raise IntegrityError("Record lacks a MEGaNorm bundle identity.")
    identity = _parse(
        BundleIdentity,
        json.loads(notes[len(IDENTITY_PREFIX) :], object_pairs_hook=pairs),
    )
    if metadata.get("version") != identity.version:
        raise IntegrityError("Record version disagrees with the bundle identity.")
    return identity


def _hub_link(document, identity):
    links = document["metadata"].get("related_identifiers", [])
    if links == []:
        return None
    if not isinstance(links, list) or len(links) != 1 or not isinstance(links[0], dict):
        raise PrivacyError("Only the exact validated model payload may be linked.")
    item = links[0]
    if (
        set(item) - {"identifier", "relation", "scheme", "resource_type"}
        or item.get("relation") != "isIdenticalTo"
        or item.get("scheme", "url") != "url"
        or item.get("resource_type", "other") != "other"
    ):
        raise PrivacyError("Unreviewed related identifiers are present.")
    prefix = f"https://huggingface.co/{identity.model_id}/resolve/"
    suffix = f"/releases/{identity.version}/model.zip"
    url = item.get("identifier")
    if (
        not isinstance(url, str)
        or not url.startswith(prefix)
        or not url.endswith(suffix)
    ):
        raise IntegrityError("Archival linkage does not identify this model version.")
    return _parse(
        HuggingFaceReference,
        dict(repo_id=identity.model_id, commit=url[len(prefix) : -len(suffix)]),
    )


def _check_metadata(document, identity, publication=None):
    """Accept only reviewed depositor fields and narrowly typed service defaults."""
    actual = dict(document["metadata"])
    _hub_link(document, identity)
    actual.pop("related_identifiers", None)
    if "resource_type" in actual:
        resource = actual.pop("resource_type")
        if resource not in ({"type": "other"}, {"type": "other", "title": "Other"}):
            raise IntegrityError("Unexpected public resource type.")
        actual.setdefault("upload_type", "other")
    if isinstance(actual.get("license"), dict):
        license_info = actual["license"]
        if set(license_info) != {"id"}:
            raise PrivacyError("Unreviewed license metadata is present.")
        actual["license"] = license_info["id"]
    creators = actual.get("creators")
    if not isinstance(creators, list) or not creators:
        raise IntegrityError("Invalid creator metadata.")
    cleaned = []
    for creator in creators:
        if not isinstance(creator, dict) or set(creator) - {
            "name",
            "affiliation",
            "orcid",
            "gnd",
        }:
            raise PrivacyError("Unreviewed creator metadata is present.")
        if any(
            value not in (None, "") for key, value in creator.items() if key != "name"
        ):
            raise PrivacyError("Unreviewed creator details are present.")
        cleaned.append({"name": creator.get("name")})
    actual["creators"] = cleaned
    if publication is None:
        reverse = {v: k for k, v in LICENSES.items()}
        publication = _parse(
            PublicationMetadata,
            {
                "title": actual.get("title"),
                "description": actual.get("description"),
                "authors": [c["name"] for c in cleaned],
                "license": reverse.get(actual.get("license")),
            },
        )
    expected = _metadata(identity, publication)
    for key, value in expected.items():
        if key != "prereserve_doi" and actual.get(key) != value:
            raise VersionConflictError(
                "Zenodo publication metadata differs from the bundle."
            )
    extras = set(actual) - set(expected)
    reservation = actual.get("prereserve_doi")
    if reservation is not None and (
        not isinstance(reservation, dict)
        or set(reservation) != {"doi", "recid"}
        or _number(reservation.get("recid")) != _number(document["id"])
        or (document.get("doi") and reservation.get("doi") != document["doi"])
    ):
        raise IntegrityError("Invalid DOI reservation metadata.")
    # These are generated service fields, not arbitrary unreviewed free text.
    if "doi" in extras:
        if actual["doi"] not in (
            None,
            "",
            document.get("doi"),
            actual.get("prereserve_doi", {}).get("doi"),
        ):
            raise IntegrityError("Metadata DOI does not identify this record.")
        extras.remove("doi")
    if "publication_date" in extras:
        value = actual["publication_date"]
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise IntegrityError("Invalid publication date.")
        date.fromisoformat(value)
        extras.remove("publication_date")
    if "imprint_publisher" in extras and actual["imprint_publisher"] == "Zenodo":
        extras.remove("imprint_publisher")
    if "relations" in extras:
        relations = actual["relations"]
        valid = isinstance(relations, dict) and set(relations) == {"version"}
        versions = relations.get("version") if valid else None
        if not isinstance(versions, list) or len(versions) != 1:
            raise IntegrityError("Invalid provider version relations.")
        version = versions[0]
        if (
            not isinstance(version, dict)
            or set(version) - {"index", "is_last", "parent", "count", "last_child"}
            or type(version.get("index")) is not int
            or version["index"] < 0
            or type(version.get("is_last")) is not bool
            or version.get("parent")
            != {"pid_type": "recid", "pid_value": _number(document.get("conceptrecid"))}
        ):
            raise IntegrityError("Invalid provider version relations.")
        if "count" in version and (
            type(version["count"]) is not int or version["count"] <= 0
        ):
            raise IntegrityError("Invalid provider version count.")
        if "last_child" in version:
            child = version["last_child"]
            if not isinstance(child, dict) or child != {
                "pid_type": "recid",
                "pid_value": _number(child.get("pid_value")),
            }:
                raise IntegrityError("Invalid provider version child.")
        extras.remove("relations")
    empty_defaults = {
        "keywords",
        "contributors",
        "related_identifiers",
        "references",
        "communities",
        "grants",
        "subjects",
        "locations",
        "dates",
        "alternate_identifiers",
    }
    for key in extras:
        if key not in empty_defaults or actual[key] != []:
            raise PrivacyError(
                "Unreviewed public metadata is present on the Zenodo record."
            )


class _NetworkReader:
    """Distinguish interrupted HTTP reads from local storage or integrity failures."""

    def __init__(self, response):
        self.response = response
        value = response.headers.get("Content-Length")
        if value is not None and (not isinstance(value, str) or not value.isdecimal()):
            raise IntegrityError("Invalid HTTP content length.")
        self.length = int(value) if value is not None else None
        self.count = 0

    def read(self, size):
        try:
            data = self.response.read(size)
        except (OSError, HTTPException):
            pass
        else:
            self.count += len(data)
            if not data and self.length is not None and self.count < self.length:
                raise TransportError(
                    "Zenodo response ended before its declared content length."
                )
            return data
        raise TransportError("Zenodo response body was interrupted.")


class ZenodoTransport:
    """Public archival operations, isolated to sandbox unless explicitly selected.

    Tokens come from ZENODO_SANDBOX_TOKEN or ZENODO_TOKEN according to the chosen
    environment. Public record reads/downloads are always anonymous. Provider
    links must stay on the exact HTTPS origin; redirects are refused.
    """

    @_safe
    def __init__(self, *, environment="sandbox", token=None, limits=DEFAULT_LIMITS):
        if environment not in ("sandbox", "production"):
            raise IntegrityError("Unknown Zenodo environment.")
        self.environment = environment
        self.origin = (
            "https://sandbox.zenodo.org"
            if environment == "sandbox"
            else "https://zenodo.org"
        )
        self._token = (
            token
            if token is not None
            else os.environ.get(
                "ZENODO_SANDBOX_TOKEN" if environment == "sandbox" else "ZENODO_TOKEN"
            )
        )
        if self._token is not None and (
            not isinstance(self._token, str)
            or not self._token
            or any(ord(c) < 33 or ord(c) > 126 for c in self._token)
        ):
            raise AuthorizationError("Invalid Zenodo credential.")
        self.limits = limits
        self._opener = build_opener(_NoRedirect())
        self._uncertain_publish = set()
        self._uncertain_create = None
        self._uncertain_versions = set()
        self._version_drafts = {}

    def _url(self, value, *, path=None):
        if not isinstance(value, str):
            raise IntegrityError("Missing Zenodo resource link.")
        parts = urlsplit(value)
        if (
            parts.scheme + "://" + parts.netloc != self.origin
            or parts.query
            or parts.fragment
            or parts.username
            or parts.password
            or any(ord(c) < 33 or ord(c) > 126 for c in value)
            or re.search(r"[%\\]", parts.path)
            or ".." in parts.path.split("/")
            or (path is not None and parts.path != path)
        ):
            raise IntegrityError("Unsafe or mismatched Zenodo resource link.")
        return value

    def _reference(self, value):
        ref = _parse(ZenodoReference, value)
        if ref.environment != self.environment:
            raise IntegrityError("Zenodo environment does not match the reference.")
        return ref

    def _open(self, method, url, *, authenticated, data=None, size=None, page=None):
        url = self._url(url)
        if page is not None:
            if (
                method != "GET"
                or url != self.origin + "/api/deposit/depositions"
                or type(page) is not int
                or not 1 <= page <= 1000
            ):
                raise IntegrityError("Invalid archive listing request.")
            url += f"?all_versions=true&page={page}&size=100"
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": "MEGaNorm/0.2.2 (+https://github.com/ML4PNP/MEGaNorm)",
        }
        if authenticated:
            if self._token is None:
                raise AuthorizationError("Zenodo write credentials are required.")
            headers["Authorization"] = "Bearer " + self._token
        if data is not None:
            headers["Content-Type"] = (
                "application/zip" if hasattr(data, "read") else "application/json"
            )
            headers["Content-Length"] = str(size if size is not None else len(data))
        try:
            response = self._opener.open(
                Request(url, data=data, headers=headers, method=method), timeout=60
            )
        except HTTPError as exc:
            status = exc.code
            exc.close()
            error = (
                AuthorizationError("Zenodo denied the operation.")
                if status in (401, 403)
                else (
                    _NotFound("Zenodo resource was not found.")
                    if status == 404
                    else (
                        IntegrityError("Zenodo refused a redirect.")
                        if 300 <= status < 400
                        else TransportError(
                            "Zenodo request failed; verify remote state before retrying."
                        )
                    )
                )
            )
        except (OSError, HTTPException, ValueError, TypeError):
            error = TransportError(
                "Zenodo request outcome is unknown; verify remote state."
            )
        else:
            if 200 <= response.status < 300:
                return response
            response.close()
            error = TransportError("Unexpected Zenodo response status.")
        raise error

    def _request(
        self,
        method,
        url,
        *,
        payload=None,
        stream=None,
        size=None,
        authenticated=True,
        array=False,
        page=None,
    ):
        data = (
            json.dumps(payload, allow_nan=False).encode()
            if payload is not None
            else stream
        )
        if isinstance(data, bytes) and len(data) > JSON_LIMIT:
            raise IntegrityError("Zenodo metadata exceeds the size limit.")
        try:
            with self._open(
                method,
                url,
                authenticated=authenticated,
                data=data,
                size=size,
                **({"page": page} if page is not None else {}),
            ) as response:
                if response.status == 204:
                    return None
                target = io.BytesIO()
                copy_stream(response, target, JSON_LIMIT)
                result = json.loads(
                    target.getvalue(),
                    object_pairs_hook=pairs,
                    parse_constant=lambda _: _parse(dict, None),
                )
                if isinstance(result, list if array else dict):
                    return result
        except (OSError, HTTPException, UnicodeError, json.JSONDecodeError):
            pass
        else:
            raise IntegrityError("Malformed Zenodo response.")
        raise TransportError(
            "Zenodo response was incomplete or invalid; reconcile before retrying."
        )

    def _dep(self, number):
        number = _number(number)
        doc = self._request("GET", self.origin + "/api/deposit/depositions/" + number)
        if (
            _number(doc["id"]) != number
            or _number(doc.get("record_id", doc["id"])) != number
        ):
            raise IntegrityError("Zenodo returned a different deposition.")
        _remote_identity(doc)
        base = "/api/deposit/depositions/" + number
        self._url(doc["links"]["self"], path=base)
        self._url(doc["links"]["publish"], path=base + "/actions/publish")
        bucket = self._url(doc["links"]["bucket"])
        if not re.fullmatch(r"/api/files/[A-Za-z0-9-]+", urlsplit(bucket).path):
            raise IntegrityError("Invalid Zenodo bucket link.")
        if _number(doc.get("conceptrecid")) == number:
            raise IntegrityError(
                "A concept identifier cannot identify an exact version."
            )
        if type(doc.get("submitted")) is not bool or doc.get("state") not in (
            "unsubmitted",
            "inprogress",
            "done",
        ):
            raise IntegrityError("Unsupported Zenodo deposition state.")
        if (
            (doc["state"] == "done" and not doc["submitted"])
            or (doc["state"] == "unsubmitted" and doc["submitted"])
            or not isinstance(doc.get("files"), list)
        ):
            raise IntegrityError("Contradictory deposition state or invalid inventory.")
        return doc

    def _draft(self, doc, identity, metadata, previous=None):
        if _remote_identity(doc) != identity:
            raise VersionConflictError(
                "Zenodo deposition contains a different bundle identity."
            )
        actual = doc["metadata"]
        _check_metadata(doc, identity, metadata)
        reservation = actual.get("prereserve_doi", {})
        number = _number(doc["id"])
        doi = doc.get("doi") if doc.get("submitted") else reservation.get("doi")
        ref = self._reference(
            {"record_id": number, "version_doi": doi, "environment": self.environment}
        )
        if not doc.get("submitted") and _number(reservation.get("recid")) != number:
            raise IntegrityError("Reserved DOI identifies another record.")
        return ZenodoDraft(
            **identity.model_dump(),
            reference=ref,
            deposition_url=doc["links"]["self"],
            bucket_url=doc["links"]["bucket"],
            publish_url=doc["links"]["publish"],
            metadata=metadata,
            previous=previous,
            huggingface=_hub_link(doc, identity),
        )

    def _check(self, draft):
        draft = _parse(ZenodoDraft, draft)
        ref = self._reference(draft.reference)
        doc = self._dep(ref.record_id)
        fresh = self._draft(doc, _identity(draft), draft.metadata, draft.previous)
        if fresh != draft:
            raise IntegrityError("Zenodo draft receipt no longer matches its resource.")
        return doc

    def _file(self, doc, identity, *, public=False):
        files = doc.get("files")
        if not isinstance(files, list):
            raise IntegrityError("Invalid Zenodo file inventory.")
        if files == []:
            return None
        if not isinstance(files, list) or len(files) != 1:
            raise IntegrityError("Zenodo file inventory is not a single model bundle.")
        file = files[0]
        if file.get("key" if public else "filename") != "model.zip":
            raise IntegrityError("Zenodo contains an unapproved file.")
        size = file.get("size" if public else "filesize")
        if isinstance(size, str) and size.isdecimal():
            size = int(size)
        if (
            type(size) is not int
            or size != identity.size_bytes
            or size > self.limits.max_archive_bytes
        ):
            raise IntegrityError("Zenodo bundle size does not match the receipt.")
        url = self._url(file["links"]["self" if public else "download"])
        number = _number(doc["id"])
        content_path = (
            f"/api/records/{number}/files/model.zip/content"
            if public
            else f"/api/records/{number}/draft/files/model.zip/content"
        )
        paths = {content_path}
        if public:
            bucket = file.get("bucket")
            if isinstance(bucket, str) and re.fullmatch(r"[A-Za-z0-9-]+", bucket):
                paths.add(f"/api/files/{bucket}/model.zip")
        else:
            paths.add(urlsplit(self._url(doc["links"]["bucket"])).path + "/model.zip")
        if urlsplit(url).path not in paths:
            raise IntegrityError(
                "File link does not belong to the exact Zenodo resource."
            )
        checksum = file.get("checksum", "")
        if not re.fullmatch(r"(?:md5:)?[a-f0-9]{32}", checksum):
            raise IntegrityError("Unsupported Zenodo file checksum.")
        return url, checksum.removeprefix("md5:"), file

    @contextmanager
    def _verified(self, doc, identity, *, public=False, check_metadata=False):
        entry = self._file(doc, identity, public=public)
        if entry is None:
            raise IntegrityError("Zenodo bundle is missing.")
        url, md5, _ = entry
        with TemporaryDirectory(prefix="meganorm-zenodo-") as temp:
            archive = Path(temp) / "model.zip"
            with (
                self._open(
                    "GET", url, authenticated=not public and not doc["submitted"]
                ) as source,
                archive.open("wb") as target,
            ):
                size, digest = copy_stream(
                    _NetworkReader(source),
                    target,
                    min(identity.size_bytes, self.limits.max_archive_bytes),
                )
            if size != identity.size_bytes or digest != identity.bundle_sha256:
                raise IntegrityError("Zenodo bundle digest or size does not match.")
            with archive.open("rb") as source:
                actual_md5 = hashlib.file_digest(source, "md5").hexdigest()
            if actual_md5 != md5:
                raise IntegrityError("Zenodo file checksum does not match.")
            with staged(archive, self.limits, digest) as (_, manifest, _):
                if (
                    manifest.model_id != identity.model_id
                    or manifest.version != identity.version
                ):
                    raise IntegrityError("Archived manifest identity does not match.")
                if public or check_metadata:
                    _check_metadata(doc, identity, manifest.metadata)
            yield archive

    def _prepare_version(self, number, parent, identity, publication, previous):
        doc = self._dep(number)
        if doc.get("conceptrecid") != parent.get("conceptrecid"):
            raise VersionConflictError("Latest draft is not a version of this archive.")
        if doc["submitted"]:
            return self._draft(doc, identity, publication, previous)
        current = _remote_identity(doc)
        if current != identity:
            prior = _remote_identity(parent)
            if current != prior:
                raise VersionConflictError(
                    "Another release already occupies the new-version draft."
                )
            with self._verified(doc, prior, check_metadata=True):
                pass
            try:
                self._request(
                    "PUT",
                    doc["links"]["self"],
                    payload={"metadata": _metadata(identity, publication)},
                )
            except TransportError:
                pass
            doc = self._dep(number)
        return self._draft(doc, identity, publication, previous)

    @_safe
    def prepare_draft(
        self, path, *, metadata_reviewed=False, draft_id=None, previous=None
    ):
        """Create or recover an explicitly identified draft and its reserved DOI.

        ``previous`` must name the latest published version (never a concept ID).
        On initial-create uncertainty, recover the deposition ID from the account
        before calling again with ``draft_id``; do not start a second create.
        """
        if metadata_reviewed is not True:
            raise PrivacyError(
                "Public metadata must be reviewed before preparing a draft."
            )
        with staged(path, self.limits) as (root, manifest, digest):
            identity = BundleIdentity(
                model_id=manifest.model_id,
                version=manifest.version,
                bundle_sha256=digest,
                size_bytes=(root.parent / "archive.zip").stat().st_size,
            )
            metadata = _metadata(identity, manifest.metadata)
        if previous is not None:
            previous = self._reference(previous)
        if draft_id is not None:
            draft_id = _number(draft_id)
        if previous is not None:
            created_new = False
            parent = self._dep(previous.record_id)
            prior = _remote_identity(parent)
            if (
                not parent["submitted"]
                or parent["state"] != "done"
                or parent.get("doi") != previous.version_doi
            ):
                raise IntegrityError(
                    "Previous version is not the exact published record."
                )
            if prior.model_id != identity.model_id:
                raise VersionConflictError("Previous archive belongs to another model.")
            if prior.version == identity.version:
                if draft_id is not None and draft_id != previous.record_id:
                    raise VersionConflictError(
                        "Exact recovery ID differs from the previous version."
                    )
                return self._draft(parent, identity, manifest.metadata)
            if draft_id is not None:
                if draft_id == previous.record_id:
                    raise VersionConflictError(
                        "An explicit parent ID cannot create a new version."
                    )
                latest = self.origin + "/api/deposit/depositions/" + _number(draft_id)
            else:
                latest = self._url(
                    self._version_drafts.get(
                        previous.record_id, parent["links"]["latest_draft"]
                    )
                )
            if (
                latest == parent["links"]["self"]
                and previous.record_id not in self._uncertain_versions
            ):
                link = self._url(
                    parent["links"].get("newversion"),
                    path=f"/api/deposit/depositions/{previous.record_id}/actions/newversion",
                )
                self._uncertain_versions.add(previous.record_id)
                created_new = True
                try:
                    action = self._request("POST", link)
                except AuthorizationError:
                    self._uncertain_versions.discard(previous.record_id)
                    raise _MutationDenied(
                        "Zenodo denied the new-version request."
                    ) from None
                except TransportError:
                    action = self._dep(previous.record_id)
                if _number(action["id"]) != previous.record_id:
                    raise IntegrityError(
                        "New-version response identifies another parent."
                    )
                latest = self._url(action["links"]["latest_draft"])
            if latest == parent["links"]["self"]:
                raise IncompletePublicationError(
                    "New version outcome is unknown; recover its draft ID before retrying."
                )
            match = re.fullmatch(
                r"/api/deposit/depositions/([1-9][0-9]*)", urlsplit(latest).path
            )
            if match is None:
                raise IntegrityError("Invalid latest-draft link.")
            number = _number(match[1])
            self._version_drafts[previous.record_id] = latest
            try:
                receipt = self._prepare_version(
                    number, parent, identity, manifest.metadata, previous
                )
            except (
                SharingError,
                OSError,
                HTTPException,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                RuntimeError,
            ):
                if not created_new:
                    raise
                receipt = None
            if receipt is None:
                raise IncompletePublicationError(
                    f"New draft {number} requires verification; recover using draft_id and previous."
                )
            self._uncertain_versions.discard(previous.record_id)
            return receipt
        elif draft_id is not None:
            doc = self._dep(draft_id)
        else:
            if self._uncertain_create:
                raise IncompletePublicationError(
                    "Recover the previous create's deposition ID before creating again."
                )
            self._uncertain_create = identity
            try:
                created = self._request(
                    "POST",
                    self.origin + "/api/deposit/depositions",
                    payload={"metadata": metadata},
                )
            except AuthorizationError:
                self._uncertain_create = None
                raise _MutationDenied(
                    "Zenodo denied the draft-creation request."
                ) from None
            except TransportError:
                created = None
            if created is None:
                raise IncompletePublicationError(
                    "Draft creation outcome is unknown; recover its deposition ID before retrying."
                )
            number = _number(created["id"])
            try:
                doc = self._dep(number)
                receipt = self._draft(doc, identity, manifest.metadata)
            except (
                SharingError,
                OSError,
                HTTPException,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                RuntimeError,
            ):
                receipt = None
            if receipt is None:
                raise IncompletePublicationError(
                    f"Draft {number} was created but verification failed; recover using draft_id."
                )
            self._uncertain_create = None
            return receipt
        receipt = self._draft(doc, identity, manifest.metadata, previous)
        if self._uncertain_create == identity:
            self._uncertain_create = None
        if previous is not None:
            self._uncertain_versions.discard(previous.record_id)
        return receipt

    @_safe
    def upload_bundle(self, draft, path):
        """Upload only the validated private snapshot; verify the remote SHA-256."""
        draft = _parse(ZenodoDraft, draft)
        with staged(path, self.limits, draft.bundle_sha256) as (root, manifest, _):
            if (
                manifest.model_id != draft.model_id
                or manifest.version != draft.version
                or manifest.metadata != draft.metadata
            ):
                raise IntegrityError("Bundle does not match the draft receipt.")
            doc = self._check(draft)
            identity = _identity(draft)
            if doc["submitted"]:
                public, record = self._public(draft.reference, draft.metadata)
                if _identity(record) != identity:
                    raise IntegrityError(
                        "Published archive identity differs from the receipt."
                    )
                with self._verified(public, identity, public=True):
                    return draft
            if doc["files"]:
                try:
                    with self._verified(doc, identity):
                        return draft
                except IntegrityError:
                    if draft.previous is None or doc["submitted"]:
                        raise
                # Only the exact inherited parent bundle may be removed from a draft.
                parent = self._dep(self._reference(draft.previous).record_id)
                if (
                    not parent["submitted"]
                    or parent.get("doi") != draft.previous.version_doi
                    or parent.get("conceptrecid") != doc.get("conceptrecid")
                ):
                    raise IntegrityError(
                        "Inherited archive does not match the previous version."
                    )
                prior = _remote_identity(parent)
                if prior.model_id != draft.model_id or prior.version == draft.version:
                    raise VersionConflictError("Inherited archive identity is invalid.")
                with self._verified(doc, prior):
                    pass
                file = doc["files"][0]
                link = self._url(
                    file["links"]["self"],
                    path=f"/api/deposit/depositions/{draft.reference.record_id}/files/{file['id']}",
                )
                try:
                    self._request("DELETE", link)
                except TransportError:
                    pass
                doc = self._check(draft)
                if doc["files"]:
                    raise IncompletePublicationError(
                        "Inherited file removal is unconfirmed; reconcile the draft."
                    )
            if doc["submitted"]:
                raise IntegrityError("Published archive is missing its bundle.")
            archive = root.parent / "archive.zip"
            with archive.open("rb") as source:
                try:
                    self._request(
                        "PUT",
                        draft.bucket_url + "/model.zip",
                        stream=source,
                        size=identity.size_bytes,
                    )
                except TransportError:
                    pass
            doc = self._check(draft)
            if not doc["files"]:
                raise IncompletePublicationError(
                    "Bundle upload outcome is unknown; reconcile the draft."
                )
            with self._verified(doc, identity):
                pass
        return draft

    @_safe
    def publish(self, draft, *, reconcile_only=False):
        """Publish once after verifying metadata and bytes, then read public state.

        A 202 response is not proof of publication. On uncertainty this instance
        refuses another publish POST; after restart, the caller must persist and
        honor ``reconcile_only=True`` until the outcome has been established.
        """
        draft = _parse(ZenodoDraft, draft)
        doc = self._check(draft)
        number = draft.reference.record_id
        if (
            not doc["submitted"]
            and not reconcile_only
            and number not in self._uncertain_publish
        ):
            with self._verified(doc, _identity(draft)):
                pass
            self._uncertain_publish.add(number)
            try:
                self._request("POST", draft.publish_url)
            except AuthorizationError:
                self._uncertain_publish.discard(number)
                raise _MutationDenied(
                    "Zenodo denied the publication request."
                ) from None
            except TransportError:
                pass
            doc = self._check(draft)
        if not doc["submitted"] or doc["state"] != "done":
            raise IncompletePublicationError(
                "Zenodo publication is unconfirmed; reconcile without repeating the publish request."
            )
        try:
            public, record = self._public(draft.reference, draft.metadata)
        except _NotFound:
            record = None
        if record is None:
            raise IncompletePublicationError(
                "Published deposition is not yet readable as a public record."
            )
        if (
            _identity(record) != _identity(draft)
            or record.huggingface != draft.huggingface
        ):
            raise IntegrityError("Published archive identity differs from the draft.")
        with self._verified(public, _identity(draft), public=True):
            pass
        self._uncertain_publish.discard(number)
        return record

    def _public(self, reference, metadata=None):
        ref = self._reference(reference)
        doc = self._request(
            "GET", self.origin + "/api/records/" + ref.record_id, authenticated=False
        )
        if (
            _number(doc["id"]) != ref.record_id
            or doc.get("doi") != ref.version_doi
            or _number(doc.get("conceptrecid")) == ref.record_id
        ):
            raise IntegrityError("Zenodo record is not the requested exact version.")
        if (
            doc.get("status") != "published"
            or doc.get("state") != "done"
            or doc.get("submitted") is not True
        ):
            raise IntegrityError("Zenodo record does not confirm public publication.")
        self._url(doc["links"]["self"], path="/api/records/" + ref.record_id)
        identity = _remote_identity(doc)
        _check_metadata(doc, identity, metadata)
        entry = self._file(doc, identity, public=True)
        if entry is None:
            raise IntegrityError("Published record has no model bundle.")
        landing = self._url(doc["links"]["self_html"])
        if urlsplit(landing).path not in (
            f"/records/{ref.record_id}",
            f"/record/{ref.record_id}",
        ):
            raise IntegrityError("Landing page identifies another Zenodo record.")
        record = ZenodoRecord(
            **identity.model_dump(),
            reference=ref,
            record_url=landing,
            download_url=entry[0],
            huggingface=_hub_link(doc, identity),
        )
        return doc, record

    @_safe
    def get_record(self, reference):
        """Read an exact public version, rejecting concept aliases and restrictions."""
        return self._public(reference)[1]

    @_safe
    def list_model_versions(self, model_id):
        """Inspect all owned deposit versions to prevent historical conflicts."""
        model_id = _parse(ModelId, model_id)
        found, seen = [], set()
        for page in range(1, 1001):
            records = self._request(
                "GET", self.origin + "/api/deposit/depositions", array=True, page=page
            )
            if len(records) > 100:
                raise IntegrityError("Invalid archival version listing.")
            for doc in records:
                number = _number(doc["id"])
                if number in seen:
                    raise IntegrityError(
                        "Archive listing repeats a record; retry a stable listing."
                    )
                seen.add(number)
                notes = doc.get("metadata", {}).get("notes", "")
                if not isinstance(notes, str) or not notes.startswith(IDENTITY_PREFIX):
                    continue
                identity = _remote_identity(doc)
                if identity.model_id != model_id:
                    continue
                if type(doc.get("submitted")) is not bool:
                    raise IntegrityError("Invalid archival version state.")
                doi = doc.get("doi") or doc["metadata"].get("prereserve_doi", {}).get(
                    "doi"
                )
                found.append(
                    ArchiveVersion(
                        **identity.model_dump(),
                        reference=self._reference(
                            dict(
                                environment=self.environment,
                                record_id=number,
                                version_doi=doi,
                            )
                        ),
                        concept_id=_number(doc["conceptrecid"]),
                        submitted=doc["submitted"],
                    )
                )
            if len(records) < 100:
                return found
        raise IntegrityError("Archive listing exceeds the inspection limit.")

    @_safe
    def link_payload(self, draft, receipt):
        """Add only the exact verified payload URL before archival publication."""
        from .huggingface import PayloadReceipt

        draft = _parse(ZenodoDraft, draft)
        receipt = _parse(PayloadReceipt, receipt)
        if (
            receipt.repo_id,
            receipt.version,
            receipt.bundle_sha256,
            receipt.size_bytes,
        ) != (draft.model_id, draft.version, draft.bundle_sha256, draft.size_bytes):
            raise IntegrityError("Payload linkage differs from the archive identity.")
        reference = HuggingFaceReference(repo_id=receipt.repo_id, commit=receipt.commit)
        doc = self._check(draft)
        if draft.huggingface is not None:
            if draft.huggingface != reference:
                raise VersionConflictError(
                    "Archive already links another payload revision."
                )
            return draft
        if doc["submitted"]:
            raise VersionConflictError(
                "Published metadata cannot be changed by this workflow."
            )
        metadata = _metadata(_identity(draft), draft.metadata)
        metadata["related_identifiers"] = [
            {
                "relation": "isIdenticalTo",
                "identifier": f"https://huggingface.co/{receipt.repo_id}/resolve/{receipt.commit}/releases/{receipt.version}/model.zip",
            }
        ]
        try:
            self._request("PUT", draft.deposition_url, payload={"metadata": metadata})
        except TransportError:
            pass
        linked = self._draft(
            self._dep(draft.reference.record_id),
            _identity(draft),
            draft.metadata,
            draft.previous,
        )
        if linked.huggingface != reference:
            raise IncompletePublicationError(
                "Payload linkage is unconfirmed; reconcile before publication."
            )
        return linked

    @_safe
    def download_bundle(self, reference, *, expected_sha256, output_dir):
        """Verify an externally pinned SHA-256 before exposing a local archive."""
        expected = _parse(SHA256, expected_sha256)
        doc, record = self._public(reference)
        if record.bundle_sha256 != expected:
            raise IntegrityError("Record digest differs from the requested bundle.")
        output = Path(output_dir).expanduser()
        if output.exists() or output.is_symlink():
            raise IntegrityError(
                "Download output directory already exists or is a link."
            )
        output = output.resolve()
        with self._verified(doc, _identity(record), public=True) as archive:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.mkdir(mode=0o700)
            try:
                with (
                    archive.open("rb") as src,
                    (output / "model.zip").open("xb") as dst,
                ):
                    copy_stream(src, dst, self.limits.max_archive_bytes)
            except BaseException:
                (output / "model.zip").unlink(missing_ok=True)
                output.rmdir()
                raise
        return ModelBundle(
            path=output / "model.zip",
            model_id=record.model_id,
            version=record.version,
            schema_version=SCHEMA_VERSION,
            bundle_sha256=expected,
        )
