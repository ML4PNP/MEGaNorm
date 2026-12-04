"""Real bundle bytes through a simulated Zenodo HTTP boundary."""

import copy
import hashlib
import io
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit

import pytest

from meganorm.sharing.errors import (
    AuthorizationError,
    IncompletePublicationError,
    IntegrityError,
    PrivacyError,
    ManifestValidationError,
    TransportError,
    VersionConflictError,
)
from .conftest import data

ORIGIN = "https://sandbox.zenodo.org"
TOKEN = "PRIVATE_ZENODO_TOKEN"


class Response(io.BytesIO):
    def __init__(self, value, status=200):
        super().__init__(
            value if isinstance(value, bytes) else json.dumps(value).encode()
        )
        self.status = status
        self.headers = {}


class ZenodoService:
    """Replace only opener.open; use real requests, streams and persisted bytes."""

    def __init__(self):
        self.deposits = {}
        self.bytes = {}
        self.calls = []
        self.fail = None
        self.after = None
        self.mutate = None
        self.pending = False

    def new(self, metadata, concept=None, files=None):
        if concept is None:
            concept = str(100 + 1000 * len(self.deposits))
        number = str(101 + len(self.deposits))
        base = ORIGIN + "/api/deposit/depositions/" + number
        metadata = copy.deepcopy(metadata)
        metadata["prereserve_doi"] = {
            "doi": "10.5072/zenodo." + number,
            "recid": int(number),
        }
        record = {
            "id": int(number),
            "record_id": int(number),
            "conceptrecid": concept,
            "created": "2026-11-29T10:00:00Z",
            "modified": "2026-11-29T10:00:00Z",
            "owner": 1,
            "state": "unsubmitted",
            "submitted": False,
            "title": metadata["title"],
            "metadata": metadata,
            "files": [],
            "links": {
                "self": base,
                "bucket": ORIGIN + "/api/files/bucket-" + number,
                "publish": base + "/actions/publish",
                "newversion": base + "/actions/newversion",
                "latest_draft": base,
            },
        }
        self.deposits[number] = record
        if files is not None:
            self.put_file(number, files)
        return record

    def put_file(self, number, content):
        self.bytes[number] = content
        self.deposits[number]["files"] = [
            {
                "filename": "model.zip",
                "id": "file-" + number,
                "filesize": len(content),
                "checksum": hashlib.md5(content).hexdigest(),
                "links": {
                    "self": ORIGIN
                    + f"/api/deposit/depositions/{number}/files/file-{number}",
                    "download": ORIGIN + f"/api/files/bucket-{number}/model.zip",
                },
            }
        ]

    def public(self, number):
        dep = copy.deepcopy(self.deposits[number])
        if not dep["submitted"]:
            self.error(404)
        return {
            "id": int(number),
            "conceptrecid": dep["conceptrecid"],
            "doi": dep["doi"],
            "status": "published",
            "state": "done",
            "submitted": True,
            "metadata": dep["metadata"],
            "links": {
                "self": ORIGIN + "/api/records/" + number,
                "self_html": ORIGIN + "/records/" + number,
            },
            "files": [
                {
                    "key": "model.zip",
                    "size": len(self.bytes[number]),
                    "bucket": "bucket-" + number,
                    "checksum": "md5:" + hashlib.md5(self.bytes[number]).hexdigest(),
                    "links": {"self": ORIGIN + f"/api/files/bucket-{number}/model.zip"},
                }
            ],
        }

    def error(self, status):
        raise HTTPError(
            ORIGIN + "/PRIVATE_PATH", status, TOKEN, {}, io.BytesIO(TOKEN.encode())
        )

    def open(self, request, *, timeout):
        method, path = request.method, urlsplit(request.full_url).path
        assert urlsplit(request.full_url).netloc == "sandbox.zenodo.org"
        assert not urlsplit(request.full_url).query
        auth = request.get_header("Authorization")
        private_file = (
            path.startswith("/api/files/")
            and not self.deposits[path.split("bucket-")[1].split("/")[0]]["submitted"]
        )
        if path.startswith("/api/deposit") or method != "GET" or private_file:
            assert auth == "Bearer " + TOKEN
        else:
            assert auth is None
        self.calls.append((method, path))
        if self.fail:
            self.error(self.fail)
        if self.mutate:
            callback, self.mutate = self.mutate, None
            callback(request)
        body = request.data
        result, status = None, 200
        if method == "POST" and path == "/api/deposit/depositions":
            result, status = self.new(json.loads(body)["metadata"]), 201
        elif path.startswith("/api/records/"):
            result = self.public(path.rsplit("/", 1)[1])
        elif path.startswith("/api/files/"):
            number = path.split("bucket-")[1].split("/")[0]
            if method == "PUT":
                content = body.read()
                assert int(request.get_header("Content-length")) == len(content)
                self.put_file(number, content)
                result = {
                    "key": "model.zip",
                    "size": len(content),
                    "checksum": "md5:" + hashlib.md5(content).hexdigest(),
                    "links": {"self": request.full_url},
                }
            else:
                result = self.bytes[number]
        else:
            number = path.split("/depositions/")[1].split("/")[0]
            result = self.deposits[number]
            if method == "PUT":
                reserved = result["metadata"]["prereserve_doi"]
                result["metadata"] = json.loads(body)["metadata"]
                result["metadata"]["prereserve_doi"] = reserved
            elif method == "DELETE":
                assert not result["submitted"]
                result["files"] = []
                self.bytes.pop(number, None)
                result, status = b"", 204
            elif method == "POST" and path.endswith("/newversion"):
                assert result["submitted"]
                draft = self.new(
                    result["metadata"], result["conceptrecid"], self.bytes[number]
                )
                result["links"]["latest_draft"] = draft["links"]["self"]
                status = 201  # API returns the parent, not the new draft.
            elif method == "POST" and path.endswith("/publish"):
                if not self.pending:
                    result["submitted"] = True
                    result["state"] = "done"
                    result["doi"] = result["metadata"]["prereserve_doi"]["doi"]
                    result["record_url"] = ORIGIN + "/records/" + number
                status = 202
        if self.after:
            callback = self.after
            callback(method, path)
        return Response(result, status)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    from pcntoolkit import BLR, NormativeModel

    model = NormativeModel(
        BLR(),
        save_dir=str(tmp_path_factory.mktemp("zenodo-native")),
        savemodel=False,
        saveresults=False,
        saveplots=False,
        evaluate_model=False,
    )
    model.fit(data())
    return model


@pytest.fixture
def bundles(native, manifest, tmp_path):
    from tests.sharing.test_bundle import export_model

    manifest.pop("files")

    def make(version="1.0.0", description="Test fixture.", license="CC-BY-4.0"):
        doc = copy.deepcopy(manifest)
        doc["version"] = version
        doc["metadata"].update(description=description, license=license)
        return export_model(
            native,
            metadata=doc,
            output_dir=tmp_path / f"bundle-{len(list(tmp_path.iterdir()))}",
            metadata_reviewed=True,
        )

    return make


@pytest.fixture
def service(monkeypatch):
    from meganorm.sharing import zenodo

    remote = ZenodoService()
    monkeypatch.setattr(zenodo, "build_opener", lambda *args: remote)
    return remote


@pytest.fixture
def transport(service):
    from meganorm.sharing.zenodo import ZenodoTransport

    return ZenodoTransport(token=TOKEN)


def prepare(transport, bundle, **kwargs):
    return transport.prepare_draft(bundle.path, metadata_reviewed=True, **kwargs)


def published(transport, bundle):
    draft = prepare(transport, bundle)
    transport.upload_bundle(draft, bundle.path)
    return draft, transport.publish(draft)


def writes(service):
    return [c for c in service.calls if c[0] != "GET"]


def test_first_version_reserves_doi_and_downloads_exact_bytes(
    transport, service, bundles, tmp_path
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    assert draft.reference.record_id == "101"
    assert draft.reference.version_doi == "10.5072/zenodo.101"
    metadata = service.deposits["101"]["metadata"]
    assert metadata["license"] == "cc-by-4.0"
    assert metadata["access_right"] == "open"
    assert metadata["creators"] == [{"name": "Example Researcher"}]
    transport.upload_bundle(draft, bundle.path)
    record = transport.publish(draft)
    fetched = transport.download_bundle(
        record.reference,
        expected_sha256=bundle.bundle_sha256,
        output_dir=tmp_path / "download",
    )
    assert fetched.path.read_bytes() == bundle.path.read_bytes()
    assert record.record_url == ORIGIN + "/records/101"
    assert all(
        "PRIVATE_train" not in str(d) and TOKEN not in str(d)
        for d in service.deposits.values()
    )


def test_second_version_follows_latest_draft_and_preserves_previous(
    transport, service, bundles
):
    first = bundles()
    _, record = published(transport, first)
    old = copy.deepcopy(service.deposits["101"])
    second = bundles("2.0.0")
    draft = prepare(transport, second, previous=record.reference)
    assert draft.reference.record_id == "102"
    transport.upload_bundle(draft, second.path)
    result = transport.publish(draft)
    assert result.reference.version_doi == "10.5072/zenodo.102"
    assert service.bytes["101"] == first.path.read_bytes()
    assert service.bytes["102"] == second.path.read_bytes()
    assert service.deposits["101"]["metadata"] == old["metadata"]


def test_explicit_draft_retry_is_nonmutating_and_conflicts_fail(
    transport, service, bundles
):
    bundle = bundles()
    draft, record = published(transport, bundle)
    count = len(writes(service))
    again = prepare(transport, bundle, draft_id="101")
    transport.upload_bundle(again, bundle.path)
    assert transport.publish(again).reference == record.reference
    assert len(writes(service)) == count
    with pytest.raises(VersionConflictError):
        prepare(transport, bundles(description="Different payload"), draft_id="101")
    assert len(writes(service)) == count


@pytest.mark.parametrize("access", ["restricted", "closed", "embargoed", None])
def test_restricted_draft_never_changed_to_public(transport, service, bundles, access):
    bundle = bundles()
    draft = prepare(transport, bundle)
    service.deposits["101"]["metadata"]["access_right"] = access
    count = len(writes(service))
    with pytest.raises(PrivacyError):
        prepare(transport, bundle, draft_id="101")
    with pytest.raises(PrivacyError):
        transport.upload_bundle(draft, bundle.path)
    with pytest.raises(PrivacyError):
        transport.publish(draft)
    assert len(writes(service)) == count


@pytest.mark.parametrize("status", [401, 403])
def test_service_denial_is_authoritative_and_redacted(
    transport, service, bundles, status
):
    service.fail = status
    with pytest.raises(AuthorizationError) as error:
        prepare(transport, bundles())
    assert TOKEN not in str(error.value)
    assert error.value.__context__ is None


def test_review_and_license_required_before_any_mutation(transport, service, bundles):
    with pytest.raises(PrivacyError):
        transport.prepare_draft(bundles().path)
    with pytest.raises(IntegrityError):
        prepare(transport, bundles(license="Unrecognized license"))
    assert writes(service) == []


@pytest.mark.parametrize(
    "field, url",
    [
        ("bucket", "https://zenodo.org/api/files/other"),
        ("publish", "https://attacker.invalid/steal"),
        (
            "self",
            "https://sandbox.zenodo.org@attacker.invalid/api/deposit/depositions/101",
        ),
        ("bucket", "http://sandbox.zenodo.org/api/files/other"),
        ("self", ORIGIN + "/api/deposit/depositions/101?access_token=secret"),
    ],
)
def test_unsafe_provider_links_never_receive_credentials(
    transport, service, bundles, field, url
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    service.deposits["101"]["links"][field] = url
    count = len(writes(service))
    with pytest.raises(IntegrityError):
        transport.upload_bundle(draft, bundle.path)
    assert len(writes(service)) == count


def test_extra_files_block_upload_and_publication(transport, service, bundles):
    bundle = bundles()
    draft = prepare(transport, bundle)
    service.deposits["101"]["files"] = [
        {"filename": "participants.csv", "filesize": 10}
    ]
    count = len(writes(service))
    with pytest.raises(IntegrityError):
        transport.upload_bundle(draft, bundle.path)
    with pytest.raises(IntegrityError):
        transport.publish(draft)
    assert len(writes(service)) == count


@pytest.mark.parametrize("operation", ["upload", "publish", "newversion"])
def test_lost_mutation_response_is_reconciled_without_duplicate(
    transport, service, bundles, operation
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    if operation != "upload":
        transport.upload_bundle(draft, bundle.path)
    if operation == "newversion":
        record = transport.publish(draft)

    def lose(method, path):
        matches = (
            operation == "upload" and method == "PUT" and "/api/files/" in path
        ) or path.endswith("/" + operation)
        if matches:
            service.after = None
            raise TimeoutError(TOKEN)

    service.after = lose
    before = len(writes(service))
    if operation == "upload":
        transport.upload_bundle(draft, bundle.path)
        assert len(writes(service)) == before + 1
    elif operation == "publish":
        result = transport.publish(draft)
        assert result.reference.record_id == "101"
        assert len(writes(service)) == before + 1
    else:
        new = prepare(transport, bundles("2.0.0"), previous=record.reference)
        assert new.reference.record_id == "102"
        assert len(service.deposits) == 2
        assert (
            sum(p.endswith("/newversion") and m == "POST" for m, p in service.calls)
            == 1
        )


def test_pending_publication_is_read_only_on_retry(transport, service, bundles):
    bundle = bundles()
    draft = prepare(transport, bundle)
    transport.upload_bundle(draft, bundle.path)
    service.pending = True
    with pytest.raises(IncompletePublicationError):
        transport.publish(draft)
    with pytest.raises(IncompletePublicationError):
        transport.publish(draft)
    with pytest.raises(IncompletePublicationError):
        transport.publish(draft, reconcile_only=True)
    assert sum(m == "POST" and p.endswith("/publish") for m, p in service.calls) == 1


def test_lost_first_create_requests_manual_id_recovery_without_retry(
    transport, service, bundles
):
    def lose(method, path):
        if method == "POST":
            raise TimeoutError(TOKEN)

    service.after = lose
    bundle = bundles()
    with pytest.raises(IncompletePublicationError) as error:
        prepare(transport, bundle)
    assert error.value.__context__ is None
    assert len(service.deposits) == 1
    service.after = None
    assert prepare(transport, bundle, draft_id="101").reference.record_id == "101"


def test_corrupt_download_cannot_replace_output(transport, service, bundles, tmp_path):
    bundle = bundles()
    _, record = published(transport, bundle)
    service.bytes["101"] = b"bad" * 100
    output = tmp_path / "download"
    with pytest.raises(IntegrityError):
        transport.download_bundle(
            record.reference, expected_sha256=bundle.bundle_sha256, output_dir=output
        )
    assert not output.exists()


def test_wrong_doi_and_concept_alias_rejected(transport, service, bundles):
    _, record = published(transport, bundles())
    service.deposits["101"]["doi"] = "10.5072/zenodo.100"
    with pytest.raises(IntegrityError):
        transport.get_record(record.reference)


def test_credentials_are_environment_specific(monkeypatch):
    from meganorm.sharing.zenodo import ZenodoTransport

    monkeypatch.setenv("ZENODO_TOKEN", TOKEN)
    monkeypatch.delenv("ZENODO_SANDBOX_TOKEN", raising=False)
    client = ZenodoTransport()
    with pytest.raises(AuthorizationError):
        client._request("POST", ORIGIN + "/api/deposit/depositions", payload={})


def test_newversion_uses_action_response_when_parent_read_link_is_stale(
    transport, service, bundles
):
    _, record = published(transport, bundles())
    original = service.open

    def stale_parent(request, **kwargs):
        response = original(request, **kwargs)
        if request.method == "POST" and request.full_url.endswith("/newversion"):
            parent = service.deposits["101"]
            parent["links"]["latest_draft"] = parent["links"]["self"]
        return response

    service.open = stale_parent
    draft = prepare(transport, bundles("2.0.0"), previous=record.reference)
    assert draft.reference.record_id == "102"


def test_explicit_newversion_recovery_updates_only_verified_inherited_draft(
    transport, service, bundles
):
    _, record = published(transport, bundles())
    parent = service.deposits["101"]
    service.new(parent["metadata"], parent["conceptrecid"], service.bytes["101"])
    bundle = bundles("2.0.0")
    draft = prepare(transport, bundle, previous=record.reference, draft_id="102")
    assert draft.version == "2.0.0"
    transport.upload_bundle(draft, bundle.path)
    assert service.bytes["102"] == bundle.path.read_bytes()


def test_uncertain_newversion_does_not_repeat_action_when_parent_link_is_stale(
    transport, service, bundles
):
    _, record = published(transport, bundles())

    def lost(method, path):
        if path.endswith("/newversion"):
            parent = service.deposits["101"]
            parent["links"]["latest_draft"] = parent["links"]["self"]
            raise TimeoutError(TOKEN)

    service.after = lost
    bundle = bundles("2.0.0")
    for _ in range(2):
        with pytest.raises(IncompletePublicationError):
            prepare(transport, bundle, previous=record.reference)
    assert len(service.deposits) == 2


def test_read_failure_after_committed_create_preserves_recovery_id(
    transport, service, bundles
):
    def fail_read(method, path):
        if method == "POST":
            service.fail = 503

    service.after = fail_read
    with pytest.raises(IncompletePublicationError) as error:
        prepare(transport, bundles())
    assert "101" in str(error.value)
    assert TOKEN not in str(error.value)


def test_incomplete_http_response_is_sanitized(transport, service, bundles):
    from http.client import IncompleteRead

    service.open = lambda *a, **k: (_ for _ in ()).throw(IncompleteRead(TOKEN.encode()))
    with pytest.raises(IncompletePublicationError) as error:
        prepare(transport, bundles())
    assert TOKEN not in str(error.value)
    assert error.value.__context__ is None


def test_publication_rejects_metadata_change_after_upload(transport, service, bundles):
    bundle = bundles()
    draft = prepare(transport, bundle)
    transport.upload_bundle(draft, bundle.path)
    service.deposits["101"]["metadata"]["license"] = "cc0-1.0"
    count = len(writes(service))
    with pytest.raises(VersionConflictError):
        transport.publish(draft)
    assert len(writes(service)) == count


def test_wrong_inherited_bytes_are_never_deleted(transport, service, bundles):
    _, record = published(transport, bundles())
    bundle = bundles("2.0.0")
    draft = prepare(transport, bundle, previous=record.reference)
    service.put_file("102", b"unrelated sensitive file")
    count = len(writes(service))
    with pytest.raises(IntegrityError):
        transport.upload_bundle(draft, bundle.path)
    assert len(writes(service)) == count


def test_mutating_source_after_staging_does_not_change_uploaded_bytes(
    transport, service, bundles
):
    bundle = bundles()
    expected = bundle.path.read_bytes()
    draft = prepare(transport, bundle)
    service.mutate = lambda request: bundle.path.write_bytes(b"CHANGED")
    transport.upload_bundle(draft, bundle.path)
    assert service.bytes["101"] == expected


def test_bounded_download_stops_before_oversized_content_is_exposed(
    transport, service, bundles, tmp_path
):
    bundle = bundles()
    _, record = published(transport, bundle)
    size = len(service.bytes["101"])
    original = service.open
    fetched = []

    def oversized(request, **kwargs):
        response = original(request, **kwargs)
        if request.full_url.endswith("/model.zip"):
            response = Response(b"x" * (size + 1000))
            read = response.read

            def bounded_read(n=-1):
                chunk = read(n)
                fetched.append(len(chunk))
                return chunk

            response.read = bounded_read
        return response

    service.open = oversized
    with pytest.raises(IntegrityError):
        transport.download_bundle(
            record.reference,
            expected_sha256=bundle.bundle_sha256,
            output_dir=tmp_path / "download",
        )
    assert sum(fetched) == size + 1
    assert not (tmp_path / "download").exists()


@pytest.mark.parametrize(
    "body", [b'{"id":101,"id":102}', b'{"id":NaN}', b"x" * (1024 * 1024 + 1)]
)
def test_malformed_or_oversized_metadata_is_rejected(transport, service, body):
    service.open = lambda *a, **k: Response(body)
    with pytest.raises(IntegrityError):
        transport.get_record(
            {
                "environment": "sandbox",
                "record_id": "101",
                "version_doi": "10.5072/zenodo.101",
            }
        )


def test_http_redirect_refused_without_followup_request(monkeypatch):
    from urllib.request import BaseHandler
    from meganorm.sharing.zenodo import ZenodoTransport

    class RedirectServer(BaseHandler):
        handler_order = 100

        def https_open(self, request):
            assert request.get_header("Authorization") == "Bearer " + TOKEN
            response = Response(b"", 302)
            response.code = 302
            response.msg = "Found"
            response.headers = {"Location": "https://attacker.invalid/"}
            response.info = lambda: response.headers
            return response

    client = ZenodoTransport(token=TOKEN)
    client._opener.add_handler(RedirectServer())
    with pytest.raises(IntegrityError):
        client._request("POST", ORIGIN + "/api/deposit/depositions", payload={})


def test_private_output_path_not_retained_in_errors(
    transport, service, bundles, tmp_path
):
    bundle = bundles()
    _, record = published(transport, bundle)
    blocker = tmp_path / "PRIVATE_PARTICIPANT"
    blocker.write_text("file")
    with pytest.raises(IntegrityError) as error:
        transport.download_bundle(
            record.reference,
            expected_sha256=bundle.bundle_sha256,
            output_dir=blocker / "out",
        )
    assert "PRIVATE_PARTICIPANT" not in str(error.value)
    assert error.value.__context__ is None


def test_second_version_retry_after_publish_remains_nonmutating(
    transport, service, bundles
):
    _, record = published(transport, bundles())
    second = bundles("2.0.0")
    draft = prepare(transport, second, previous=record.reference)
    transport.upload_bundle(draft, second.path)
    transport.publish(draft)
    count = len(writes(service))
    recovered = prepare(transport, second, previous=record.reference, draft_id="102")
    assert recovered.reference == draft.reference
    assert len(writes(service)) == count


@pytest.mark.parametrize(
    "field, value", [("conceptrecid", None), ("conceptrecid", "101"), ("submitted", 0)]
)
def test_ambiguous_provider_identity_or_state_never_mutates(
    transport, service, bundles, field, value
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    service.deposits["101"][field] = value
    count = len(writes(service))
    with pytest.raises(IntegrityError):
        transport.upload_bundle(draft, bundle.path)
    assert len(writes(service)) == count


@pytest.mark.parametrize(
    "extra",
    [
        {"keywords": ["PRIVATE_PARTICIPANT"]},
        {"contributors": [{"name": "PRIVATE_PARTICIPANT", "type": "DataCollector"}]},
        {
            "related_identifiers": [
                {
                    "identifier": "https://example.org/PRIVATE_PARTICIPANT",
                    "relation": "references",
                }
            ]
        },
        {"custom": {"private": "PRIVATE_PARTICIPANT"}},
    ],
)
def test_unreviewed_draft_metadata_cannot_be_published(
    transport, service, bundles, extra
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    transport.upload_bundle(draft, bundle.path)
    service.deposits["101"]["metadata"].update(extra)
    count = len(writes(service))
    with pytest.raises(PrivacyError):
        prepare(transport, bundle, draft_id="101")
    with pytest.raises(PrivacyError):
        transport.publish(draft)
    assert len(writes(service)) == count


@pytest.mark.parametrize("version, draft_id", [("2.0.0", "101"), ("1.0.0", "999")])
def test_explicit_id_recovery_never_creates_or_returns_another_id(
    transport, service, bundles, version, draft_id
):
    _, record = published(transport, bundles())
    count = len(writes(service))
    with pytest.raises((IntegrityError, VersionConflictError)):
        prepare(
            transport, bundles(version), previous=record.reference, draft_id=draft_id
        )
    assert len(writes(service)) == count


def test_bad_manifest_retains_sanitized_typed_report(
    transport, service, bundles, tmp_path
):
    import zipfile

    bundle = bundles()
    bad = tmp_path / "PRIVATE_MANIFEST.zip"
    with zipfile.ZipFile(bundle.path) as source, zipfile.ZipFile(bad, "w") as dest:
        for member in source.infolist():
            content = source.read(member)
            if member.filename == "manifest.json":
                document = json.loads(content)
                document["metadata"].pop("license")
                content = json.dumps(document).encode()
            dest.writestr(member, content)
    with pytest.raises(ManifestValidationError) as error:
        transport.prepare_draft(bad, metadata_reviewed=True)
    assert not error.value.report.valid
    assert error.value.__context__ is None
    assert service.calls == []


@pytest.mark.parametrize("failure", ["timeout", "incomplete", "eof"])
def test_interrupted_download_is_availability_not_corruption(
    transport, service, bundles, tmp_path, failure
):
    from http.client import IncompleteRead

    bundle = bundles()
    _, record = published(transport, bundle)
    original = service.open

    def interrupted(request, **kwargs):
        response = original(request, **kwargs)
        if request.full_url.endswith("/model.zip"):
            response = Response(b"x")
            response.headers = {"Content-Length": str(len(bundle.path.read_bytes()))}
            if failure != "eof":

                def fail(n=-1):
                    if failure == "timeout":
                        raise TimeoutError(TOKEN)
                    raise IncompleteRead(TOKEN.encode())

                response.read = fail
        return response

    service.open = interrupted
    with pytest.raises(TransportError) as error:
        transport.download_bundle(
            record.reference,
            expected_sha256=bundle.bundle_sha256,
            output_dir=tmp_path / "out",
        )
    assert error.value.__context__ is None
    assert TOKEN not in str(error.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "changed",
    [
        "file_link",
        "landing_link",
        "status",
        "state",
        "submitted",
        "doi",
        "title",
        "license",
        "keywords",
        "reservation",
    ],
)
def test_exact_public_record_is_verified_before_success(
    transport, service, bundles, changed
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    transport.upload_bundle(draft, bundle.path)
    original = service.public

    def different(number):
        doc = original(number)
        if changed == "file_link":
            doc["files"][0]["links"]["self"] = (
                ORIGIN + "/api/records/999/files/model.zip/content"
            )
        elif changed == "landing_link":
            doc["links"]["self_html"] = ORIGIN + "/records/999"
        elif changed in ("status", "state", "submitted", "doi"):
            doc[changed] = {
                "status": "draft",
                "state": "inprogress",
                "submitted": False,
                "doi": "10.5072/zenodo.999",
            }[changed]
        elif changed == "keywords":
            doc["metadata"]["keywords"] = ["PRIVATE_PARTICIPANT"]
        elif changed == "reservation":
            doc["metadata"]["prereserve_doi"]["doi"] = "10.5072/zenodo.999"
        else:
            doc["metadata"][changed] = "Different value"
        return doc

    service.public = different
    original_open = service.open

    def other_record_content(request, **kwargs):
        if request.full_url == ORIGIN + "/api/records/999/files/model.zip/content":
            return Response(bundle.path.read_bytes())
        return original_open(request, **kwargs)

    service.open = other_record_content
    with pytest.raises((IntegrityError, PrivacyError, VersionConflictError)):
        transport.publish(draft)


def test_download_uses_one_validated_public_representation(
    transport, service, bundles, tmp_path
):
    bundle = bundles()
    _, record = published(transport, bundle)
    service.calls.clear()
    transport.download_bundle(
        record.reference,
        expected_sha256=bundle.bundle_sha256,
        output_dir=tmp_path / "out",
    )
    assert service.calls.count(("GET", "/api/records/101")) == 1


def test_provider_normalized_creators_and_public_metadata_are_accepted(
    transport, service, bundles, tmp_path
):
    original_new, original_public, original_open = (
        service.new,
        service.public,
        service.open,
    )

    def normalized(*args, **kwargs):
        doc = original_new(*args, **kwargs)
        doc["metadata"]["creators"][0]["affiliation"] = None
        doc["metadata"]["publication_date"] = "2026-11-29"
        doc["metadata"]["imprint_publisher"] = "Zenodo"
        return doc

    def public(number):
        doc = original_public(number)
        metadata = doc["metadata"]
        metadata["license"] = {"id": metadata["license"]}
        metadata.pop("upload_type")
        metadata["resource_type"] = {"type": "other", "title": "Other"}
        metadata["relations"] = {
            "version": [
                {
                    "index": 0,
                    "is_last": True,
                    "parent": {"pid_type": "recid", "pid_value": "100"},
                }
            ]
        }
        doc["files"][0]["links"]["self"] = (
            ORIGIN + f"/api/records/{number}/files/model.zip/content"
        )
        doc["files"][0].pop("bucket")
        return doc

    def open_content(request, **kwargs):
        if request.full_url.endswith("/files/model.zip/content"):
            assert request.get_header("Authorization") is None
            return Response(service.bytes["101"])
        return original_open(request, **kwargs)

    service.new, service.public, service.open = normalized, public, open_content
    bundle = bundles()
    _, record = published(transport, bundle)
    downloaded = transport.download_bundle(
        record.reference,
        expected_sha256=bundle.bundle_sha256,
        output_dir=tmp_path / "out",
    )
    assert downloaded.path.read_bytes() == bundle.path.read_bytes()


def test_nonempty_unapproved_author_affiliation_is_rejected(
    transport, service, bundles
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    service.deposits["101"]["metadata"]["creators"][0][
        "affiliation"
    ] = "PRIVATE_PARTICIPANT"
    with pytest.raises(PrivacyError):
        transport.upload_bundle(draft, bundle.path)


def test_created_id_survives_any_post_create_validation_failure(
    transport, service, bundles
):
    def malformed(method, path):
        if method == "POST":
            service.deposits["101"]["metadata"]["keywords"] = ["PRIVATE_PARTICIPANT"]

    service.after = malformed
    with pytest.raises(IncompletePublicationError) as error:
        prepare(transport, bundles())
    assert "101" in str(error.value)
    assert "PRIVATE_PARTICIPANT" not in str(error.value)
    assert error.value.__context__ is None


@pytest.mark.parametrize(
    "field, value", [("state", "done"), ("files", None), ("files", {}), ("files", "")]
)
def test_malformed_inventory_or_state_never_reaches_mutation(
    transport, service, bundles, field, value
):
    bundle = bundles()
    draft = prepare(transport, bundle)
    service.deposits["101"][field] = value
    count = len(writes(service))
    with pytest.raises(IntegrityError):
        transport.upload_bundle(draft, bundle.path)
    with pytest.raises(IntegrityError):
        transport.publish(draft)
    assert len(writes(service)) == count


@pytest.mark.parametrize("operation", ["create", "newversion", "publish"])
def test_definite_denial_does_not_poison_later_authorized_attempt(
    transport, service, bundles, operation
):
    bundle = bundles()
    if operation == "newversion":
        _, record = published(transport, bundle)
        second = bundles("2.0.0")
        action = lambda: prepare(transport, second, previous=record.reference)
    elif operation == "publish":
        draft = prepare(transport, bundle)
        transport.upload_bundle(draft, bundle.path)
        action = lambda: transport.publish(draft)
    else:
        action = lambda: prepare(transport, bundle)
    original = service.open

    def deny_post(request, **kwargs):
        if request.method == "POST":
            service.error(403)
        return original(request, **kwargs)

    service.open = deny_post
    with pytest.raises(AuthorizationError):
        action()
    service.open = original
    assert action().reference.record_id == (
        "102" if operation == "newversion" else "101"
    )


def test_successful_exact_create_recovery_clears_only_matching_uncertainty(
    transport, service, bundles
):
    bundle = bundles()

    def lost(method, path):
        if method == "POST":
            raise TimeoutError(TOKEN)

    service.after = lost
    with pytest.raises(IncompletePublicationError):
        prepare(transport, bundle)
    service.after = None
    prepare(transport, bundle, draft_id="101")
    assert prepare(transport, bundles("2.0.0")).reference.record_id == "102"


def test_known_newversion_id_survives_post_create_validation_failure(
    transport, service, bundles
):
    _, previous = published(transport, bundles())

    def malformed(method, path):
        if method == "POST" and path.endswith("/newversion"):
            service.deposits["102"]["files"] = None

    service.after = malformed
    with pytest.raises(IncompletePublicationError) as error:
        prepare(transport, bundles("2.0.0"), previous=previous.reference)
    assert "102" in str(error.value)
    assert error.value.__context__ is None


def test_unreviewed_inherited_metadata_is_not_silently_cleared(
    transport, service, bundles
):
    _, previous = published(transport, bundles())
    parent = service.deposits["101"]
    child = service.new(
        parent["metadata"], parent["conceptrecid"], service.bytes["101"]
    )
    parent["links"]["latest_draft"] = child["links"]["self"]
    child["metadata"]["keywords"] = ["UNREVIEWED_USER_CONTENT"]
    before = len(writes(service))
    with pytest.raises(PrivacyError):
        prepare(transport, bundles("2.0.0"), previous=previous.reference)
    assert len(writes(service)) == before
    assert child["metadata"]["keywords"] == ["UNREVIEWED_USER_CONTENT"]


def test_newversion_refuses_parent_with_unfinished_metadata_edits(
    transport, service, bundles
):
    _, previous = published(transport, bundles())
    service.deposits["101"]["state"] = "inprogress"
    before = len(writes(service))
    with pytest.raises(IntegrityError):
        prepare(transport, bundles("2.0.0"), previous=previous.reference)
    assert len(writes(service)) == before
