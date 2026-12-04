"""In-memory Zenodo HTTP boundary for transport tests."""

import copy
import hashlib
import io
import json
from urllib.error import HTTPError
from urllib.parse import urlsplit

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
