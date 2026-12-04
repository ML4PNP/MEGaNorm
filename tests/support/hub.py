"""In-memory Hugging Face SDK boundary for transport tests."""

import copy
import hashlib
import io
from types import SimpleNamespace
from urllib.parse import urlsplit
import httpx2 as httpx
from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import HfHubHTTPError

REPO = "publisher/example"
VERSION = "1.0.0"
TOKEN = "hf_PRIVATE_TOKEN_DO_NOT_PRINT"
PREFIX = "releases/1.0.0/"


def api_error(status):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://huggingface.co/api/test")
    )
    return HfHubHTTPError(f"provider response contains {TOKEN}", response=response)


class HubService:
    """Only remote SDK operations are replaced; bundles and commits are real bytes."""

    def __init__(self, tmp_path):
        self.repo_id = REPO
        self.head = "a" * 40
        self.snapshots = {self.head: {}}
        self.private = self.gated = False
        self.allow_write = True
        self.calls = []
        self.attempts = 0
        self.before_commit = None
        self.after_commit = None
        self.on_info = None
        self.fail_info = None
        self.oversized = False
        self.bad_download = False

    def auth_check(self, repo_id, *, repo_type, write):
        assert repo_id == self.repo_id and repo_type == "model"
        self.calls.append(("auth", write))
        if write and not self.allow_write:
            raise api_error(403)

    def repo_info(self, repo_id, *, revision, repo_type, timeout):
        assert repo_id == self.repo_id and repo_type == "model"
        self.calls.append(("info", revision))
        if self.fail_info:
            raise self.fail_info
        if self.on_info:
            callback, self.on_info = self.on_info, None
            callback()
        commit = self.head if revision == "main" else revision
        if commit not in self.snapshots:
            raise api_error(404)
        return SimpleNamespace(
            id=self.repo_id, sha=commit, private=self.private, gated=self.gated
        )

    def get_paths_info(self, repo_id, paths, *, revision, repo_type):
        assert repo_id == self.repo_id and repo_type == "model" and len(revision) == 40
        self.calls.append(("paths", revision))
        return [
            SimpleNamespace(path=p, size=(10**14 if self.oversized else len(content)))
            for p, content in self.snapshots[revision].items()
            if p in paths
        ]

    def download(self, url):
        repo, rest = urlsplit(url).path[1:].split("/resolve/")
        revision, filename = rest.split("/", 1)
        assert repo == self.repo_id and len(revision) == 40
        self.calls.append(("download", revision, filename))
        content = self.snapshots[revision][filename]
        result = io.BytesIO(b"corrupt" if self.bad_download else content)
        result.headers = {}
        return result

    def create_commit(
        self,
        repo_id,
        operations,
        *,
        commit_message,
        repo_type,
        revision,
        parent_commit,
        create_pr,
        num_threads,
    ):
        assert repo_id == self.repo_id and repo_type == "model" and revision == "main"
        assert create_pr is False and num_threads == 1
        self.attempts += 1
        if not self.allow_write:
            raise api_error(403)
        if self.before_commit:
            callback, self.before_commit = self.before_commit, None
            callback(operations)
        if parent_commit != self.head:
            raise api_error(409)
        contents = copy.deepcopy(self.snapshots[self.head])
        for operation in operations:
            assert isinstance(operation, CommitOperationAdd)
            with operation.as_file() as stream:
                contents[operation.path_in_repo] = stream.read()
        self.advance(contents)
        if self.after_commit:
            callback, self.after_commit = self.after_commit, None
            callback()
        return SimpleNamespace(oid=self.head)

    def advance(self, contents):
        self.head = hashlib.sha1(str(len(self.snapshots)).encode()).hexdigest()
        self.snapshots[self.head] = contents
