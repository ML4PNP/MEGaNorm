"""Shared publication service setup and isolated journal directory."""

from urllib.parse import parse_qs, urlsplit
from meganorm.API import Share
from support.zenodo import ZenodoService, Response, TOKEN as ZTOKEN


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

    def client(**kwargs):
        hub.client_tokens.append(kwargs["token"])
        return hub

    monkeypatch.setattr(huggingface_hub, "HfApi", client)
    monkeypatch.setattr(huggingface, "_open_public", hub.download)
    monkeypatch.setattr(huggingface, "_open_hub", hub.download)
    monkeypatch.setattr(
        huggingface.HuggingFaceTransport,
        "_create_commit",
        lambda self, *a, **kw: self._call(hub.create_commit, *a, **kw),
    )


def push(bundle, tmp_path, **kwargs):
    return Share.push(
        bundle,
        state_dir=tmp_path / "state",
        metadata_reviewed=True,
        zenodo=kwargs.pop("zenodo", "sandbox"),
        **kwargs,
    )
