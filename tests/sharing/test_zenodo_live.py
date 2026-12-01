"""Explicit opt-in sandbox writes; preserve IDs and never clean up publications."""

import copy
import json
import os
from pathlib import Path
import time

import pytest


@pytest.mark.zenodo_live
@pytest.mark.skipif(
    os.environ.get("MEGANORM_ZENODO_LIVE") != "1",
    reason="Explicit sandbox publication opt-in is required.",
)
def test_live_sandbox_two_versions_with_lost_publish_response(manifest, tmp_path):
    from pcntoolkit import BLR, NormativeModel
    from tests.sharing.test_bundle import export_model
    from meganorm.sharing.errors import IncompletePublicationError
    from meganorm.sharing.zenodo import ZenodoTransport
    from .conftest import data

    model_id = os.environ.get("MEGANORM_ZENODO_TEST_MODEL")
    report_dir = os.environ.get("MEGANORM_ZENODO_TEST_OUTPUT")
    if not model_id or not report_dir or not os.environ.get("ZENODO_SANDBOX_TOKEN"):
        pytest.fail(
            "Live test requires a synthetic model ID, new persistent output directory and sandbox token."
        )
    output = Path(report_dir).expanduser()
    # Refuse a reused run directory; its IDs must be reconciled, not overwritten.
    output.mkdir(parents=True, exist_ok=False)
    journal = []

    def save():
        temporary = output / "receipts.tmp"
        temporary.write_text(json.dumps(journal, indent=2), encoding="utf-8")
        temporary.replace(output / "receipts.json")

    client = ZenodoTransport(environment="sandbox")  # Cannot select production.
    original_open = client._opener.open
    lost = False

    def lose_one_publish_response(request, **kwargs):
        nonlocal lost
        response = original_open(request, **kwargs)
        if (
            not lost
            and request.method == "POST"
            and request.full_url.endswith("/publish")
        ):
            lost = True
            response.close()
            raise TimeoutError("Simulated lost sandbox publish response")
        return response

    client._opener.open = lose_one_publish_response
    model = NormativeModel(
        BLR(),
        save_dir=str(tmp_path / "native"),
        savemodel=False,
        saveresults=False,
        saveplots=False,
        evaluate_model=False,
    )
    model.fit(data())
    metadata = copy.deepcopy(manifest)
    metadata.pop("files")
    metadata["model_id"] = model_id
    metadata["metadata"]["title"] = "MEGaNorm synthetic Zenodo transport test"
    previous = None
    base = time.time_ns()
    for index in range(2):
        metadata["version"] = f"0.0.{base + index}"
        bundle = export_model(
            model,
            metadata=metadata,
            output_dir=tmp_path / f"bundle-{index}",
            metadata_reviewed=True,
        )
        entry = {
            "state": "creating",
            "version": bundle.version,
            "bundle_sha256": bundle.bundle_sha256,
        }
        journal.append(entry)
        save()
        draft = client.prepare_draft(
            bundle.path, metadata_reviewed=True, previous=previous
        )
        entry.update(state="draft", draft=draft.model_dump(mode="json"))
        save()
        client.upload_bundle(draft, bundle.path)
        entry["state"] = "publishing"
        save()
        for attempt in range(30):
            try:
                record = client.publish(draft, reconcile_only=attempt > 0)
                break
            except IncompletePublicationError:
                if attempt == 29:
                    raise
                time.sleep(2)
        entry.update(state="published", record=record.model_dump(mode="json"))
        save()
        downloaded = client.download_bundle(
            record.reference,
            expected_sha256=bundle.bundle_sha256,
            output_dir=tmp_path / f"download-{index}",
        )
        assert downloaded.path.read_bytes() == bundle.path.read_bytes()
        assert client.publish(draft, reconcile_only=True).reference == record.reference
        previous = record.reference
    assert lost
    assert (
        journal[0]["record"]["reference"]["record_id"]
        != journal[1]["record"]["reference"]["record_id"]
    )
