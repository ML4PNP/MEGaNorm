"""Synthetic fixtures; short HBR chains exercise persistence, not convergence."""

import copy
import pytest
from pcntoolkit import BLR, NormativeModel
from support.bundles import data, hbr


@pytest.fixture(scope="session", params=["hbr", "blr"])
def fitted(request, tmp_path_factory):
    model = NormativeModel(
        BLR() if request.param == "blr" else hbr(),
        save_dir=str(tmp_path_factory.mktemp("original")),
        savemodel=False,
        saveresults=False,
        saveplots=False,
        evaluate_model=False,
    )
    model.fit(data())
    return model, request.param


@pytest.fixture
def metadata(manifest, fitted):
    manifest.pop("files")
    if fitted[1] == "hbr":
        manifest["adapter"]["profile"] = "hbr-native"
        manifest["capabilities"] = ["predict", "transfer", "extend"]
    return manifest


@pytest.fixture
def manifest():
    return {
        "format": "meganorm-pipeline",
        "recipe_sha256": "a" * 64,
        "schema_version": 2,
        "model_id": "publisher/example",
        "version": "1.0.0",
        "adapter": {
            "name": "pcntoolkit",
            "format_version": 1,
            "pcntoolkit_version": "1.4.0",
            "profile": "blr-native",
        },
        "software": {"meganorm_version": "0.2.2", "python_version": "3.12.14"},
        "responses": [{"name": "roi", "unit": None, "storage_key": "roi"}],
        "covariates": [{"name": "age", "kind": "continuous", "unit": "years"}],
        "batch_effects": [
            {
                "name": "site",
                "categories": [{"label": "A", "code": 0}, {"label": "B", "code": 1}],
            }
        ],
        "metadata": {
            "title": "Synthetic reference model",
            "description": "Test fixture.",
            "authors": ["Example Researcher"],
            "license": "CC-BY-4.0",
            "datasets": [
                {
                    "name": "Synthetic",
                    "description": "Synthetic fixture",
                    "input_profiles": ["input_001"],
                }
            ],
            "sites": ["A", "B"],
            "citations": [],
        },
        "lineage": {"operation": "fit", "parent": None},
        "capabilities": ["predict"],
        "files": [
            {"path": p, "sha256": "a" * 64, "size_bytes": 128}
            for p in [
                "README.md",
                "LICENSE",
                "recipe.json",
                "datasets.json",
                "model/normative_model.json",
                "model/roi/regression_model.json",
            ]
        ],
    }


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
    from support.bundles import export_model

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
def providers(monkeypatch, tmp_path):
    pytest.importorskip("huggingface_hub")
    from meganorm.sharing import zenodo
    from support.hub import HubService
    from support.publication import ArchiveService, install_hub
    from support.zenodo import TOKEN as ZTOKEN

    hub = HubService(tmp_path)
    archive = ArchiveService()
    install_hub(monkeypatch, hub)
    monkeypatch.setattr(zenodo, "build_opener", lambda *args: archive)
    monkeypatch.setenv("ZENODO_SANDBOX_TOKEN", ZTOKEN)
    return hub, archive
