"""Scientific snapshots stay separate from private processing provenance."""

import json
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from meganorm.API import Config, Dataset


def capture(tmp_path, *, config=None, datasets=None):
    from meganorm.API import _provenance

    data = pd.DataFrame(
        {"age": [20.0, 30.0], "site": ["A", "B"], "Exponent____MEG001": [1.2, 1.4]},
        index=pd.Index(["PRIVATE_001", "PRIVATE_002"], name="participant_id"),
    )
    dataset = Dataset(
        name="PRIVATE_COHORT",
        root=tmp_path / "PRIVATE_ROOT",
        task="rest",
        extension=".fif",
        device="MEGIN",
    )
    record = _provenance.capture_provenance(
        config or Config(), datasets or [dataset], data, ("Exponent____MEG001",)
    )
    return record, data


def test_recipe_preserves_science_without_private_paths_or_membership(tmp_path):
    config = Config(
        freesurfer_home="/PRIVATE_INSTALL",
        freesurfer_license="/PRIVATE_LICENSE",
        specparam_res_save_path="/PRIVATE_OUTPUT",
    )
    record, data = capture(tmp_path, config=config)
    document = record.recipe.to_dict()
    assert document["config"]["which_sensor"] == "meg"
    assert document["config"]["freq_bands"]["Alpha"] == [8, 13]
    assert document["input_profiles"][0]["device"] == "MEGIN"
    assert document["input_profiles"][0]["line_freq"] == 50
    assert "PRIVATE" not in json.dumps(document)
    assert "PRIVATE" not in repr(record)
    assert "PRIVATE" not in repr(record.recipe)
    assert "freesurfer_home" not in document["config"]
    assert "specparam_res_save_path" not in document["config"]
    assert document["runtime"]["pcntoolkit"]
    record.validate(
        data, ("Exponent____MEG001",), ["age", "site", "Exponent____MEG001"]
    )


def test_recipe_and_restored_config_cannot_mutate_snapshot(tmp_path):
    config = Config()
    record, _ = capture(tmp_path, config=config)
    original = record.recipe.sha256
    config.freq_bands["Alpha"] = (9, 12)
    doc = record.recipe.to_dict()
    doc["config"]["freq_bands"]["Alpha"] = [1, 2]
    restored = record.config
    restored.freq_bands["Alpha"] = (3, 4)
    assert record.config.freq_bands["Alpha"] == (8, 13)
    assert record.recipe.sha256 == original
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        record.recipe.sha256 = "changed"


def test_private_consistency_accepts_reordering_and_rejects_changed_model_values(
    tmp_path,
):
    record, data = capture(tmp_path)
    record.validate(
        data.iloc[::-1], ("Exponent____MEG001",), ["age", "Exponent____MEG001"]
    )
    data.iloc[0, data.columns.get_loc("Exponent____MEG001")] = 10
    with pytest.raises(ValueError, match="changed") as error:
        record.validate(data, ("Exponent____MEG001",), ["Exponent____MEG001"])
    assert "PRIVATE_001" not in str(error.value)


def test_new_unclassified_config_field_is_rejected(tmp_path):
    class FutureConfig(Config):
        future_scientific_option: bool = True

    with pytest.raises(ValueError, match="classif"):
        capture(tmp_path, config=FutureConfig())


def test_nested_erp_settings_and_distinct_dataset_profiles_are_captured(tmp_path):
    from meganorm.utils.erp import ERPEventSpec

    config = Config(
        analysis_type="erp",
        which_sensor="eeg",
        erp={
            "components": {
                "P600": {
                    "conditions": ["a"],
                    "channels": ["Pz"],
                    "window": [0.5, 0.8],
                    "polarity": "pos",
                }
            }
        },
    )
    datasets = [
        Dataset(
            name=f"PRIVATE_{i}",
            root=tmp_path / str(i),
            task="erp",
            extension=".fif",
            erp_events=ERPEventSpec(
                mode="stim", stim_channel="STI101", event_id={"a": i + 1}
            ),
        )
        for i in range(2)
    ]
    record, _ = capture(tmp_path, config=config, datasets=datasets)
    doc = record.recipe.to_dict()
    assert doc["config"]["erp"]["components"]["P600"]["window"] == [0.5, 0.8]
    assert "save_report" not in doc["config"]["erp"]
    assert [p["erp_events"]["event_id"] for p in doc["input_profiles"]] == [
        {"a": 1},
        {"a": 2},
    ]
    assert "PRIVATE" not in json.dumps(doc)


def test_resource_identity_is_content_based_and_never_publishes_path(tmp_path):
    resource = tmp_path / "PRIVATE_ATLAS.annot"
    resource.write_bytes(b"public atlas fixture")
    config = Config(apply_source_localization=True, parcellation_annot_fname=resource)
    first, _ = capture(tmp_path, config=config)
    digest = first.recipe.to_dict()["resources"]["parcellation_annot_fname"]["sha256"]
    assert len(digest) == 64
    resource.write_bytes(b"different atlas")
    second, _ = capture(tmp_path, config=config)
    assert (
        second.recipe.to_dict()["resources"]["parcellation_annot_fname"]["sha256"]
        != digest
    )
    assert "PRIVATE_ATLAS" not in json.dumps(first.recipe.to_dict())


def test_missing_or_linked_resources_are_not_claimed_verified(tmp_path):
    missing = tmp_path / "missing.annot"
    record, _ = capture(
        tmp_path,
        config=Config(apply_source_localization=True, parcellation_annot_fname=missing),
    )
    assert (
        record.recipe.to_dict()["resources"]["parcellation_annot_fname"]["sha256"]
        is None
    )

    target = tmp_path / "target.annot"
    target.write_bytes(b"atlas")
    missing.symlink_to(target)
    record, _ = capture(
        tmp_path,
        config=Config(apply_source_localization=True, parcellation_annot_fname=missing),
    )
    assert (
        record.recipe.to_dict()["resources"]["parcellation_annot_fname"]["sha256"]
        is None
    )


def test_resource_below_symlink_is_not_claimed_verified(tmp_path):
    directory = tmp_path / "assets"
    directory.mkdir()
    (directory / "atlas.annot").write_bytes(b"atlas")
    link = tmp_path / "linked-assets"
    link.symlink_to(directory, target_is_directory=True)
    record, _ = capture(
        tmp_path,
        config=Config(
            apply_source_localization=True,
            parcellation_annot_fname=link / "atlas.annot",
        ),
    )
    assert (
        record.recipe.to_dict()["resources"]["parcellation_annot_fname"]["sha256"]
        is None
    )
