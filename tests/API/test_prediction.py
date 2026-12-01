"""Prediction validation belongs to the ordinary NormativeModel API."""

import copy
import numpy as np
import pandas as pd
import pytest
from sharing.test_share import features
from meganorm.API import Share


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
def test_prediction_rejects_changed_units_values_recipe_and_unknown_categories(
    shared_fit, tmp_path
):
    model, bundle, data = shared_fit
    for candidate in (model, Share.load(bundle)):
        altered = copy.deepcopy(data)
        altered.data.iloc[0, altered.data.columns.get_loc("roi")] += 1
        with pytest.raises(ValueError, match="changed"):
            candidate.predict(altered)
        with pytest.raises(ValueError, match="units"):
            candidate.predict(features(tmp_path, units={"age": "months"}, seed=43))
        with pytest.raises(ValueError, match="provenance"):
            candidate.predict(data.data)
        altered = copy.deepcopy(data)
        from meganorm.API._provenance import capture_provenance
        from meganorm.API import Config, Dataset

        altered.data["site"] = "new"
        altered._provenance = capture_provenance(
            Config(),
            [
                Dataset(
                    name="reference_a",
                    root=tmp_path,
                    task="rest",
                    extension=".fif",
                    device="MEGIN",
                    units={"age": "years"},
                )
            ],
            altered.data,
            altered.feature_names,
        )
        with pytest.raises(ValueError, match="batch"):
            candidate.predict(altered)
        changed = features(tmp_path, seed=43, config=Config(cutoffFreqLow=2.0))
        with pytest.raises(ValueError, match="recipe"):
            candidate.predict(changed)


@pytest.mark.parametrize("shared_fit", ["blr"], indirect=True)
def test_prediction_preserves_order_and_writes_only_explicit_local_outputs(
    shared_fit, tmp_path
):
    _, bundle, data = shared_fit
    loaded = Share.load(bundle)
    original = loaded.predict(data)
    data = copy.deepcopy(data)
    data.data = data.data.iloc[::-1]
    data.data = data.data[data.data.columns[::-1]]
    actual = loaded.predict(data, output_dir=tmp_path / "predictions")
    pd.testing.assert_frame_equal(actual.predictions, original.predictions.iloc[::-1])
    assert set(p.name for p in (tmp_path / "predictions").iterdir()) == {
        "predictions.csv",
        "z_scores.csv",
    }
    with pytest.raises(FileExistsError):
        loaded.predict(data, output_dir=tmp_path / "predictions")


def test_custom_participant_identifier_is_checked_after_extraction(tmp_path):
    from pcntoolkit import BLR
    from meganorm.API import Config, Dataset, NormativeModel
    from meganorm.API._provenance import capture_provenance

    data = features(tmp_path)
    data.data["local_id"] = [f"subject_{i}" for i in range(len(data.data))]
    data._provenance = capture_provenance(
        Config(),
        [
            Dataset(
                name="reference_a",
                root=tmp_path,
                task="rest",
                extension=".fif",
                device="MEGIN",
                units={"age": "years"},
            )
        ],
        data.data,
        data.feature_names,
    )
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        participant_id="local_id",
        output_dir=tmp_path / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(data, responses=["roi"], train_fraction=None)
    before = model.predict(data)
    assert before.participant_index[0] == "subject_0"
    data.data.loc[data.data.index[0], "local_id"] = "changed_identity"
    with pytest.raises(ValueError, match="changed"):
        model.predict(data)
