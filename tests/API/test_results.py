import copy
import pandas as pd
import pytest
from .test_pipeline_provenance import cohorts


@pytest.mark.unit
def test_feature_dataframe_copy_does_not_change_result(tmp_path):
    from meganorm.API.results import FeatureDataset

    data = pd.DataFrame({"f__x": [1.0]}, index=pd.Index(["001"], name="participant_id"))
    result = FeatureDataset(
        data=data,
        feature_names=("f__x",),
        manifest=pd.DataFrame(),
        processing=pd.DataFrame(),
        summary={},
        output_dir=tmp_path,
        paths={},
    )
    copied = result.to_dataframe()
    copied.iloc[0, 0] = 3.0
    assert result.data.iloc[0, 0] == 1.0
    with pytest.raises(ValueError, match="provenance"):
        result.train_test_split()


def test_feature_split_retains_verified_values_and_restricts_membership(
    tmp_path, cohorts
):
    from meganorm.API import Config, Pipeline

    for cohort in cohorts:
        cohort.units = {"age": "years"}
    source = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts)
    before = source.data.copy(deep=True)
    saved = {str(p): p.read_bytes() for p in source.paths.values() if p.is_file()}
    train, test = source.train_test_split(train_fraction=0.75, stratify=["site", "sex"])
    assert len(train.data) == 18 and len(test.data) == 6
    assert not set(train.data.index) & set(test.data.index)
    assert set(train.data.index) | set(test.data.index) == set(source.data.index)
    assert not train._provenance.overlaps(test._provenance)
    assert (
        train._provenance._participant_keys | test._provenance._participant_keys
        == source._provenance._participant_keys
    )
    for part in (train, test):
        pd.testing.assert_frame_equal(part.data, source.data.loc[part.data.index])
        assert part.recipe == source.recipe and part.units == source.units
        assert part.paths == source.paths
        assert (
            set(part.manifest.participant_id)
            == set(part.processing.index)
            == set(part.data.index)
        )
        part._provenance.validate(part.data, part.feature_names, part.data.columns)
        assert set(part.data.site) == set(source.data.site)
        assert set(part.data.sex) == set(source.data.sex)
        assert part.summary["participants"] == len(part.data)
    again, _ = source.train_test_split(train_fraction=0.75, stratify=["site", "sex"])
    assert again.data.index.equals(train.data.index)
    train.data.iloc[0, train.data.columns.get_loc("age")] += 1
    with pytest.raises(ValueError, match="changed"):
        train.train_test_split(train_fraction=0.5)
    pd.testing.assert_frame_equal(source.data, before)
    assert saved == {
        str(p): p.read_bytes() for p in source.paths.values() if p.is_file()
    }
    # Dataset aliases must not place recordings of one person in both subsets.
    alias = copy.deepcopy(cohorts[0])
    alias.name = "same_people"
    alias.task = "followup"
    for folder in alias.root.iterdir():
        if folder.is_dir():
            (folder / f"{folder.name}_followup.fif").touch()
    repeated = Pipeline(
        config=Config(), output_dir=tmp_path / "repeated", progress=False
    ).run([cohorts[0], alias])
    with pytest.raises(ValueError, match="one row per known participant"):
        repeated.train_test_split()


@pytest.mark.parametrize("change", ["value", "identity", "columns", "rare_group"])
def test_feature_split_cannot_revalidate_edits_or_hide_unsupported_groups(
    tmp_path, change
):
    from sharing.test_share import features

    source = features(tmp_path)
    if change == "value":
        source.data.iloc[0, source.data.columns.get_loc("roi")] += 1
    elif change == "identity":
        source.data.index = source.data.index.map(lambda x: x + "changed")
    elif change == "columns":
        source.data = source.data.drop(columns="weight")
    with pytest.raises(ValueError):
        source.train_test_split(
            stratify=["site", "sex", "age"] if change == "rare_group" else ["site"]
        )
