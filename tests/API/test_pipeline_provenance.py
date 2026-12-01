"""End-to-end provenance uses real orchestration and local modeling."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from pcntoolkit import BLR

from meganorm.API import Config, Dataset, Pipeline, NormativeModel, Share

FEATURE = "Exponent____MEG001"


def dataset(tmp_path, name, *, site="A", count=12, offset=0):
    root = tmp_path / name
    for i in range(count):
        subject = f"{i + offset:03d}"
        folder = root / subject
        folder.mkdir(parents=True)
        (folder / f"{subject}_rest.fif").touch()
    pd.DataFrame(
        {
            "participant_id": [f"{i + offset:03d}" for i in range(count)],
            "age": [20 + i * 2 for i in range(count)],
            "sex": ["F", "M"] * (count // 2),
            "site": site,
        }
    ).to_csv(root / "participants.tsv", sep="\t", index=False)
    return Dataset(
        name=name,
        root=root,
        task="rest",
        extension=".fif",
        device="MEGIN",
        demographics="participants.tsv",
    )


def worker(info, *, participant_id, config_path, temp_dir):
    # Keep the slow recording reader mocked; real discovery/join/report/fit run.
    assert participant_id == info["recording_paths"][0].parent.name
    pd.DataFrame(
        {
            FEATURE: [
                1 + int(participant_id) / 100 + 0.03 * math.sin(int(participant_id))
            ],
            "scanner": ["MEGIN"],
        },
        index=[participant_id],
    ).to_csv(temp_dir / f"{participant_id}.csv")


@pytest.fixture
def cohorts(tmp_path, monkeypatch):
    from meganorm.API import pipeline

    monkeypatch.setattr(pipeline, "process_participant", worker)
    return [
        dataset(tmp_path, "one", site="site_a"),
        dataset(tmp_path, "two", site="site_b"),
    ]


def test_two_cohorts_preserve_source_ids_sites_and_private_output_paths(
    tmp_path, cohorts
):
    result = Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
        cohorts
    )
    assert result.data.index.is_unique
    assert result.data.index[0] == "one::000"
    assert result.data.index[12] == "two::000"
    assert result.data.loc["two::000", "source_participant_id"] == "000"
    assert result.data.groupby("dataset").size().to_dict() == {"one": 12, "two": 12}
    assert result.data.groupby("dataset").site.first().to_dict() == {
        "one": "site_a",
        "two": "site_b",
    }
    assert len(set(result.processing.feature_path)) == 24
    assert all(Path(path).exists() for path in result.processing.feature_path)
    assert len(result.recipe.to_dict()["input_profiles"]) == 1
    assert '"one"' not in json.dumps(result.recipe.to_dict())
    assert str(tmp_path) not in json.dumps(result.recipe.to_dict())


def test_failed_cohort_is_visible_with_continue(tmp_path, cohorts, monkeypatch):
    from meganorm.API import pipeline

    def sometimes(info, **kwargs):
        if info["dataset"] == "two":
            raise RuntimeError("bad recording")
        worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", sometimes)
    result = Pipeline(
        config=Config(),
        output_dir=tmp_path / "out",
        on_error="continue",
        progress=False,
    ).run(cohorts)
    assert result.data.dataset.unique().tolist() == ["one"]
    assert result.summary["datasets"]["two"]["failed"] == 12
    assert result.summary["datasets"]["two"]["collected"] == 0
    assert result.summary["failed"] == 12


def test_schema_conflict_is_fatal_even_with_continue(tmp_path, cohorts, monkeypatch):
    from meganorm.API import pipeline

    def inconsistent(info, **kwargs):
        worker(info, **kwargs)
        if info["dataset"] == "two":
            path = kwargs["temp_dir"] / f"{kwargs['participant_id']}.csv"
            path.write_text(path.read_text().replace(FEATURE, "Offset____MEG001"))

    monkeypatch.setattr(pipeline, "process_participant", inconsistent)
    with pytest.raises(ValueError, match="schema|feature columns"):
        Pipeline(
            config=Config(),
            output_dir=tmp_path / "out",
            on_error="continue",
            progress=False,
        ).run(cohorts)


def test_single_dataset_schema_conflict_is_fatal_with_continue(
    tmp_path, cohorts, monkeypatch
):
    from meganorm.API import pipeline

    def inconsistent(info, **kwargs):
        worker(info, **kwargs)
        if kwargs["participant_id"] == "001":
            path = kwargs["temp_dir"] / "001.csv"
            path.write_text(path.read_text().replace(FEATURE, "Offset____MEG001"))

    monkeypatch.setattr(pipeline, "process_participant", inconsistent)
    with pytest.raises(ValueError, match="schema|feature columns"):
        Pipeline(
            config=Config(),
            output_dir=tmp_path / "out",
            on_error="continue",
            progress=False,
        ).run(cohorts[0])


def fit_model(tmp_path, features, **fit_kwargs):
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "model",
        save_plots=False,
        evaluate=False,
        save_models=False,
    )
    results = model.fit(
        features, responses=[FEATURE], train_fraction=None, **fit_kwargs
    )
    return model, results


def test_fitted_model_owns_recipe_and_independent_config(tmp_path, cohorts):
    config = Config()
    run = Pipeline(config=config, output_dir=tmp_path / "features", progress=False)
    features = run.run(cohorts)
    assert features.recipe is not None
    model, results = fit_model(tmp_path, features)
    assert model.is_fitted
    assert model._backend is results.model
    assert model.recipe == results.recipe == features.recipe
    before = model.recipe.sha256
    run.config.cutoffFreqLow = 5.0
    copied_config = model.config
    copied_config.freq_bands["Alpha"] = (9, 12)
    assert model.config.cutoffFreqLow == 1.0
    assert model.config.freq_bands["Alpha"] == (8, 13)
    assert model.recipe.sha256 == before
    assert len(results.participants) == 24
    assert not model.estimator.is_fitted


def test_edited_features_fail_before_model_output(tmp_path, cohorts):
    features = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts[0])
    features.data.iloc[0, features.data.columns.get_loc(FEATURE)] = 99
    with pytest.raises(ValueError, match="changed"):
        fit_model(tmp_path, features)
    assert not (tmp_path / "model").exists()


def test_reordered_features_and_explicit_compatible_test_are_supported(
    tmp_path, cohorts
):
    train = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts[0])
    train.data = train.data.iloc[::-1]
    other = dataset(tmp_path, "heldout", site="site_a", offset=100)
    heldout = Pipeline(
        config=Config(), output_dir=tmp_path / "heldout_features", progress=False
    ).run(other)
    model, results = fit_model(tmp_path, train, test_data=heldout)
    assert model.recipe == train.recipe
    assert results.predictions.index.tolist() == heldout.data.index.tolist()


def test_incompatible_test_recipe_is_rejected_before_fitting(tmp_path, cohorts):
    train = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts[0])
    other = dataset(tmp_path, "heldout", site="site_a", offset=100)
    heldout = Pipeline(
        config=Config(cutoffFreqLow=2.0),
        output_dir=tmp_path / "heldout_features",
        progress=False,
    ).run(other)
    with pytest.raises(ValueError, match="recipe|provenance"):
        fit_model(tmp_path, train, test_data=heldout)
    assert not (tmp_path / "model").exists()


def test_pipeline_snapshot_precedes_worker_mutation(tmp_path, cohorts, monkeypatch):
    from meganorm.API import pipeline

    run = Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False)

    def mutate(info, **kwargs):
        run.config.cutoffFreqLow = 9.0
        worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", mutate)
    result = run.run(cohorts[0])
    assert result.recipe.to_dict()["config"]["cutoffFreqLow"] == 1.0


def test_failed_dataset_profile_does_not_become_training_profile(
    tmp_path, cohorts, monkeypatch
):
    from meganorm.API import pipeline

    cohorts[1].line_freq = 60

    def sometimes(info, **kwargs):
        if info["dataset"] == "two":
            raise RuntimeError("bad recording")
        worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", sometimes)
    result = Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
        cohorts
    )
    assert [p["line_freq"] for p in result.recipe.to_dict()["input_profiles"]] == [50]


def test_incompatible_later_erp_input_does_not_delete_existing_outputs(
    tmp_path, cohorts
):
    out = tmp_path / "out"
    (out / "datasets").mkdir(parents=True)
    marker = out / "datasets" / "keep.txt"
    marker.write_text("prior result")
    for cohort in cohorts:
        cohort.device = None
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
    with pytest.raises(ValueError, match="erp_events"):
        Pipeline(config=config, output_dir=out, progress=False).run(cohorts)
    assert marker.read_text() == "prior result"


def test_model_drop_and_split_retains_recipe(tmp_path, cohorts, monkeypatch):
    from meganorm.API import pipeline

    def missing(info, **kwargs):
        worker(info, **kwargs)
        if kwargs["participant_id"] == "000":
            pd.DataFrame(
                {FEATURE: [float("nan")], "scanner": ["MEGIN"]}, index=["000"]
            ).to_csv(kwargs["temp_dir"] / "000.csv")

    monkeypatch.setattr(pipeline, "process_participant", missing)
    features = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts)
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "model",
        save_plots=False,
        evaluate=False,
        save_models=False,
        missing="drop",
    )
    results = model.fit(features, responses=[FEATURE], train_fraction=0.75)
    assert model.recipe == features.recipe == results.recipe
    assert results.summary["excluded"] == 2
    assert set(
        results.participants.index[results.participants.split == "excluded"]
    ) == {"one::000", "two::000"}


def test_single_and_combined_runs_detect_known_participant_overlap(tmp_path, cohorts):
    train = Pipeline(
        config=Config(), output_dir=tmp_path / "combined", progress=False
    ).run(cohorts)
    heldout = Pipeline(
        config=Config(), output_dir=tmp_path / "single", progress=False
    ).run(cohorts[0])
    with pytest.raises(ValueError, match="overlap"):
        fit_model(tmp_path, train, test_data=heldout)
    assert not (tmp_path / "model").exists()


def test_stopped_multi_run_reports_unattempted_cohorts(tmp_path, cohorts, monkeypatch):
    from meganorm.API import pipeline

    def fail(info, **kwargs):
        raise RuntimeError("recording failure")

    monkeypatch.setattr(pipeline, "process_participant", fail)
    with pytest.raises(RuntimeError, match="recording failure"):
        Pipeline(
            config=Config(),
            output_dir=tmp_path / "out",
            on_error="raise",
            progress=False,
        ).run(cohorts)
    summary = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    assert summary["discovered"] == 24
    assert summary["datasets"]["two"]["attempted"] == 0
    assert summary["datasets"]["two"]["status"] == "not_started"


@pytest.mark.parametrize("multiple", [False, True])
def test_unowned_dataset_directory_is_never_deleted(tmp_path, cohorts, multiple):
    out = tmp_path / "out"
    sentinel = out / "datasets" / "archive" / "keep.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("unrelated data")
    source = cohorts if multiple else cohorts[0]
    try:
        Pipeline(config=Config(), output_dir=out, progress=False).run(source)
    except ValueError:
        # Refusing an unowned destination is also safe.
        pass
    assert sentinel.read_text() == "unrelated data"


def test_child_dataset_mutation_cannot_change_snapshotted_execution(
    tmp_path, cohorts, monkeypatch
):
    from meganorm.API import pipeline

    def mutate(info, **kwargs):
        if info["dataset"] == "one":
            cohorts[1].line_freq = 60
        worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", mutate)
    result = Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
        cohorts
    )
    second = result.manifest.loc[result.manifest.dataset == "two"]
    assert second.line_freq.unique().tolist() == [50]
    assert [p["line_freq"] for p in result.recipe.to_dict()["input_profiles"]] == [50]


def test_captured_manifest_is_not_rediscovered_between_cohorts(
    tmp_path, cohorts, monkeypatch
):
    from meganorm.API import pipeline

    def add_recording(info, **kwargs):
        if info["dataset"] == "one":
            extra = cohorts[1].root / "999"
            extra.mkdir(exist_ok=True)
            (extra / "999_rest.fif").touch()
        worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", add_recording)
    result = Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
        cohorts
    )
    assert len(result.data) == 24
    assert "two::999" not in result.data.index


def test_inferred_devices_are_recorded_and_not_deduplicated(tmp_path, cohorts):
    for cohort in cohorts:
        cohort.device = None
    for path in cohorts[1].root.rglob("*.fif"):
        directory = path.with_suffix(".ds")
        path.unlink()
        directory.mkdir()
    cohorts[1].extension = ".ds"
    result = Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
        cohorts
    )
    assert {p["device"] for p in result.recipe.to_dict()["input_profiles"]} == {
        "MEGIN",
        "CTF",
    }


def test_empty_rest_feature_schema_is_fatal_with_continue(
    tmp_path, cohorts, monkeypatch
):
    from meganorm.API import pipeline

    def empty(info, **kwargs):
        if kwargs["participant_id"] == "001":
            pd.DataFrame({"scanner": ["MEGIN"]}, index=["001"]).to_csv(
                kwargs["temp_dir"] / "001.csv"
            )
        else:
            worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", empty)
    with pytest.raises(ValueError, match="features|schema"):
        Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
            cohorts[0]
        )


def test_rejected_cross_cohort_schema_is_not_reported_collected(
    tmp_path, cohorts, monkeypatch
):
    from meganorm.API import pipeline

    def changed(info, **kwargs):
        worker(info, **kwargs)
        if info["dataset"] == "two":
            path = kwargs["temp_dir"] / f"{kwargs['participant_id']}.csv"
            path.write_text(path.read_text().replace(FEATURE, "Offset____MEG001"))

    monkeypatch.setattr(pipeline, "process_participant", changed)
    with pytest.raises(ValueError, match="schema"):
        Pipeline(config=Config(), output_dir=tmp_path / "out", progress=False).run(
            cohorts
        )
    summary = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    assert summary["datasets"]["two"]["collected"] == 0
    assert summary["datasets"]["two"]["status"] == "rejected"


def test_added_custom_fit_identity_is_not_certified(tmp_path, cohorts):
    features = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts[0])
    features.data["alias"] = [f"new_{i}" for i in range(len(features.data))]
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        participant_id="alias",
        output_dir=tmp_path / "model",
        save_plots=False,
        evaluate=False,
        save_models=False,
    )
    with pytest.raises(ValueError, match="provenance|identity|changed"):
        model.fit(features, responses=[FEATURE], train_fraction=None)
    assert not (tmp_path / "model").exists()


def test_disjoint_explicit_cohorts_can_use_same_local_numbering(tmp_path, cohorts):
    cohorts[1] = dataset(tmp_path, "evaluation", site="site_a")
    train = Pipeline(
        config=Config(), output_dir=tmp_path / "train_features", progress=False
    ).run(cohorts[0])
    heldout = Pipeline(
        config=Config(), output_dir=tmp_path / "test_features", progress=False
    ).run(cohorts[1])
    model, results = fit_model(tmp_path, train, test_data=heldout)
    assert len(results.participants) == 24
    assert results.participants.index.is_unique
    assert set(results.train.subject_ids.values).isdisjoint(
        results.test.subject_ids.values
    )
    assert model._fit_provenance.evaluation is heldout._provenance


def test_fitted_model_preserves_private_observed_roles(tmp_path, cohorts):
    features = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts)
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "model",
        save_plots=False,
        evaluate=False,
        save_models=False,
    )
    results = model.fit(features, responses=[FEATURE], train_fraction=0.75)
    roles = tuple((str(i), row.split) for i, row in results.participants.iterrows())
    results.participants["split"] = "changed"
    assert model._fit_provenance.roles == roles


def test_two_dataset_pipeline_model_export_load_and_predict(tmp_path, cohorts):
    import numpy as np

    for cohort in cohorts:
        cohort.units = {"age": "years"}
    features = Pipeline(
        config=Config(), output_dir=tmp_path / "features", progress=False
    ).run(cohorts)
    model, _ = fit_model(tmp_path, features)
    assert features.units["age"] == model.units["age"] == "years"
    bundle = Share.export(
        model,
        output_dir=tmp_path / "bundle",
        model_id="test/pipeline",
        version="0.1.0",
        metadata=dict(
            title="Synthetic reference",
            description="Test",
            authors=["Test group"],
            license="CC-BY-4.0",
        ),
        metadata_reviewed=True,
    )
    loaded = Share.load(bundle)
    np.testing.assert_allclose(
        loaded.predict(features).z_scores,
        model.predict(features).z_scores,
        rtol=1e-6,
        atol=1e-8,
    )
    assert loaded.recipe == model.recipe
    assert loaded.manifest.responses[0].unit == "1"
