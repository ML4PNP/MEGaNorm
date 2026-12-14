"""End-to-end provenance uses real orchestration and local modeling."""

import json
from pathlib import Path

import pandas as pd
import pytest
from pcntoolkit import BLR

from meganorm.API import Config, Pipeline, NormativeModel, Share

from support.pipeline import FEATURE, dataset, worker


@pytest.mark.parametrize("explicit_sites", [False, True])
def test_identical_profiles_keep_acquisition_sites_in_hbr_input(
    tmp_path, monkeypatch, explicit_sites
):
    from pcntoolkit import HBR, NormativeModel as Native
    from meganorm.API import pipeline

    monkeypatch.setattr(pipeline, "process_participant", worker)
    datasets = [dataset(tmp_path, name) for name in ("SiteA", "SiteB")]
    expected = {}
    for cohort in datasets:
        path = cohort.demographics
        table = pd.read_csv(path, sep="\t", dtype={"participant_id": str})
        labels = (
            [f"{cohort.name}_{i % 2}" for i in range(len(table))]
            if explicit_sites
            else [cohort.name] * len(table)
        )
        expected.update(
            zip((f"{cohort.name}::{i}" for i in table.participant_id), labels)
        )
        if explicit_sites:
            table["site"] = labels
        else:
            table = table.drop(columns="site")
        table.to_csv(path, sep="\t", index=False)
    features = Pipeline(config=Config(), output_dir=tmp_path / "features").run(datasets)
    assert len(features.recipe.to_dict()["input_profiles"]) == 1
    assert features.data.site.to_dict() == expected
    prepared = []

    class PreparedInput(Exception):
        pass

    def capture(self, train):
        prepared.append(train)
        raise PreparedInput

    monkeypatch.setattr(Native, "fit", capture)
    model = NormativeModel(
        estimator=HBR(),
        covariates=["age"],
        batch_effects=["site"],
        output_dir=tmp_path / "model",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    with pytest.raises(PreparedInput):
        model.fit(features, responses=[FEATURE], train_fraction=None)
    train = prepared[0]
    labels = train.batch_effects.sel(batch_effect_dims="site").values.astype(str)
    assert dict(zip(train.subject_ids.values.astype(str), labels)) == expected
    assert set(labels) == (
        {"SiteA_0", "SiteA_1", "SiteB_0", "SiteB_1"}
        if explicit_sites
        else {"SiteA", "SiteB"}
    )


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
        participant_id_column="alias",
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


@pytest.fixture(scope="module")
def replay_model(tmp_path_factory):
    from pcntoolkit import HBR
    from meganorm.API import pipeline

    root = tmp_path_factory.mktemp("replay-reference")
    datasets = [
        dataset(root, "one", site="site_a"),
        dataset(root, "two", site="site_b"),
    ]
    for cohort in datasets:
        cohort.units = {"age": "years"}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "process_participant", worker)
        features = Pipeline(
            config=Config(), output_dir=root / "features", progress=False
        ).run(datasets)
    model = NormativeModel(
        estimator=HBR(cores=1, chains=2, draws=20, tune=20, progressbar=False),
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=root / "model",
        save_plots=False,
        save_models=False,
        evaluate=False,
    )
    model.fit(features, responses=[FEATURE], train_fraction=None)
    bundle = Share.export(
        model,
        output_dir=root / "bundle",
        model_id="test/replay",
        version="0.1.0",
        metadata=dict(
            title="Synthetic replay",
            description="Test",
            authors=["Test group"],
            license="CC-BY-4.0",
        ),
        metadata_reviewed=True,
    )
    return model, bundle


def test_original_and_loaded_configs_replay_multiple_cohorts(
    tmp_path, cohorts, replay_model
):
    import copy
    import numpy as np

    original, bundle = replay_model
    loaded = Share.load(bundle)
    before = bundle.path.read_bytes()
    for cohort in cohorts:
        cohort.units = {"age": "years"}
        cohort.device = None
    results = []
    for i, config in enumerate(
        [copy.deepcopy(original.config), loaded.config.model_copy(deep=True)]
    ):
        assert "_pipeline_contract" not in config.model_dump()
        assert "_pipeline_contract" not in config.model_dump_json()
        result = Pipeline(
            config=config, output_dir=tmp_path / f"replayed_{i}", progress=False
        ).run(cohorts)
        assert result.data.groupby("dataset").size().to_dict() == {"one": 12, "two": 12}
        results.append(result)
    pd.testing.assert_frame_equal(results[0].data, results[1].data)
    np.testing.assert_allclose(
        original.predict(results[0]).z_scores,
        loaded.predict(results[1]).z_scores,
        rtol=1e-6,
        atol=1e-8,
    )
    subset = Pipeline(
        config=loaded.config, output_dir=tmp_path / "subset", progress=False
    ).run(cohorts[1])
    assert len(subset.data) == 12
    assert bundle.path.read_bytes() == before
    assert original.recipe == loaded.recipe


@pytest.mark.parametrize(
    "problem,match",
    [
        ("science", "config.cutoffFreqLow"),
        ("runtime", "runtime.numpy"),
        ("units", "units"),
        ("profile", "device"),
        ("covariate", "finite real"),
    ],
)
def test_replay_preflight_rejects_all_cohorts_before_touching_outputs(
    tmp_path,
    cohorts,
    replay_model,
    monkeypatch,
    problem,
    match,
):
    from meganorm.API import pipeline, _provenance

    config = replay_model[0].config
    for cohort in cohorts:
        cohort.units = {"age": "years"}
    if problem == "science":
        config.cutoffFreqLow = 2
    elif problem == "runtime":
        runtime = _provenance._runtime()
        monkeypatch.setattr(
            _provenance, "_runtime", lambda: {**runtime, "numpy": "0.0.0"}
        )
    elif problem == "units":
        cohorts[1].units = {}
    elif problem == "profile":
        cohorts[1].device = "BTI"
    else:
        path = cohorts[1].root / "participants.tsv"
        frame = pd.read_csv(path, sep="\t", dtype={"participant_id": str})
        frame["age"] = "not_numeric"
        frame.to_csv(path, sep="\t", index=False)
    output = tmp_path / "out"
    sentinel = output / "Features" / "all_features.csv"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("previous results")
    monkeypatch.setattr(
        pipeline,
        "process_participant",
        lambda *a, **k: pytest.fail("Worker called before preflight"),
    )
    with pytest.raises(ValueError, match=match):
        Pipeline(
            config=config, output_dir=output, on_error="continue", progress=False
        ).run(cohorts)
    assert sentinel.read_text() == "previous results"
    assert list(output.iterdir()) == [sentinel.parent]


def test_pipeline_revalidation_preserves_config_contract(
    tmp_path, cohorts, replay_model
):
    runner = Pipeline(
        config=replay_model[0].config, output_dir=tmp_path / "out", progress=False
    )
    runner.config = Config(cutoffFreqLow=2)
    with pytest.raises(ValueError, match="config.cutoffFreqLow"):
        runner.run(cohorts)
    assert not runner.output_dir.exists()


def test_replay_rejects_late_schema_with_failure_reports(
    tmp_path, cohorts, replay_model, monkeypatch
):
    from meganorm.API import pipeline

    for cohort in cohorts:
        cohort.units = {"age": "years"}
    for multiple in (False, True):

        def inconsistent(info, **kwargs):
            worker(info, **kwargs)
            if (
                info["dataset"] == "two"
                if multiple
                else kwargs["participant_id"] == "001"
            ):
                path = kwargs["temp_dir"] / f"{kwargs['participant_id']}.csv"
                path.write_text(path.read_text().replace(FEATURE, "Offset____MEG001"))

        monkeypatch.setattr(pipeline, "process_participant", inconsistent)
        output = tmp_path / ("multiple" if multiple else "single")
        with pytest.raises(ValueError, match="feature schema|feature columns"):
            Pipeline(
                config=replay_model[0].config,
                output_dir=output,
                progress=False,
                on_error="continue",
            ).run(cohorts if multiple else cohorts[0])
        summary = json.loads((output / "run_summary.json").read_text())
        processing = pd.read_csv(output / "processing.csv")
        assert summary["collected"] == summary["succeeded"] == 0
        assert summary["status"] == "rejected"
        assert not processing.status.isin(["success", "partial"]).any()


def test_replay_allows_new_sites_but_prediction_still_requires_calibration(
    tmp_path, cohorts, replay_model
):
    for cohort in cohorts:
        cohort.units = {"age": "years"}
        path = cohort.root / "participants.tsv"
        frame = pd.read_csv(path, sep="\t", dtype={"participant_id": str})
        frame["site"] = "new_site"
        frame.to_csv(path, sep="\t", index=False)
    model = replay_model[0]
    result = Pipeline(
        config=model.config, output_dir=tmp_path / "out", progress=False
    ).run(cohorts)
    assert set(result.data.site) == {"new_site"}
    with pytest.raises(ValueError, match="Unknown batch"):
        model.predict(result)


def test_source_replay_verifies_bindings_and_isolates_template_derivatives(
    tmp_path, cohorts, monkeypatch
):
    import shutil
    from meganorm.API import pipeline

    template = tmp_path / "reference_template"
    template.mkdir()
    (template / "template.dat").write_bytes(b"public template fixture")
    atlas = tmp_path / "reference.annot"
    atlas.write_bytes(b"public atlas fixture")
    config = Config(
        apply_source_localization=True,
        apply_mri_template=True,
        freesurfer_template_path=str(template),
        parcellation_parc=None,
        parcellation_annot_fname=atlas,
    )
    features = Pipeline(
        config=config, output_dir=tmp_path / "reference", progress=False
    ).run(cohorts)
    model, _ = fit_model(tmp_path, features)
    bundle = Share.export(
        model,
        output_dir=tmp_path / "bundle",
        model_id="test/source",
        version="0.1.0",
        metadata=dict(
            title="Synthetic source",
            description="Test",
            authors=["Test group"],
            license="CC-BY-4.0",
        ),
        metadata_reviewed=True,
        resources={
            key: dict(identifier=key, version="1", citations=[])
            for key in model.recipe.to_dict()["resources"]
        },
    )
    loaded = Share.load(bundle)
    local_template = tmp_path / "local_template"
    shutil.copytree(template, local_template)
    local_atlas = tmp_path / "local.annot"
    shutil.copyfile(atlas, local_atlas)
    config = loaded.config
    config.freesurfer_template_path = str(local_template)
    config.parcellation_annot_fname = local_atlas
    config.freesurfer_home = "/local/freesurfer"
    config.freesurfer_license = "/local/license.txt"
    worker_paths = set()

    def source_worker(info, **kwargs):
        actual = Path(Config.load(str(kwargs["config_path"])).freesurfer_template_path)
        assert actual not in {template, local_template}
        (actual / f"{kwargs['participant_id']}_derived.txt").write_text(
            "local derivative"
        )
        worker_paths.add(actual)
        worker(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", source_worker)
    result = Pipeline(
        config=config, output_dir=tmp_path / "replay", progress=False
    ).run(cohorts)
    assert len(result.data) == 24 and len(worker_paths) == 2
    assert [p.name for p in template.iterdir()] == ["template.dat"]
    assert [p.name for p in local_template.iterdir()] == ["template.dat"]
    assert result.recipe == loaded.recipe
    assert loaded.config.freesurfer_template_path is None
    assert Share.validate(bundle).valid
    monkeypatch.setattr(
        pipeline,
        "process_participant",
        lambda *a, **k: pytest.fail("Invalid resource reached worker"),
    )
    for issue in ("content", "missing", "symlink"):
        if issue == "content":
            local_atlas.write_bytes(b"wrong")
        elif issue == "missing":
            local_atlas.unlink()
        else:
            local_atlas.symlink_to(atlas)
        output = tmp_path / f"reject_{issue}"
        with pytest.raises(ValueError, match="resources"):
            Pipeline(
                config=config.model_copy(deep=True), output_dir=output, progress=False
            ).run(cohorts)
        assert not output.exists()
    local_atlas.unlink()
    shutil.copyfile(atlas, local_atlas)

    def changing_resource(info, **kwargs):
        source_worker(info, **kwargs)
        local_atlas.write_bytes(b"changed during processing")

    monkeypatch.setattr(pipeline, "process_participant", changing_resource)
    output = tmp_path / "changed_during_run"
    with pytest.raises(ValueError, match="resources"):
        Pipeline(config=config, output_dir=output, progress=False).run(cohorts)
    summary = json.loads((output / "run_summary.json").read_text())
    assert summary["collected"] == 0 and summary["status"] == "rejected"


def test_executor_completion_order_preserves_cohort_results(tmp_path, cohorts):
    from contextlib import contextmanager
    from meganorm.API import Executor

    completed = []

    class ReverseExecutor(Executor):
        @contextmanager
        def execute(self, records, *, worker, config_path, temp_dir):
            for info in reversed(records):
                participant = info["participant_id"]
                worker(
                    info,
                    participant_id=participant,
                    config_path=config_path,
                    temp_dir=temp_dir,
                )
                completed.append((info["dataset"], participant))

            yield lambda info: None

    serial = Pipeline(config=Config(), output_dir=tmp_path / "serial").run(cohorts)
    result = Pipeline(config=Config(), output_dir=tmp_path / "custom").run(
        cohorts, executor=ReverseExecutor()
    )
    for dataset in cohorts:
        original = serial.manifest.loc[
            serial.manifest.dataset == dataset.name, "source_participant_id"
        ]
        assert [p for name, p in completed if name == dataset.name] == list(
            original[::-1]
        )
    pd.testing.assert_frame_equal(result.data, serial.data)
    pd.testing.assert_series_equal(result.processing.status, serial.processing.status)
    assert result.feature_names == serial.feature_names
    assert result.recipe.to_dict() == serial.recipe.to_dict()
