import json
from pathlib import Path
import pandas as pd
import pytest
from meganorm.API.datasets import Dataset
from meganorm.utils.IO import Config


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "data"
    for subject in ["001", "002"]:
        path = root / subject / f"{subject}_rest.fif"
        path.parent.mkdir(parents=True)
        path.touch()
    (root / "participants.tsv").write_text("participant_id\tage\n001\t20\n002\t30\n")
    return Dataset(
        name="cohort",
        root=root,
        task="rest",
        extension=".fif",
        demographics="participants.tsv",
    )


def write_features(info, *, participant_id, config_path, temp_dir):
    pd.DataFrame(
        {
            "OriginalPSD_Canonical_Relative_Power__Alpha__MEG001": [0.2],
            "scanner": ["MEGIN"],
        },
        index=[participant_id],
    ).to_csv(temp_dir / f"{participant_id}.csv")


@pytest.mark.unit
def test_pipeline_collects_features_and_reports_without_changing_config(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    config = Config(apply_source_localization=False)
    run = pipeline.Pipeline(config=config, output_dir=tmp_path / "out", progress=False)
    config.which_meg_session = 10
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    result = run.run(cohort)
    assert result.data.index.tolist() == ["001", "002"]
    assert result.data.age.tolist() == [20, 30]
    assert result.feature_names == (
        "OriginalPSD_Canonical_Relative_Power__Alpha__MEG001",
    )
    assert result.summary["succeeded"] == 2
    assert result.processing.status.tolist() == ["success", "success"]
    assert all(p.exists() for p in result.paths.values())
    assert Config.load(str(result.paths["config"])).which_meg_session == 0
    with pytest.warns(UserWarning, match="removed before rerun"):
        repeated = run.run(cohort)
    assert repeated.summary["succeeded"] == 2


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_mode",
    ["exception", "after_csv", "wrong_id", "two_rows", "unreadable"],
)
def test_pipeline_continue_never_collects_failed_files(
    tmp_path, cohort, monkeypatch, bad_mode
):
    from meganorm.API import pipeline

    def process(info, **kwargs):
        if kwargs["participant_id"] == "001":
            return write_features(info, **kwargs)
        path = kwargs["temp_dir"] / "002.csv"
        if bad_mode == "after_csv":
            write_features(info, **kwargs)
        if bad_mode in ["exception", "after_csv"]:
            raise RuntimeError("failed participant")
        if bad_mode == "wrong_id":
            pd.DataFrame({"f__x": [1]}, index=["wrong"]).to_csv(path)
        if bad_mode == "two_rows":
            pd.DataFrame({"f__x": [1, 2]}, index=["002", "002"]).to_csv(path)
        if bad_mode == "unreadable":
            path.write_text("garbage")

    monkeypatch.setattr(pipeline, "process_participant", process)
    result = pipeline.Pipeline(
        config=Config(), output_dir=tmp_path / "out", on_error="continue"
    ).run(cohort)
    assert result.data.index.tolist() == ["001"]
    assert result.summary["failed"] == 1
    assert result.processing.loc["002", "status"] == "failed"
    assert not Path(result.processing.loc["002", "feature_path"]).exists()


@pytest.mark.unit
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_pipeline_stops_with_partial_report_and_preserves_exception(
    tmp_path, cohort, monkeypatch, error
):
    from meganorm.API import pipeline

    def fail(*args, **kwargs):
        raise error("stop")

    monkeypatch.setattr(pipeline, "process_participant", fail)
    with pytest.raises(error):
        pipeline.Pipeline(
            config=Config(), output_dir=tmp_path / "out", on_error="raise"
        ).run(cohort)
    report = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    assert report["attempted"] == 1 and report["succeeded"] == 0
    assert (tmp_path / "out" / "processing.csv").exists()


@pytest.mark.unit
def test_pipeline_all_failed_raises_even_with_continue(tmp_path, cohort, monkeypatch):
    from meganorm.API import pipeline

    def fail(*args, **kwargs):
        raise RuntimeError("bad")

    monkeypatch.setattr(pipeline, "process_participant", fail)
    with pytest.raises(RuntimeError, match="All"):
        pipeline.Pipeline(
            config=Config(), output_dir=tmp_path / "out", on_error="continue"
        ).run(cohort)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    [
        "missing_demo",
        "duplicate_datasets",
        "duplicate_ids",
        "bad_session",
        "input_output",
        "surfaces",
    ],
)
def test_pipeline_preflights_before_processing(tmp_path, cohort, monkeypatch, case):
    from meganorm.API import pipeline

    def forbidden(*args, **kwargs):
        pytest.fail("Processing started before preflight")

    monkeypatch.setattr(pipeline, "process_participant", forbidden)
    data = cohort
    output = tmp_path / "out"
    config = Config()
    if case == "missing_demo":
        (cohort.root / "participants.tsv").unlink()
    if case == "duplicate_datasets":
        data = [cohort, cohort]
    if case == "duplicate_ids":
        data = [
            cohort,
            Dataset(name="other", root=cohort.root, task="rest", extension=".fif"),
        ]
    if case == "bad_session":
        config.which_meg_session = 20
    if case == "input_output":
        output = cohort.root / "out"
    if case == "surfaces":
        config.apply_source_localization = True
    with pytest.raises((ValueError, FileNotFoundError)):
        pipeline.Pipeline(config=config, output_dir=output).run(data)
    assert not (output / "config.json").exists()


@pytest.mark.unit
def test_pipeline_routes_optional_derivatives(tmp_path, cohort, monkeypatch):
    from meganorm.API import pipeline

    def process(info, **kwargs):
        outputs = info["_outputs"]
        assert outputs.product_dir("Preprocessed_data") == (
            tmp_path / "out/Features/cohort/derivatives/Preprocessed_data"
        )
        write_features(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", process)
    pipeline.Pipeline(
        config=Config(save_preprocessed_data=True), output_dir=tmp_path / "out"
    ).run(cohort)


@pytest.mark.unit
def test_multiple_datasets_keep_optional_line_frequencies(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    root = tmp_path / "second"
    (root / "003").mkdir(parents=True)
    (root / "003" / "rest.fif").touch()
    other = Dataset(
        name="other", root=root, task="rest", extension=".fif", line_freq=None
    )

    def process(info, **kwargs):
        expected = 50 if info["dataset"] == "cohort" else None
        assert (
            info["line_freq"] is None
            if expected is None
            else type(info["line_freq"]) is int
        )
        write_features(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", process)
    result = pipeline.Pipeline(config=Config(), output_dir=tmp_path / "out").run(
        [cohort, other]
    )
    assert result.data.index.tolist() == ["cohort::001", "cohort::002", "other::003"]
    assert result.summary["succeeded"] == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    "family,options",
    [
        (
            "event",
            {
                "event_file_path": "events",
                "event_file_task": "event",
                "event_file_ending": ".tsv",
                "event_of_interest": 16,
            },
        ),
        (
            "annotation",
            {
                "annotation_path": "annotations",
                "annotaion_task_name": "bad",
                "annotation_ending": ".txt",
            },
        ),
        (
            "empty-room",
            {
                "empty_room_path": "empty",
                "empty_room_task": "empty",
                "empty_room_ending": ".fif",
            },
        ),
        ("position", {"pos_path": "headshape", "pos_file_ending": ".pos"}),
        ("transform", {"trans_path": "transforms"}),
    ],
)
def test_requested_auxiliary_matches_cannot_disappear(
    tmp_path, cohort, monkeypatch, family, options
):
    from meganorm.API import pipeline

    ds = Dataset(
        name="cohort", root=cohort.root, task="rest", extension=".fif", options=options
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Requested input vanished before processing")

    monkeypatch.setattr(pipeline, "process_participant", forbidden)
    with pytest.raises(FileNotFoundError, match=f"{family}.*cohort.*001"):
        pipeline.Pipeline(config=Config(), output_dir=tmp_path / "out").run(ds)
    assert not (tmp_path / "out").exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    "options",
    [
        {"event_file_path": "events"},
        {"event_of_interest": 16},
        {"annotation_path": "annotations"},
        {"empty_room_task": "empty"},
        {"pos_path": "headshape"},
    ],
)
def test_incomplete_auxiliary_options_fail_before_processing(tmp_path, cohort, options):
    from meganorm.API import pipeline

    ds = Dataset(
        name="cohort", root=cohort.root, task="rest", extension=".fif", options=options
    )
    with pytest.raises(ValueError, match="Incomplete.*cohort"):
        pipeline.Pipeline(config=Config(), output_dir=tmp_path / "out").run(ds)
    assert not (tmp_path / "out").exists()


@pytest.mark.unit
def test_rerun_clears_residual_outputs_and_uses_changed_cohort(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    residual = out / "Features/cohort/derivatives/Preprocessed_data/old.fif"
    residual.parent.mkdir(parents=True, exist_ok=True)
    residual.write_text("old preprocessing")
    unrelated = out / "research-notes.txt"
    unrelated.write_text("keep me")
    (cohort.root / "002" / "002_rest.fif").unlink()

    def new_features(info, **kwargs):
        # Cleanup and warning must precede processing.
        assert not residual.exists()
        assert not (out / "Features" / "cohort" / "participants" / "002.csv").exists()
        assert not (out / "Features" / "all_features.csv").exists()
        assert not (out / "features_with_demographics.csv").exists()
        assert Config.load(str(kwargs["config_path"])).save_preprocessed_data is False
        pd.DataFrame(
            {"feature__alpha": [0.8]}, index=[kwargs["participant_id"]]
        ).to_csv(kwargs["temp_dir"] / f'{kwargs["participant_id"]}.csv')

    monkeypatch.setattr(pipeline, "process_participant", new_features)
    with pytest.warns(UserWarning, match="removed before rerun"):
        result = pipeline.Pipeline(
            config=Config(save_preprocessed_data=False), output_dir=out
        ).run(cohort)
    assert result.data.index.tolist() == ["001"]
    assert result.data["feature__alpha"].tolist() == [0.8]
    assert result.manifest.participant_id.tolist() == ["001"]
    assert result.processing.index.tolist() == ["001"]
    assert unrelated.read_text() == "keep me"


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["raise", "continue"])
def test_failed_rerun_removes_previous_aggregate_tables(
    tmp_path, cohort, monkeypatch, mode
):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)

    def fail(*args, **kwargs):
        raise RuntimeError("rerun failure")

    monkeypatch.setattr(pipeline, "process_participant", fail)
    with pytest.warns(UserWarning, match="removed before rerun"):
        with pytest.raises(RuntimeError):
            pipeline.Pipeline(config=Config(), output_dir=out, on_error=mode).run(
                cohort
            )
    assert not (out / "Features" / "all_features.csv").exists()
    assert not (out / "features_with_demographics.csv").exists()
    assert not list((out / "Features" / "cohort" / "participants").glob("*.csv"))
    assert json.loads((out / "run_summary.json").read_text())["succeeded"] == 0


@pytest.mark.unit
def test_partial_rerun_does_not_collect_previous_successes(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)

    def process(info, **kwargs):
        if kwargs["participant_id"] == "002":
            raise RuntimeError("failed on rerun")
        write_features(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_participant", process)
    with pytest.warns(UserWarning, match="removed before rerun"):
        result = pipeline.Pipeline(
            config=Config(), output_dir=out, on_error="continue"
        ).run(cohort)
    assert result.data.index.tolist() == ["001"]
    assert result.processing.loc["002", "status"] == "failed"
    assert not (out / "Features" / "cohort" / "participants" / "002.csv").exists()


@pytest.mark.unit
def test_rerun_requires_new_participant_csv(tmp_path, cohort, monkeypatch):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    monkeypatch.setattr(pipeline, "process_participant", lambda *args, **kwargs: None)
    with pytest.warns(UserWarning, match="removed before rerun"):
        with pytest.raises(RuntimeError, match="All participants failed"):
            pipeline.Pipeline(config=Config(), output_dir=out, on_error="continue").run(
                cohort
            )
    assert json.loads((out / "run_summary.json").read_text())["succeeded"] == 0


@pytest.mark.unit
def test_preflight_failure_preserves_existing_run(tmp_path, cohort, monkeypatch):
    import warnings
    from meganorm.API import pipeline

    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    paths = [
        out / "config.json",
        out / "Features" / "all_features.csv",
        out / "run_summary.json",
    ]
    before = {p: p.read_bytes() for p in paths}
    cohort.demographics.unlink()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        with pytest.raises(FileNotFoundError):
            pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    assert not any(
        "removed before rerun" in str(w.message) or "overwritten" in str(w.message)
        for w in messages
    )
    assert {p: p.read_bytes() for p in paths} == before


@pytest.mark.unit
def test_warning_as_error_preserves_previous_run(tmp_path, cohort, monkeypatch):
    import warnings
    from meganorm.API import pipeline

    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    before = (out / "Features" / "all_features.csv").read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="removed before rerun"):
            pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    assert (out / "Features" / "all_features.csv").read_bytes() == before


@pytest.mark.unit
def test_cleanup_refuses_managed_directory_containing_inputs(
    tmp_path, cohort, monkeypatch
):
    import shutil
    from meganorm.API import pipeline

    out = tmp_path / "out"
    nested = out / "Features" / "input"
    shutil.copytree(cohort.root, nested)
    dataset = Dataset(name="nested", root=nested, task="rest", extension=".fif")
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    with pytest.raises(ValueError, match="managed output.*input"):
        pipeline.Pipeline(config=Config(), output_dir=out).run(dataset)
    assert (nested / "001" / "001_rest.fif").exists()


@pytest.mark.unit
def test_cleanup_unlinks_features_symlink_without_deleting_target(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    out.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    sentinel = external / "keep.txt"
    sentinel.write_text("keep")
    try:
        (out / "Features").symlink_to(external, target_is_directory=True)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip(
                "Windows symlink creation requires Developer Mode or privileges"
            )
        raise
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    with pytest.warns(UserWarning, match="removed before rerun"):
        pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    assert sentinel.read_text() == "keep"
    assert not (out / "Features").is_symlink()


@pytest.mark.unit
def test_each_participant_must_write_its_own_csv(tmp_path, cohort, monkeypatch):
    from meganorm.API import pipeline

    def process(info, **kwargs):
        if kwargs["participant_id"] == "001":
            write_features(info, **kwargs)
            premature = dict(kwargs, participant_id="002")
            write_features(info, **premature)

    monkeypatch.setattr(pipeline, "process_participant", process)
    result = pipeline.Pipeline(
        config=Config(), output_dir=tmp_path / "out", on_error="continue"
    ).run(cohort)
    assert result.data.index.tolist() == ["001"]
    assert result.processing.loc["002", "status"] == "failed"


@pytest.mark.unit
def test_cleanup_preserves_demographics_in_managed_directory(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    features = out / "Features"
    features.mkdir(parents=True)
    demo = features / "participants.tsv"
    demo.write_bytes(cohort.demographics.read_bytes())
    cohort.demographics = demo
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    with pytest.raises(ValueError, match="managed output.*input"):
        pipeline.Pipeline(config=Config(), output_dir=out).run(cohort)
    assert demo.exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    "field",
    [
        "freesurfer_template_path",
        "freesurfer_home",
        "freesurfer_license",
        "parcellation_annot_fname",
    ],
)
def test_cleanup_preserves_configured_input_paths(tmp_path, cohort, monkeypatch, field):
    from meganorm.API import pipeline

    out = tmp_path / "out"
    features = out / "Features"
    features.mkdir(parents=True)
    source = features / field
    if field in {"freesurfer_template_path", "freesurfer_home"}:
        source.mkdir()
        sentinel = source / "input.txt"
    else:
        sentinel = source
    sentinel.write_text("input data")
    settings = {field: source if field == "parcellation_annot_fname" else str(source)}
    if field == "freesurfer_template_path":
        settings.update(apply_source_localization=True, apply_mri_template=True)
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    with pytest.raises(ValueError, match="managed output.*input"):
        pipeline.Pipeline(config=Config(**settings), output_dir=out).run(cohort)
    assert sentinel.read_text() == "input data"


@pytest.mark.unit
def test_wrong_participant_annotations_fail_before_rerun_cleanup(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    annotations = tmp_path / "annotations"
    for participant in ["1001", "002"]:
        path = annotations / participant / "bad.txt"
        path.parent.mkdir(parents=True)
        path.touch()
    dataset = Dataset(
        name="cohort",
        root=cohort.root,
        task="rest",
        extension=".fif",
        options={
            "annotation_path": annotations,
            "annotaion_task_name": "bad",
            "annotation_ending": ".txt",
        },
    )
    out = tmp_path / "out"
    previous = out / "Features" / "all_features.csv"
    previous.parent.mkdir(parents=True)
    previous.write_text("previous features")

    def forbidden(*args, **kwargs):
        pytest.fail("Processing began with another participant's annotation file")

    monkeypatch.setattr(pipeline, "process_participant", forbidden)
    with pytest.raises(FileNotFoundError, match="annotation.*cohort.*001"):
        pipeline.Pipeline(config=Config(), output_dir=out).run(dataset)
    assert previous.read_text() == "previous features"


@pytest.fixture
def erp_cohort(tmp_path):
    import mne
    import numpy as np
    from meganorm.utils.erp import ERPEventSpec

    root = tmp_path / "erp_data"
    for subject, codes in [("001", [1, 2]), ("002", [1]), ("003", [])]:
        folder = root / subject
        folder.mkdir(parents=True)
        if not codes:
            (folder / f"{subject}_oddball_raw.fif").write_text("invalid recording")
            continue
        data = np.zeros((2, 400))
        for index, code in enumerate(codes):
            start = 100 + index * 100
            data[1, start : start + 3] = code
            data[0, start : start + 11] = (
                np.array([0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0]) * 1e-6
            )
        raw = mne.io.RawArray(
            data, mne.create_info(["Pz", "STI"], 100, ["eeg", "stim"]), verbose=False
        )
        raw.save(folder / f"{subject}_oddball_raw.fif", overwrite=True, verbose=False)
    (root / "participants.tsv").write_text(
        "participant_id\tage\n001\t20\n002\t30\n003\t40\n"
    )
    dataset = Dataset(
        name="erp",
        root=root,
        task="oddball",
        extension=".fif",
        demographics="participants.tsv",
        erp_events=ERPEventSpec(
            mode="stim", stim_channel="STI", event_id={"a": 1, "b": 2}
        ),
    )
    config = Config(
        analysis_type="erp",
        which_sensor="eeg",
        erp=dict(
            tmin=0,
            tmax=0.1,
            baseline=None,
            min_trials=1,
            components={
                "P": dict(
                    conditions=["a", "b"],
                    channels=["Pz"],
                    window=[0, 0.1],
                    polarity="pos",
                )
            },
        ),
        cutoffFreqLow=None,
        cutoffFreqHigh=None,
        rereference_method=None,
        apply_ica=False,
        eeg_var_threshold=None,
    )
    return dataset, config


def test_erp_cohort_outcomes_schema_and_isolated_reruns(
    tmp_path, erp_cohort, monkeypatch
):
    from meganorm.API import pipeline

    dataset, config = erp_cohort
    output = tmp_path / "out"
    (output / "Features").mkdir(parents=True)
    sentinel = output / "Features" / "all_features.csv"
    sentinel.write_text("existing rest results")
    monkeypatch.setattr(
        pipeline,
        "process_participant",
        lambda *a, **k: pytest.fail("rest worker entered"),
    )
    run = pipeline.Pipeline(config=config, output_dir=output, progress=False)
    result = run.run(dataset)
    assert result.data.index.tolist() == ["001", "002"]
    assert result.data.age.tolist() == [20, 30]
    assert len(result.feature_names) == 4
    assert result.processing.status.tolist() == ["success", "partial", "failed"]
    assert result.summary["succeeded"] == 1 and result.summary["partial"] == 1
    assert result.summary["failed"] == 1 and result.summary["collected"] == 2
    assert result.output_dir.parent == output / "erp"
    assert all(path.exists() for path in result.paths.values())
    assert sentinel.read_text() == "existing rest results"
    assert pd.read_csv(
        result.paths["qc"], dtype={"subject": str}
    ).subject.unique().tolist() == ["001", "002"]
    repeated = run.run(dataset)
    assert repeated.output_dir != result.output_dir
    assert result.paths["data"].exists()
    assert repeated.feature_names == result.feature_names
    run.config.erp.components["P"].metrics = ("mean_amplitude",)
    changed = run.run(dataset)
    assert len(changed.feature_names) == 2
    assert changed.output_dir != repeated.output_dir


def test_erp_preflight_fails_without_outputs(tmp_path, erp_cohort):
    from meganorm.API import Pipeline

    dataset, config = erp_cohort
    dataset.erp_events = None
    with pytest.raises(ValueError, match="erp_events"):
        Pipeline(config=config, output_dir=tmp_path / "out").run(dataset)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_erp_failure_and_interrupt_reports(tmp_path, erp_cohort, monkeypatch, error):
    from meganorm.API import pipeline

    dataset, config = erp_cohort

    def fail(*args, **kwargs):
        raise error("stop")

    monkeypatch.setattr(pipeline, "process_erp_participant", fail)
    with pytest.raises(error):
        pipeline.Pipeline(
            config=config, output_dir=tmp_path / "out", on_error="raise"
        ).run(dataset)
    root = next((tmp_path / "out" / "erp").iterdir())
    table = pd.read_csv(root / "processing.csv")
    assert table.status.iloc[0] == (
        "failed" if error is RuntimeError else "interrupted"
    )
    assert not (root / "features.csv").exists()


def test_erp_rejects_corrupt_completion(tmp_path, erp_cohort, monkeypatch):
    from meganorm.API import pipeline

    dataset, config = erp_cohort
    original = pipeline.process_erp_participant

    def corrupt(info, **kwargs):
        result = original(info, **kwargs)
        (
            kwargs["output_root"]
            / "participants"
            / kwargs["participant_id"]
            / "complete.json"
        ).unlink()
        return result

    monkeypatch.setattr(pipeline, "process_erp_participant", corrupt)
    with pytest.raises(RuntimeError, match="All participants failed"):
        pipeline.Pipeline(config=config, output_dir=tmp_path / "out").run(dataset)
    assert not list((tmp_path / "out").rglob("features_with_demographics.csv"))


def test_erp_cli_uses_shared_worker(tmp_path, erp_cohort):
    from meganorm.src.mainParallel import main

    dataset, config = erp_cohort
    cfg = tmp_path / "config.json"
    cfg.write_text(config.model_dump_json())
    spec = tmp_path / "events.json"
    spec.write_text(dataset.erp_events.model_dump_json())
    raw = dataset.root / "001" / "001_oddball_raw.fif"
    output = tmp_path / "cli"
    result = main([str(raw), str(output), "001", str(cfg), "--erp_events", str(spec)])
    assert result.features.index.tolist() == ["001"]
    assert len(list(output.rglob("complete.json"))) == 1


def test_erp_preflight_rejects_ambiguous_metadata_and_overlapping_outputs(
    tmp_path, erp_cohort
):
    from meganorm.API import Pipeline

    dataset, config = erp_cohort
    with pytest.raises(ValueError, match="separate"):
        Pipeline(config=config, output_dir=dataset.root / "out").run(dataset)
    folder = dataset.root / "001"
    (folder / "a_montage.csv").write_text("Channel,X,Y,Z\n")
    (folder / "b_montage.csv").write_text("Channel,X,Y,Z\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        Pipeline(config=config, output_dir=tmp_path / "out").run(dataset)
    assert not (tmp_path / "out").exists()


def test_erp_multiple_datasets_different_event_encodings(tmp_path, erp_cohort):
    import mne
    from meganorm.API import Pipeline
    from meganorm.utils.erp import ERPEventSpec

    dataset, config = erp_cohort
    source = dataset.root / "001" / "001_oddball_raw.fif"
    root = tmp_path / "annotations"
    (root / "004").mkdir(parents=True)
    raw = mne.io.read_raw_fif(source, preload=True, verbose=False)
    raw.set_annotations(mne.Annotations([1, 2], [0, 0], ["A", "B"]))
    raw.save(root / "004" / "004_oddball_raw.fif", overwrite=True, verbose=False)
    other = Dataset(
        name="other",
        root=root,
        task="oddball",
        extension=".fif",
        erp_events=ERPEventSpec(
            mode="annotations", annotation_map={"a": "A", "b": "B"}
        ),
    )
    result = Pipeline(config=config, output_dir=tmp_path / "out").run([dataset, other])
    assert result.data.index.tolist() == ["erp::001", "erp::002", "other::004"]
    assert result.data.dataset.tolist() == ["erp", "erp", "other"]
    assert (
        result.data.loc["erp::001", list(result.feature_names)]
        .astype(float)
        .equals(result.data.loc["other::004", list(result.feature_names)].astype(float))
    )
    loaded = result.load_erp("erp::001")
    assert loaded.features.index.tolist() == ["001"]
    manifest = pd.read_csv(result.paths["manifest"])
    assert json.loads(manifest.erp_events.iloc[-1])["annotation_map"] == {
        "a": "A",
        "b": "B",
    }
    original_subject_file = (
        Path(result.manifest.participant_output_dir.iloc[0]) / "features.csv"
    )
    repeated = Pipeline(config=config, output_dir=tmp_path / "out").run(
        [dataset, other]
    )
    assert repeated.output_dir != result.output_dir
    assert original_subject_file.is_file()
    assert set(pd.read_csv(result.paths["qc"]).subject) == {
        "erp::001",
        "erp::002",
        "other::004",
    }
    assert json.loads(result.paths["schema"].read_text()) == list(result.feature_names)
    assert set(json.loads(result.paths["datasets"].read_text())) == {"erp", "other"}
    if config.erp.save_report:
        assert result.paths["report"].is_file()


def test_erp_workers_use_frozen_config(tmp_path, erp_cohort, monkeypatch):
    import shutil
    from meganorm.API import pipeline

    dataset, config = erp_cohort
    shutil.rmtree(dataset.root / "003")
    run = pipeline.Pipeline(
        config=config, output_dir=tmp_path / "out", on_error="raise"
    )
    original = pipeline.process_erp_participant
    frequencies = []

    def mutate(info, **kwargs):
        frequencies.append(kwargs["config"].cutoffFreqLow)
        run.config.cutoffFreqLow = 5.0
        return original(info, **kwargs)

    monkeypatch.setattr(pipeline, "process_erp_participant", mutate)
    result = run.run(dataset)
    assert frequencies == [config.cutoffFreqLow, config.cutoffFreqLow]
    assert result.recipe.to_dict()["config"]["cutoffFreqLow"] == config.cutoffFreqLow


def test_erp_qc_schema_is_fatal_with_continue(tmp_path, erp_cohort, monkeypatch):
    from meganorm.API import pipeline

    dataset, config = erp_cohort
    original = pipeline.process_erp_participant

    def wrong_qc(info, **kwargs):
        result = original(info, **kwargs)
        if kwargs["participant_id"] == "001":
            path = kwargs["output_root"] / "participants" / "001" / "qc.csv"
            qc = pd.read_csv(path, dtype={"subject": str})
            qc["idp"] = "wrong_feature"
            qc.to_csv(path, index=False)
        return result

    monkeypatch.setattr(pipeline, "process_erp_participant", wrong_qc)
    with pytest.raises(ValueError, match="QC identity/schema"):
        pipeline.Pipeline(
            config=config, output_dir=tmp_path / "out", on_error="continue"
        ).run(dataset)


def test_erp_rejects_unsupported_outputs_and_mutated_settings_before_writing(
    tmp_path, erp_cohort
):
    from meganorm.API import Pipeline

    dataset, config = erp_cohort
    config.save_preprocessed_data = True
    with pytest.raises(ValueError, match="saving"):
        Pipeline(config=config, output_dir=tmp_path / "out").run(dataset)
    config.save_preprocessed_data = False
    runner = Pipeline(config=config, output_dir=tmp_path / "out")
    runner.config.erp.tmax = -0.3
    with pytest.raises(ValueError):
        runner.run(dataset)
    assert not (tmp_path / "out").exists()


def test_model_config_replays_real_erp_and_rejects_changed_events(
    tmp_path, erp_cohort, monkeypatch
):
    import mne
    import numpy as np
    from pcntoolkit import BLR
    from meganorm.API import Pipeline, NormativeModel, Share, pipeline
    from meganorm.utils.erp import ERPEventSpec

    dataset, config = erp_cohort
    path = dataset.root / "002" / "002_oddball_raw.fif"
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    raw._data[0] *= 1.3
    raw.save(path, overwrite=True, verbose=False)
    original = Pipeline(
        config=config, output_dir=tmp_path / "reference", progress=False
    ).run(dataset)
    response = next(
        name for name in original.feature_names if name.startswith("ERP__a__")
    )
    model = NormativeModel(
        estimator=BLR(),
        covariates=["age"],
        batch_effects=["site"],
        input_scaler="none",
        output_scaler="none",
        output_dir=tmp_path / "model",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(original, responses=[response], train_fraction=None)
    bundle = Share.export(
        model,
        output_dir=tmp_path / "bundle",
        model_id="test/erp",
        version="0.1.0",
        metadata=dict(
            title="Synthetic ERP",
            description="Test",
            authors=["Test group"],
            license="CC-BY-4.0",
        ),
        metadata_reviewed=True,
    )
    loaded = Share.load(bundle)
    config = loaded.config
    config.erp.save_report = False
    replay = Pipeline(
        config=config, output_dir=tmp_path / "replay", progress=False
    ).run(dataset)
    np.testing.assert_allclose(
        original.data[list(original.feature_names)],
        replay.data[list(replay.feature_names)],
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )
    assert replay.processing.status.tolist() == ["success", "partial", "failed"]
    assert replay.recipe == loaded.recipe
    dataset.erp_events = ERPEventSpec(
        mode="stim", stim_channel="STI", event_id={"a": 11, "b": 12}
    )
    monkeypatch.setattr(
        pipeline,
        "process_erp_participant",
        lambda *a, **k: pytest.fail("Changed events reached worker"),
    )
    with pytest.raises(ValueError, match="erp_events"):
        Pipeline(
            config=loaded.config, output_dir=tmp_path / "mismatch", progress=False
        ).run(dataset)
    assert not (tmp_path / "mismatch").exists()


def test_named_outputs_escape_names_and_reject_collisions(
    tmp_path, cohort, monkeypatch
):
    from meganorm.API import pipeline

    cohort.name = "Study/A"
    out = tmp_path / "out"
    monkeypatch.setattr(pipeline, "process_participant", write_features)
    pipe = pipeline.Pipeline(config=Config(), output_dir=out)
    result = pipe.run(cohort)
    row = result.processing.loc["001"]
    assert Path(row.feature_path) == out / "Features/Study%2FA/participants/001.csv"
    assert Path(row.log_path) == out / "logs/Study%2FA/001/processing.log"
    assert not (out / "Features/Study%2FA/plots").exists()
    cohort.name = "all_features.csv"
    with pytest.raises(ValueError, match="output path"):
        pipe.run(cohort)
    assert Path(row.feature_path).is_file()
