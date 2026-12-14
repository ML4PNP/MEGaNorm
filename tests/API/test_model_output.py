"""Per-operation output policies preserve diagnostics and scientific state."""

import copy
import json
import logging
import numpy as np
import pytest
from pcntoolkit import HBR, NormativeModel as Native
from pcntoolkit.util.output import Output
from meganorm.API import NormativeModel, Share, SlurmExecutor
from meganorm.utils.model_output import model_output, sampling_progress


@pytest.mark.parametrize("verbosity", ["quiet", "normal", "debug"])
def test_messages_warnings_and_settings_restored(verbosity, capsys, caplog):
    logger = logging.getLogger("pymc.sampling.forward")
    level, messages = logger.level, Output.get_show_messages()
    with pytest.warns(UserWarning, match="Scientific warning"):
        with model_output(verbosity, "Prediction"):
            Output.print("Backend details")
            Output.warning("Scientific warning")
            logger.info("Sampling: []")
            logger.warning("Sampler diagnostic")
    output = capsys.readouterr().out
    assert ("Backend details" in output) == (verbosity == "debug")
    assert ("Sampling: []" in caplog.text) == (verbosity == "debug")
    assert "Sampler diagnostic" in caplog.text
    assert ("Prediction completed" in output) == (verbosity != "quiet")
    assert Output.get_show_messages() == messages
    assert logger.level == level


def test_settings_and_progress_restore_after_failure(capsys):
    logger = logging.getLogger("pymc.sampling.forward")
    level, messages = logger.level, Output.get_show_messages()
    model = Native(HBR(progressbar=True), savemodel=False, saveplots=False)
    existing = HBR(progressbar=False)
    model.regression_models["existing"] = existing
    with pytest.raises(RuntimeError, match="failed"):
        with model_output("quiet", "Fit"), sampling_progress(model, "quiet"):
            assert model.template_regression_model.progressbar is False
            model.regression_models["new"] = copy.deepcopy(
                model.template_regression_model
            )
            raise RuntimeError("failed")
    assert model.template_regression_model.progressbar is True
    assert model.regression_models["new"].progressbar is True
    assert existing.progressbar is False
    assert logger.level == level
    assert Output.get_show_messages() == messages
    assert capsys.readouterr().out == ""


def test_invalid_verbosity_fails_before_work(tmp_path):
    model = NormativeModel(
        estimator=HBR(), covariates=["age"], output_dir=tmp_path / "model"
    )
    for operation in (model.fit, model.predict, model.transfer, model.extend):
        with pytest.raises(ValueError, match="verbosity"):
            operation(None, verbosity="silent")
    with pytest.raises(ValueError, match="verbosity"):
        SlurmExecutor().submit(model, None, responses=["roi"], verbosity=False)
    assert not model.output_dir.exists()


@pytest.mark.parametrize("shared_fit", ["hbr"], indirect=True)
def test_loaded_hbr_prediction_verbosity_preserves_values_and_state(
    shared_fit, capsys, caplog
):
    from meganorm.sharing.pcn_adapter import fitted_state_digest

    _, bundle, features = shared_fit
    model = Share.load(bundle)
    before = fitted_state_digest(model._backend)
    capsys.readouterr()
    results = []
    for verbosity in ("quiet", "normal", "debug"):
        caplog.clear()
        results.append(model.predict(features, verbosity=verbosity))
        output = capsys.readouterr().out
        assert ("Prediction completed" in output) == (verbosity != "quiet")
        assert ("Sampling: []" in caplog.text) == (verbosity == "debug")
        if verbosity == "quiet":
            assert output == ""
    for result in results[1:]:
        np.testing.assert_allclose(
            results[0].predictions, result.predictions, rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            results[0].z_scores, result.z_scores, rtol=1e-6, atol=1e-8
        )
    assert fitted_state_digest(model._backend) == before


def test_quiet_fit_preserves_saved_sampler_preferences(tmp_path, capsys):
    from support.features import features

    data = features(tmp_path / "features")
    estimator = HBR(cores=1, chains=2, draws=12, tune=12, progressbar=True)
    model = NormativeModel(
        estimator=estimator,
        covariates=["age"],
        batch_effects=["sex", "site"],
        output_dir=tmp_path / "fit",
        save_models=True,
        save_plots=False,
        evaluate=False,
    )
    capsys.readouterr()
    results = model.fit(data, responses=["roi"], train_fraction=None, verbosity="quiet")
    assert capsys.readouterr().out == ""
    assert estimator.progressbar is model.estimator.progressbar is True
    assert model._backend["roi"].progressbar is True
    saved = json.loads(
        (results.paths["model"] / "roi" / "regression_model.json").read_text()
    )
    assert saved["model"]["progressbar"] is True
    assert saved["model"]["draws"] == 12
