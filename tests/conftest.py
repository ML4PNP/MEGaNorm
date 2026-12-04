import numpy as np
import pytest


@pytest.fixture
def freqs():
    """Integer-spaced frequencies make hand-derived integrals transparent."""
    return np.arange(0.0, 21.0)


@pytest.fixture
def simple_psd(freqs):
    """A linear PSD for which trapezoidal band powers are exact."""
    return freqs.copy()


@pytest.fixture
def zero_psd(freqs):
    return np.zeros_like(freqs)


@pytest.fixture
def synthetic_alpha_psd(freqs):
    """Positive background with a clear dominant bin at 10 Hz."""
    psd = np.ones_like(freqs)
    psd[freqs == 8] = 3.0
    psd[freqs == 10] = 8.0
    return psd


@pytest.fixture
def channel_names():
    return ["MEG001", "MEG002", "MEG003", "MEG004"]


@pytest.fixture
def freq_bands():
    return {
        "Broadband": (1.0, 20.0),
        "Theta": (4.0, 7.0),
        "Alpha": (8.0, 12.0),
        "Beta": (13.0, 20.0),
    }


@pytest.fixture
def individualized_band_ranges():
    return {"Alpha": (-2.0, 2.0)}


@pytest.fixture(scope="session", params=["hbr", "blr", "hbr-multi"])
def shared_fit(request, tmp_path_factory):
    from pcntoolkit import BLR, HBR
    from meganorm.API import NormativeModel, Share
    from support.features import features, PUBLIC

    root = tmp_path_factory.mktemp("pipeline-model")
    multi = request.param == "hbr-multi"
    responses = ("roi", "other") if multi else ("roi",)
    f = features(root, responses=responses, multi=multi)
    estimator = (
        BLR()
        if request.param == "blr"
        else HBR(cores=1, chains=2, draws=20, tune=20, progressbar=False)
    )
    model = NormativeModel(
        estimator=estimator,
        covariates=["age", "weight"] if multi else ["age"],
        batch_effects=["sex", "site"],
        output_dir=root / "fit",
        save_models=False,
        save_plots=False,
        evaluate=False,
    )
    model.fit(f, responses=responses, train_fraction=None)
    bundle = Share.export(
        model,
        output_dir=root / "bundle",
        model_id="test/pipeline",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )
    return (
        model,
        bundle,
        features(root / "evaluation", seed=43, responses=responses, multi=multi),
    )


@pytest.fixture
def cohorts(tmp_path, monkeypatch):
    from meganorm.API import pipeline
    from support.pipeline import dataset, worker

    monkeypatch.setattr(pipeline, "process_participant", worker)
    return [
        dataset(tmp_path, "one", site="site_a"),
        dataset(tmp_path, "two", site="site_b"),
    ]
