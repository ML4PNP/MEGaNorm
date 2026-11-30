import copy
import importlib

import numpy as np
import pytest


def make(*args, **kwargs):
    spec = importlib.util.find_spec("meganorm.utils.synthetic")
    assert spec is not None, "Reusable synthetic cohort module is missing"
    return importlib.import_module("meganorm.utils.synthetic").make_cohort(
        *args, **kwargs
    )


@pytest.fixture
def config():
    return {
        "age_range": [20.0, 40.0],
        "site_offsets": {"A": 0.0, "B": 2.0},
        "responses": {"feature": {"intercept": 1.0, "slope": 0.1, "noise_sd": 0.0}},
    }


def test_cohort_matches_declared_generator_without_mutating_inputs(config):
    before = copy.deepcopy(config)
    frame = make("train", ["A", "B"], 3, 42, config=config)
    assert frame.feature.tolist() == [3.0, 4.0, 5.0, 5.0, 6.0, 7.0]
    assert frame.participant_id.tolist() == [
        "train_000",
        "train_001",
        "train_002",
        "train_003",
        "train_004",
        "train_005",
    ]
    assert config == before


def test_cohort_seed_is_reproducible_and_does_not_touch_global_rng(config):
    config["responses"]["feature"]["noise_sd"] = 0.3
    np.random.seed(23)
    expected = np.random.random(3)
    np.random.seed(23)
    a = make("train", ["A"], 3, 42, config=config)
    b = make("train", ["A"], 3, 42, config=config)
    assert a.equals(b)
    assert not a.equals(make("train", ["A"], 3, 43, config=config))
    np.testing.assert_equal(np.random.random(3), expected)
    assert set(a.participant_id).isdisjoint(
        make("test", ["A"], 3, 42, config=config).participant_id
    )


@pytest.mark.parametrize(
    "change", ["empty", "duplicate", "unknown", "rows", "noise", "reserved"]
)
def test_invalid_cohorts_rejected(config, change):
    sites, rows = ["A"], 3
    if change == "empty":
        sites = []
    if change == "duplicate":
        sites = ["A", "A"]
    if change == "unknown":
        sites = ["X"]
    if change == "rows":
        rows = True
    if change == "noise":
        config["responses"]["feature"]["noise_sd"] = -1
    if change == "reserved":
        config["responses"]["site"] = config["responses"].pop("feature")
    with pytest.raises(ValueError):
        make("train", sites, rows, 42, config=config)


def test_sharing_hbr_template_uses_the_supported_likelihood():
    from meganorm import sharing

    assert hasattr(sharing, "hbr_template"), "Public HBR template is missing"
    model = sharing.hbr_template(draws=30, tune=40, chains=2, cores=1)
    document = model.to_dict()
    assert document["likelihood"]["name"] == "SHASHb"
    assert document["draws"] == 30 and document["tune"] == 40
    assert document["nuts_sampler"] == "pymc"
    with pytest.raises(ValueError):
        sharing.hbr_template(draws=True)
