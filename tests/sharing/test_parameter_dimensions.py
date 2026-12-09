"""Validate optional HBR parameter-dimension state before serialization."""

import copy
import json
import zipfile

import numpy as np
import pytest

from support.bundles import data
from support.bundles import export

DIMENSIONS = {
    "slope_mu": 7,
    "mu_intercept_mu": 1,
    "site_sigma_intercept_mu": 1,
    "normalized_site_offset_intercept_mu_zerosum__": 1,
    "slope_sigma": 7,
    "intercept_sigma": 1,
}


def with_dimensions(fitted, monkeypatch, constructor_has_cache):
    """Exercise unset constructor state and populated fitted state independently."""
    from pcntoolkit import HBR

    if constructor_has_cache:
        original_init = HBR.__init__

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self._parameter_dimensions = None

        monkeypatch.setattr(HBR, "__init__", init)
    model = copy.deepcopy(fitted[0])
    model.template_regression_model._parameter_dimensions = None
    model["roi"]._parameter_dimensions = DIMENSIONS.copy()
    return model


@pytest.mark.parametrize("fitted", ["hbr"], indirect=True)
@pytest.mark.parametrize("constructor_has_cache", [False, True])
def test_parameter_dimensions_roundtrip(
    fitted, metadata, tmp_path, monkeypatch, constructor_has_cache
):
    from meganorm.sharing import validate_bundle
    from support.bundles import load_backend

    model = with_dimensions(fitted, monkeypatch, constructor_has_cache)
    original = copy.deepcopy(model.to_dict())
    result = export(model, metadata, tmp_path / "out")
    repeated = export(model, metadata, tmp_path / "repeat")
    assert result.bundle_sha256 == repeated.bundle_sha256
    assert original == model.to_dict()
    assert model["roi"]._parameter_dimensions == DIMENSIONS
    assert validate_bundle(result.path).valid
    with zipfile.ZipFile(result.path) as z:
        state = json.loads(z.read("model/roi/regression_model.json"))
        assert state["model"]["_parameter_dimensions"] == DIMENSIONS
    restored = load_backend(result.path)
    restored_bundle = export(restored, metadata, tmp_path / "restored")
    assert restored_bundle.bundle_sha256 == result.bundle_sha256
    native_data, restored_data = data("test"), data("test")
    model.predict(native_data)
    restored.predict(restored_data)
    for field in ["Yhat", "Z"]:
        np.testing.assert_allclose(
            native_data[field], restored_data[field], rtol=1e-8, atol=1e-8
        )


@pytest.mark.parametrize("fitted", ["hbr"], indirect=True)
@pytest.mark.parametrize("bad", ["PRIVATE_ID", True, 0, -1, 1.5])
def test_invalid_parameter_dimension_rejected(fitted, metadata, tmp_path, bad):
    from meganorm.sharing.errors import PrivacyError

    model = copy.deepcopy(fitted[0])
    model["roi"]._parameter_dimensions = dict(DIMENSIONS, slope_mu=bad)
    with pytest.raises(PrivacyError):
        export(model, metadata, tmp_path / "out")


@pytest.mark.parametrize("fitted", ["hbr"], indirect=True)
def test_unexpected_parameter_name_rejected(fitted, metadata, tmp_path):
    from meganorm.sharing.errors import PrivacyError

    model = copy.deepcopy(fitted[0])
    model["roi"]._parameter_dimensions = dict(DIMENSIONS, PRIVATE_ID=1)
    with pytest.raises(PrivacyError) as exc:
        export(model, metadata, tmp_path / "out")
    assert "PRIVATE_ID" not in str(exc.value)


def test_sex_site_log_dimensions_roundtrip(manifest, tmp_path):
    from pcntoolkit import NormativeModel
    from meganorm.sharing.errors import PrivacyError
    from meganorm.sharing.pcn_adapter import validate_adaptation_state
    from support.bundles import hbr, load_backend

    batches = ("sex", "site")
    model = NormativeModel(
        hbr(),
        save_dir=str(tmp_path / "fit"),
        savemodel=False,
        saveresults=False,
        saveplots=False,
        evaluate_model=False,
    )
    model.fit(data(batch_effects=batches))
    # Reproduce the populated cache even on PCNToolkit versions that fill it lazily.
    dimensions = DIMENSIONS.copy()
    dimensions.pop("site_sigma_intercept_mu")
    dimensions.update(
        sex_sigma_intercept_mu_log__=1,
        site_sigma_intercept_mu_log__=1,
        normalized_sex_offset_intercept_mu_zerosum__=1,
    )
    model["roi"]._parameter_dimensions = dimensions.copy()
    validate_adaptation_state(model)

    manifest.pop("files")
    manifest["adapter"]["profile"] = "hbr-native"
    manifest["capabilities"] = ["predict", "transfer", "extend"]
    manifest["batch_effects"].insert(
        0,
        {
            "name": "sex",
            "categories": [{"label": "F", "code": 0}, {"label": "M", "code": 1}],
        },
    )
    bundle = export(model, manifest, tmp_path / "bundle")
    restored = load_backend(bundle.path)
    assert restored["roi"]._parameter_dimensions == dimensions
    before = data("test", batch_effects=batches)
    after = data("test", batch_effects=batches)
    model.predict(before)
    restored.predict(after)
    for field in ("Yhat", "Z"):
        np.testing.assert_allclose(before[field], after[field], rtol=1e-8, atol=1e-8)

    transformed_slope = dimensions.copy()
    transformed_slope["slope_mu_log__"] = transformed_slope.pop("slope_mu")
    for invalid in (
        dict(dimensions, sex_sigma_intercept_mu=1),  # Both spellings.
        dict(dimensions, site_sigma_intercept_mu_log__=2),  # Incorrect dimension.
        transformed_slope,  # Normal prior.
    ):
        model["roi"]._parameter_dimensions = invalid
        with pytest.raises(PrivacyError):
            validate_adaptation_state(model)
