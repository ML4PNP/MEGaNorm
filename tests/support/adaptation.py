"""Local synthetic cohorts and shared-child parity assertions."""

import zipfile
import numpy as np
import pandas as pd
from meganorm.API import Dataset, Share
from meganorm.API._provenance import capture_provenance
from support.features import features, PUBLIC


def local_features(root, model, *, seed=44, sites=("C",)):
    """One or several local cohorts, using the existing synthetic feature fixture."""
    result = features(root, seed=seed, responses=tuple(model._backend.response_vars))
    n = len(result.data)
    result.data["site"] = [sites[i % len(sites)] for i in range(n)]
    result.data["dataset"] = [f"local_{i % len(sites)}" for i in range(n)]
    cohorts = [
        Dataset(
            name=f"local_{i}",
            root=root / f"cohort_{i}",
            task="rest",
            extension=".fif",
            device="MEGIN",
            units=model.units,
        )
        for i in range(len(sites))
    ]
    result._provenance = capture_provenance(
        model.config, cohorts, result.data, result.feature_names
    )
    return result


def export_child(model, root, name):
    return Share.export(
        model,
        output_dir=root,
        model_id=f"test/{name}",
        version="0.1.0",
        metadata=PUBLIC,
        metadata_reviewed=True,
    )


def assert_roundtrip(child, bundle, evaluation, parent):
    restored = Share.load(bundle)
    assert restored.recipe == child.recipe == parent.recipe
    assert restored.units == parent.units
    assert restored._fit_provenance is None
    diagnostics = child.diagnostics()
    restored_diagnostics = restored.diagnostics()
    assert restored_diagnostics.divergences.isna().all()
    pd.testing.assert_frame_equal(
        diagnostics.drop(columns="divergences"),
        restored_diagnostics.drop(columns="divergences"),
    )
    before, after = child.predict(evaluation), restored.predict(evaluation)
    for field in ("predictions", "z_scores"):
        np.testing.assert_allclose(
            getattr(before, field), getattr(after, field), rtol=1e-6, atol=1e-8
        )
    with zipfile.ZipFile(bundle.path) as archive:
        for name in archive.namelist():
            contents = archive.read(name)
            assert b"PRIVATE_" not in contents
            assert str(child.output_dir).encode() not in contents
            assert b"fitting_keys" not in contents
    return restored
