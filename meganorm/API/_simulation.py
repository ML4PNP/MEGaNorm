"""Design and sample synthetic feature observations from fitted response models."""

import hashlib
import json
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd
import xarray as xr
from pcntoolkit import NormData

from meganorm.utils.model_output import sampling_progress


def require_model(model):
    if not model.is_fitted:
        raise ValueError("Simulation requires a fitted model.")
    model._validate_fitted_contract(allow_dummy_batch=True)


def response_table(model):
    require_model(model)
    config = model.recipe.to_dict()["config"] if model.recipe else {}
    rows = []
    for name in model._backend.response_vars:
        parts = name.split("__")
        feature, band, channel, region = name, None, None, None
        if len(parts) == 3:
            feature, band, location = parts
            if location != "all" and config:
                if config.get("apply_source_localization") or config.get(
                    "which_layout"
                ):
                    region = location
                else:
                    channel = location
        elif len(parts) == 5 and parts[0] == "ERP":
            feature = parts[3]
            if parts[4].startswith("ROI:"):
                region = parts[4][4:]
            else:
                channel = parts[4]
        rows.append((name, feature, band or None, channel, region))
    table = pd.DataFrame(
        rows, columns=["response", "feature", "band", "channel", "region"]
    )
    manifest = model.manifest
    if manifest:
        for response in manifest.responses:
            if response.region:
                table.loc[table.response == response.name, "region"] = response.region
    return table


def select(model, feature=None, channels=None, regions=None):
    table = response_table(model)
    for field, values in (
        ("feature", feature),
        ("channel", channels),
        ("region", regions),
    ):
        if values is None:
            continue
        values = [values] if isinstance(values, str) else list(values)
        unknown = set(values) - set(table[field].dropna())
        if unknown:
            raise ValueError(
                f"No fitted {field} matching {unknown}. Inspect model.response_table."
            )
        table = table[table[field].isin(values)]
    if table.empty:
        raise ValueError("No matching fitted responses. Inspect model.response_table.")
    return table.response.tolist()


def _mapping(values, names, role):
    if values is None:
        return {}
    if not isinstance(values, Mapping) or set(values) - set(names):
        raise ValueError(f"Expected {role} settings from {list(names)}.")
    return dict(values)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("Covariate settings must contain finite numeric values.")
    return float(value)


def _sample_levels(rng, choices, n, weights=None):
    """Include every eligible level when the cohort is large enough."""
    if n < len(choices):
        return rng.choice(choices, size=n, replace=False, p=weights)
    values = np.concatenate([choices, rng.choice(choices, n - len(choices), p=weights)])
    return rng.permutation(values)


def _sample_group(model, rng, n, covariates, batch_effects):
    if type(n) is not int or n <= 0:
        raise ValueError(
            "n must be a positive integer giving the total number of rows."
        )
    backend = model._backend
    covariates = _mapping(covariates, model.covariates, "covariate")
    batch_effects = _mapping(batch_effects, model.batch_effects, "batch effect")
    frame = pd.DataFrame(index=range(n))
    for name in model.batch_effects:
        labels = backend.unique_batch_effects[name]
        allowed = batch_effects.get(name, labels)
        choices = [
            str(x)
            for x in (allowed if isinstance(allowed, (tuple, list)) else [allowed])
        ]
        if (
            not choices
            or len(set(choices)) != len(choices)
            or set(choices) - set(labels)
        ):
            raise ValueError(f"Choose distinct fitted labels for {name} from {labels}.")
        weights = np.array(
            [backend.batch_effect_counts[name][x] for x in choices], dtype=float
        )
        frame[name] = _sample_levels(rng, choices, n, weights / weights.sum())
    for name in model.covariates:
        spec = covariates.get(name)
        levels = model._categorical_levels.get(name)
        if spec is None and levels is None and name.casefold() == "sex":
            raise ValueError(
                f"Specify numeric levels for {name}; this model has no fitted category declaration."
            )
        if spec is None and levels is not None:
            spec = levels
        if isinstance(spec, list):
            choices = [_number(x) for x in spec]
            if (
                not choices
                or len(set(choices)) != len(choices)
                or (levels and set(choices) - set(levels))
            ):
                raise ValueError(f"Invalid discrete values for {name}.")
            frame[name] = _sample_levels(rng, choices, n)
        elif isinstance(spec, tuple):
            if levels or len(spec) != 2:
                raise ValueError(
                    f"Expected a continuous (minimum, maximum) interval for {name}."
                )
            lo, hi = map(_number, spec)
            if lo > hi:
                raise ValueError(f"Reversed interval for {name}.")
            frame[name] = rng.uniform(lo, hi, size=n)
        elif spec is not None:
            value = _number(spec)
            if levels and value not in levels:
                raise ValueError(f"Unknown category for {name}.")
            frame[name] = value
        else:
            bounds = backend.covariate_ranges[name]
            lo, hi = (np.full(n, bounds[k], dtype=float) for k in ("min", "max"))
            for batch in model.batch_effects:
                ranges = backend.batch_effect_covariate_ranges[batch]
                for label in frame[batch].unique():
                    mask = frame[batch].values == label
                    limits = ranges[label][name]
                    lo[mask] = np.maximum(lo[mask], limits["min"])
                    hi[mask] = np.minimum(hi[mask], limits["max"])
            if np.any(lo > hi):
                raise ValueError(
                    f"No overlapping fitted range for {name}; specify a design or compatible batches."
                )
            frame[name] = rng.uniform(lo, hi)
    return frame


def prepare(
    model,
    design=None,
    *,
    n=None,
    covariates=None,
    batch_effects=None,
    groups=None,
    responses=None,
    random_state=None,
):
    require_model(model)
    available = model._backend.response_vars
    names = (
        list(available)
        if responses is None
        else ([responses] if isinstance(responses, str) else list(responses))
    )
    if not names or len(set(names)) != len(names) or set(names) - set(available):
        raise ValueError(f"Choose distinct fitted responses from {list(available)}.")
    if random_state is not None and (type(random_state) is not int or random_state < 0):
        raise ValueError("random_state must be a nonnegative integer or None.")
    seed = np.random.SeedSequence(random_state).entropy
    rng = np.random.default_rng(seed)
    columns = [*model.covariates, *model.batch_effects]
    if design is not None:
        if any(x is not None for x in (groups, n, covariates, batch_effects)):
            raise ValueError("Use either an explicit design or cohort settings.")
        if (
            not isinstance(design, pd.DataFrame)
            or design.empty
            or not design.columns.is_unique
            or set(design.columns) != set(columns)
        ):
            raise ValueError(
                f"design must contain exactly the fitted columns {columns}."
            )
        frame = design.loc[:, columns].copy()
    elif groups is not None:
        if n is not None or not isinstance(groups, (list, tuple)) or not groups:
            raise ValueError("Provide nonempty groups, each with its own n.")
        frames = []
        for g in groups:
            if (
                not isinstance(g, Mapping)
                or "n" not in g
                or set(g) - {"n", "covariates", "batch_effects"}
            ):
                raise ValueError("Each group accepts n, covariates and batch_effects.")
            cov = _mapping(covariates, model.covariates, "covariate") | _mapping(
                g.get("covariates"), model.covariates, "covariate"
            )
            be = _mapping(
                batch_effects, model.batch_effects, "batch effect"
            ) | _mapping(g.get("batch_effects"), model.batch_effects, "batch effect")
            frames.append(_sample_group(model, rng, g["n"], cov, be))
        frame = pd.concat(frames, ignore_index=True)
    else:
        frame = _sample_group(model, rng, n, covariates, batch_effects)
    for name in model.covariates:
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
        levels = model._categorical_levels.get(name)
        if not np.isfinite(frame[name]).all() or (
            levels and not frame[name].isin(levels).all()
        ):
            raise ValueError(f"Invalid simulation design values for {name}.")
    for name in model.batch_effects:
        if frame[name].isna().any():
            raise ValueError(f"Missing batch label for {name}.")
        frame[name] = frame[name].astype(str)
        if not frame[name].isin(model._backend.unique_batch_effects[name]).all():
            raise ValueError(f"Unknown fitted label for {name}.")
    frame.index = pd.Index(
        [f"sim-{i+1}" for i in range(len(frame))], name="synthetic_id"
    )
    return frame.loc[:, columns], names, seed


def metadata(model, names, seed):
    return dict(
        model=model.name,
        bundle_sha256=model.bundle_sha256,
        release=json.loads(model._release_json) if model._release_json else None,
        responses=list(names),
        random_state=seed,
    )


def native_design(frame, backend, names):
    batches = pd.DataFrame(index=frame.index)
    for name, levels in backend.unique_batch_effects.items():
        # PCNtoolkit inserts one constant batch in models fitted without batches.
        batches[name] = frame[name] if name in frame else levels[0]
    return NormData(
        name="simulation",
        data_vars={
            "X": (
                ("observations", "covariates"),
                frame[backend.covariates].to_numpy(dtype=float),
            ),
            "batch_effects": (
                ("observations", "batch_effect_dims"),
                batches.to_numpy(dtype=str),
            ),
            "subject_ids": ("observations", frame.index.to_numpy(dtype=str)),
        },
        coords={
            "observations": np.arange(len(frame)),
            "covariates": backend.covariates,
            "batch_effect_dims": list(backend.unique_batch_effects),
            "response_vars": names,
        },
        attrs={"real_ids": False},
    )


def draw(backend, data, seed, verbosity):
    """Use the native synthesize inverse mapping with a private RNG per response."""
    ids = pd.Index(data.subject_ids.values.astype(str), name="synthetic_id")
    # HBR.backward squeezes a single observation to a scalar in PCNtoolkit 1.4.
    data = (
        data.isel(observations=[0, 0]).assign_coords(observations=[0, 1])
        if len(ids) == 1
        else data.copy(deep=True)
    )
    names = list(data.response_vars.values)
    data["Y"] = (
        ("observations", "response_vars"),
        np.zeros((len(data.observations), len(names))),
    )
    backend.preprocess(data)
    x, batches, _, _, _ = backend.extract_data(data)
    y = np.empty((len(x), len(names)))
    with sampling_progress(backend, verbosity):
        for i, name in enumerate(names):
            key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:16], "big")
            rng = np.random.default_rng([seed, key])
            z = xr.DataArray(rng.standard_normal(len(x)), dims="observations")
            y[:, i] = backend[name].backward(x, batches, z).values.reshape(-1)
    data["Y"] = (("observations", "response_vars"), y)
    backend.postprocess(data)
    result = pd.DataFrame(data.Y.values[: len(ids)], index=ids, columns=names)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Simulation produced nonfinite responses.")
    return result
