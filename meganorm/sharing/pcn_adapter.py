"""Bounded native PCNToolkit state, with explicit structural privacy checks.

Only trusted built-in HBR Normal/SHASHb priors, spline/linear/polynomial bases
and ordinary BLR are reconstructed. No class is selected before validation.
"""

from __future__ import annotations

import copy
import json
import hashlib
import tempfile
import math
from pathlib import Path
import numpy as np
import xarray as xr
from .errors import CompatibilityError, PrivacyError

NUMBER = object()
COUNT = object()
POSITIVE = object()


def reject():
    """Reject state without reflecting submitted names, values, or paths."""
    raise PrivacyError("Model state does not match the approved sharing profile.")


def primitive(value):
    """Convert native numeric containers into data-only JSON-compatible values."""
    if isinstance(value, np.generic):
        return primitive(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            reject()
        return primitive(value.tolist())
    if type(value) in (list, tuple):
        return [primitive(v) for v in value]
    if type(value) is dict:
        if not all(isinstance(k, str) for k in value):
            reject()
        return {str(k): primitive(v) for k, v in value.items()}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    reject()


def match(value, pattern):
    """Check an explicit bounded tree, including exact keys and array lengths."""
    if pattern is NUMBER:
        if type(value) not in (int, float) or not math.isfinite(value):
            reject()
    elif pattern is POSITIVE:
        match(value, NUMBER)
        if value <= 0:
            reject()
    elif pattern is COUNT:
        if type(value) is not int or not 0 < value <= 10**9:
            reject()
    elif type(pattern) is dict:
        if type(value) is not dict or value.keys() != pattern.keys():
            reject()
        for key in pattern:
            match(value[key], pattern[key])
    elif type(pattern) is list:
        if type(value) is not list or len(value) != len(pattern):
            reject()
        for actual, expected in zip(value, pattern):
            match(actual, expected)
    elif type(pattern) in (int, float):
        if type(value) not in (int, float) or value != pattern:
            reject()
    elif type(value) is not type(pattern) or value != pattern:
        reject()


def basis_pattern(state, fitted, n_covariates):
    """Validate built-in bases and retain their learned range/knots exactly."""
    from pcntoolkit.math_functions.basis_function import (
        LinearBasisFunction,
        BsplineBasisFunction,
        PolynomialBasisFunction,
    )

    classes = {
        c.__name__: c
        for c in (LinearBasisFunction, BsplineBasisFunction, PolynomialBasisFunction)
    }
    if type(state) is not dict or state.get("basis_function") not in classes:
        reject()
    name = state["basis_function"]
    pattern = primitive(classes[name]().to_dict())
    column = state.get("basis_column")
    if type(column) is not int or not 0 <= column < n_covariates:
        reject()
    pattern.update(
        basis_column=column,
        is_fitted=fitted,
        min=NUMBER if fitted or state.get("min") is not None else None,
        max=NUMBER if fitted or state.get("max") is not None else None,
    )
    for key in ("compute_min", "compute_max"):
        if type(state.get(key)) is not bool:
            reject()
        pattern[key] = state[key]
    width = n_covariates
    if name != "LinearBasisFunction":
        degree = state.get("degree")
        if type(degree) is not int or not 1 <= degree <= 12:
            reject()
        pattern["degree"] = degree
        width += degree - 1
    if name == "BsplineBasisFunction":
        nknots = state.get("nknots")
        if type(nknots) is not int or not 2 <= nknots <= 128:
            reject()
        if (
            state.get("knot_method") not in {"uniform", "quantile"}
            or type(state.get("include_linear")) is not bool
        ):
            reject()
        pattern.update(
            nknots=nknots,
            left_expand=NUMBER,
            right_expand=NUMBER,
            knot_method=state["knot_method"],
            include_linear=state["include_linear"],
        )
        has_knots = state.get("knots") is not None
        if fitted and not has_knots:
            reject()
        pattern["knots"] = [NUMBER] * (nknots + 2 * degree) if has_knots else None
        width = n_covariates - 1 + degree + nknots - 1 + int(state["include_linear"])
    match(state, pattern)
    if (
        state["min"] is not None
        and state["max"] is not None
        and state["min"] > state["max"]
    ):
        reject()
    if name == "BsplineBasisFunction":
        if state["left_expand"] < 0 or state["right_expand"] < 0:
            reject()
        if has_knots and (
            np.any(np.diff(state["knots"]) < 0)
            or state["knots"][degree] >= state["knots"][-degree - 1]
        ):
            reject()
    return pattern, width


def prior_pattern(
    state,
    name,
    dims,
    manifest,
    fitted,
    variables,
    coords,
    *,
    log_parameters=None,
    allow_linear=True,
    allow_random=True,
):
    """Validate prior trees and derive a parameter-only posterior schema."""
    if type(state) is not dict or state.get("type") not in {
        "Prior",
        "LinearPrior",
        "RandomPrior",
    }:
        reject()
    mapping = state.get("mapping")
    params = state.get("mapping_params")
    if (
        mapping not in {"identity", "softplus", "exp", "sigmoid"}
        or type(params) is not list
        or len(params) not in (2, 3)
    ):
        reject()
    pattern = dict(
        name=name,
        _dims=dims,
        dims=dims,
        mapping=mapping,
        mapping_params=[NUMBER] * len(params),
        type=state["type"],
    )
    if type(params[1]) not in (int, float) or params[1] <= 0:
        reject()
    kind = state["type"]
    if kind == "Prior":
        dist = state.get("dist_name")
        if dist not in {"Normal", "Gamma", "HalfNormal", "LogNormal", "Uniform"}:
            reject()
        count = 1 if dist == "HalfNormal" else 2
        params = state.get("dist_params")
        vector = type(params) is list and any(type(p) is list for p in params)
        if vector:
            if (
                not fitted
                or manifest.lineage.operation != "transfer"
                or not dims
                or len(dims) != 1
                or dims[0] not in coords
                or not dims[0].endswith("_covariates")
            ):
                reject()
            parameter = [NUMBER] * len(coords[dims[0]])
        else:
            parameter = NUMBER
        pattern.update(dist_name=dist, dist_params=[parameter] * count)
        match(state, pattern)
        pars = np.asarray(state["dist_params"])
        if (
            dist in {"Normal", "LogNormal"}
            and np.any(pars[1] <= 0)
            or dist in {"Gamma", "HalfNormal"}
            and np.any(pars <= 0)
            or dist == "Uniform"
            and np.any(pars[0] >= pars[1])
        ):
            reject()
        if log_parameters is not None and dist in {"Gamma", "HalfNormal", "LogNormal"}:
            log_parameters.add(name)
        variables[name] = ("chain", "draw", *(dims or []))
    elif kind == "LinearPrior":
        if not allow_linear or dims is not None:
            reject()
        basis, width = basis_pattern(
            state.get("basis_function"), fitted, len(manifest.covariates)
        )
        dimension = f"{name}_covariates"
        dimension_names = [f"{dimension}_{i}" for i in range(width)]
        if fitted:
            coords[dimension] = dimension_names
            pattern.update(covariate_dims=dimension_names, one_dimensional=width == 1)
        pattern["basis_function"] = basis
        pattern["slope"] = prior_pattern(
            state.get("slope"),
            f"slope_{name}",
            [dimension] if fitted else ["covariates"],
            manifest,
            fitted,
            variables,
            coords,
            log_parameters=log_parameters,
            allow_linear=False,
            allow_random=False,
        )
        pattern["intercept"] = prior_pattern(
            state.get("intercept"),
            f"intercept_{name}",
            None,
            manifest,
            fitted,
            variables,
            coords,
            log_parameters=log_parameters,
            allow_linear=False,
        )
        match(state, pattern)
    else:
        if not allow_random or dims is not None:
            reject()
        pattern["mu"] = prior_pattern(
            state.get("mu"),
            f"mu_{name}",
            None,
            manifest,
            fitted,
            variables,
            coords,
            log_parameters=log_parameters,
            allow_linear=False,
            allow_random=False,
        )
        unused_vars, unused_coords = {}, {}
        pattern["sigma"] = prior_pattern(
            state.get("sigma"),
            f"sigma_{name}",
            None,
            manifest,
            False,
            unused_vars,
            unused_coords,
            allow_linear=False,
            allow_random=False,
        )
        if fitted:
            for batch in manifest.batch_effects:
                labels = [c.label for c in batch.categories]
                pattern[f"{batch.name}_sigma"] = prior_pattern(
                    state.get(f"{batch.name}_sigma"),
                    f"{batch.name}_sigma_{name}",
                    None,
                    manifest,
                    fitted,
                    variables,
                    coords,
                    log_parameters=log_parameters,
                    allow_linear=False,
                    allow_random=False,
                )
                coords[batch.name] = labels
                variables[f"normalized_{batch.name}_offset_{name}"] = (
                    "chain",
                    "draw",
                    batch.name,
                )
                offset = f"{batch.name}_offset_{name}"
                dimension = f"{offset}_dim_0"
                coords[dimension] = list(range(len(labels)))
                variables[offset] = ("chain", "draw", dimension)
        match(state, pattern)
    return pattern


def model_pattern(manifest, response=None, state=None):
    from pcntoolkit import BLR, HBR

    fitted = response is not None
    if type(state) is not dict:
        reject()
    is_hbr = manifest.adapter.profile == "hbr-native"
    pattern = primitive((HBR() if is_hbr else BLR()).to_dict())
    pattern.pop("_parameter_dimensions", None)
    name = response.name if fitted else "template"
    pattern.update(
        name=name, _name=name, is_fitted=fitted, is_from_dict=False, transfered=False
    )
    mapping = {
        b.name: {c.label: c.code for c in b.categories} for b in manifest.batch_effects
    }
    variables, coords = {}, {}
    if is_hbr:
        likelihood = state.get("likelihood", {})
        names = {
            "Normal": ("mu", "sigma"),
            "SHASHb": ("mu", "sigma", "epsilon", "delta"),
        }
        if likelihood.get("name") not in names:
            reject()
        pattern["likelihood"] = {"name": likelihood["name"]}
        log_parameters = set()
        for param in names[likelihood["name"]]:
            pattern["likelihood"][param] = prior_pattern(
                likelihood.get(param),
                param,
                None,
                manifest,
                fitted,
                variables,
                coords,
                log_parameters=log_parameters,
            )
        for key in ("draws", "tune", "cores", "chains", "vi_iterations", "vi_draws"):
            pattern[key] = COUNT
        for key, allowed in (
            ("nuts_sampler", {"nutpie", "pymc", "numpyro", "blackjax"}),
            ("init", {"auto", "adapt_diag", "jitter+adapt_diag"}),
        ):
            if state.get(key) not in allowed:
                reject()
            pattern[key] = state[key]
        if type(state.get("progressbar")) is not bool:
            reject()
        pattern.update(
            progressbar=state["progressbar"], be_maps=mapping if fitted else None
        )
        if "_parameter_dimensions" in state:
            cache = state["_parameter_dimensions"]
            if cache is not None and (
                type(cache) is not dict
                or any(type(v) is not int for v in cache.values())
            ):
                reject()
            expected = None
            if fitted and state["_parameter_dimensions"] is not None:
                expected = {}
                for variable, dimensions in variables.items():
                    if variable.startswith("normalized_"):
                        expected[variable + "_zerosum__"] = (
                            len(coords[dimensions[-1]]) - 1
                        )
                    elif "_offset_" not in variable:
                        # PyMC may cache the log-transformed free variable name.
                        key = variable
                        if variable in log_parameters and variable + "_log__" in cache:
                            key = variable + "_log__"
                        expected[key] = math.prod(
                            len(coords[d]) for d in dimensions[2:]
                        )
            pattern["_parameter_dimensions"] = expected
    else:
        # Ordinary BLR with safe scalar noise and the configured mean basis.
        basis, width = basis_pattern(
            state.get("basis_function_mean"), fitted, len(manifest.covariates)
        )
        pattern["basis_function_mean"] = basis
        basis_pattern(state.get("basis_function_var"), False, len(manifest.covariates))
        pattern["basis_function_var"] = state["basis_function_var"]
        if fitted:
            width += 1
            pattern.update(
                hyp=[NUMBER, NUMBER],
                be_maps=mapping,
                D=width,
                var_D=1,
                n_hyp=2,
                A=[[NUMBER] * width for _ in range(width)],
                m=[NUMBER] * width,
            )
    match(state, pattern)
    return pattern


def posterior_contract(state, manifest):
    variables, coords = {}, {}
    likelihood = state["likelihood"]
    for name in (k for k in likelihood if k != "name"):
        prior_pattern(likelihood[name], name, None, manifest, True, variables, coords)
    return variables, coords


def scaler_pattern(state):
    if type(state) is not dict:
        reject()
    kind = state.get("scaler_type")
    if kind == "standardize":
        pattern = dict(
            scaler_type=kind,
            adjust_outliers=False,
            m=NUMBER,
            s=POSITIVE,
            min=NUMBER,
            max=NUMBER,
        )
    elif kind == "id":
        pattern = dict(scaler_type=kind, adjust_outliers=False, min=NUMBER, max=NUMBER)
    else:
        raise CompatibilityError(
            "Portable models currently support standardize and identity scaling."
        )
    match(state, pattern)
    if state["min"] > state["max"]:
        reject()
    return pattern


def normalized_model(state, name):
    result = primitive(state)
    for key in ("N", "nlZ", "dnlZ", "idata_path"):
        result.pop(key, None)
    result["name"] = result["_name"] = name
    if type(result.get("is_from_dict")) is not bool:
        reject()
    result["is_from_dict"] = False
    return result


def fitted_state_digest(model):
    """Private release-receipt check; ignore output locations and lazy caches.

    This digest is never exported. It prevents a released wrapper whose native
    model was subsequently changed from claiming that release as its parent.
    """
    digest = hashlib.sha256()

    def metadata(value):
        digest.update(
            json.dumps(
                primitive(value), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )

    def regression(value, name):
        state = normalized_model(value.to_dict(), name)
        state.pop("_parameter_dimensions", None)
        return state

    top = primitive(model.to_dict())
    for key in (
        "name",
        "save_dir",
        "savemodel",
        "saveresults",
        "saveplots",
        "evaluate_model",
    ):
        top.pop(key, None)
    top["template_regression_model"] = regression(
        model.template_regression_model, "template"
    )
    metadata(top)
    for name in model.response_vars:
        metadata(regression(model[name], name))
        metadata(model.outscalers[name].to_dict())
        if hasattr(model[name], "idata"):
            posterior = model[name].idata["posterior"].to_dataset()
            for key in sorted(posterior.coords):
                array = posterior.coords[key]
                metadata([key, list(array.dims), array.values.tolist()])
            for key in sorted(posterior.data_vars):
                array = posterior[key]
                metadata([key, list(array.dims), list(array.shape), str(array.dtype)])
                digest.update(np.ascontiguousarray(array.values).tobytes())
    return digest.hexdigest()


def validate_shared_state(top, manifest):
    covariates = [c.name for c in manifest.covariates]
    ranges = {c: {"min": NUMBER, "max": NUMBER} for c in covariates}
    batches = {b.name: [c.label for c in b.categories] for b in manifest.batch_effects}
    if type(top) is not dict:
        reject()
    counts = top.get("inverse_batch_effect_counts", {})
    if type(counts) is not dict or set(counts) != set(batches):
        reject()
    for name, labels in batches.items():
        values = counts[name]
        if type(values) is not dict or len(values) != len(labels):
            reject()
        indices = []
        for key, label in values.items():
            parts = key.split("_")
            if len(parts) != 2 or not all(p.isdecimal() for p in parts):
                reject()
            index, count = map(int, parts)
            if (
                key != f"{index}_{count}"
                or not 0 < count <= 10**9
                or not 0 <= index < len(labels)
                or label != labels[index]
            ):
                reject()
            indices.append(index)
        if sorted(indices) != list(range(len(labels))):
            reject()
    expected = dict(
        name=None,
        save_dir=".",
        savemodel=False,
        saveresults=False,
        saveplots=False,
        evaluate_model=False,
        template_regression_model=model_pattern(
            manifest, state=top.get("template_regression_model")
        ),
        inscalers={
            c: scaler_pattern(top.get("inscalers", {}).get(c)) for c in covariates
        },
        is_fitted=True,
        inscaler=top.get("inscaler"),
        outscaler=top.get("outscaler"),
        y_transform=None,
        ptk_version=manifest.adapter.pcntoolkit_version,
        covariates=covariates,
        unique_batch_effects=batches,
        inverse_batch_effect_counts=counts,
        batch_effects_maps={
            b: {f"{i}_{i}": label for i, label in enumerate(labels)}
            for b, labels in batches.items()
        },
        batch_effect_covariate_ranges={
            b: {label: ranges for label in labels} for b, labels in batches.items()
        },
        covariate_ranges=ranges,
    )
    if top.get("inscaler") not in {"standardize", "id", "none"} or top.get(
        "outscaler"
    ) not in {"standardize", "id", "none"}:
        reject()
    if any(
        v["scaler_type"] != ("id" if top["inscaler"] == "none" else top["inscaler"])
        for v in top.get("inscalers", {}).values()
    ):
        reject()
    match(top, expected)
    for group in [
        top["covariate_ranges"],
        *[v for b in top["batch_effect_covariate_ranges"].values() for v in b.values()],
    ]:
        if any(r["min"] > r["max"] for r in group.values()):
            reject()


def validate_regression(regression, manifest, response):
    if type(regression) is not dict:
        reject()
    match(
        regression,
        {
            "model": model_pattern(manifest, response, regression.get("model")),
            "outscaler": scaler_pattern(regression.get("outscaler")),
        },
    )
    if manifest.adapter.profile == "blr-native":
        matrix = np.asarray(regression["model"]["A"])
        if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix).min() <= 0:
            reject()


KNOWN_ATTRS = {
    "created_at",
    "creation_library",
    "creation_library_version",
    "creation_library_language",
    "inference_library",
    "inference_library_version",
    "sample_dims",
    "sampling_time",
    "tuning_steps",
}


def posterior_dataset(ds, manifest, state, *, source, max_bytes):
    """Rebuild only expected numeric parameters and generated model coordinates."""
    if not set(ds.attrs) <= (KNOWN_ATTRS if source else set()):
        reject()
    sizes = ds.sizes
    if not sizes.get("chain") or not sizes.get("draw") or ds.nbytes > max_bytes:
        reject()
    dims, coords = posterior_contract(state, manifest)
    coords.update(chain=np.arange(sizes["chain"]), draw=np.arange(sizes["draw"]))
    if set(ds.data_vars) != set(dims) or set(ds.coords) != set(coords):
        reject()
    for name, values in coords.items():
        if (
            ds[name].dims != (name,)
            or ds[name].attrs
            or not np.array_equal(ds[name].values, values)
        ):
            reject()
    data = {}
    for name in sorted(dims):
        value = ds[name]
        if value.attrs or value.dims != dims[name] or value.dtype.kind not in "iuf":
            reject()
        values = value.values.copy()
        if not np.isfinite(values).all():
            reject()
        data[name] = (dims[name], values)
    clean = xr.Dataset(data, coords=coords)
    if clean.nbytes > max_bytes:
        reject()
    return clean


def native_posterior(tree, manifest, state, max_bytes):
    allowed = {
        "posterior",
        "observed_data",
        "constant_data",
        "sample_stats",
        "log_likelihood",
        "posterior_predictive",
        "predictions",
    }
    if (
        tree is None
        or not set(tree.children) <= allowed
        or "posterior" not in tree.children
        or tree.attrs
        or tree.data_vars
        or tree["posterior"].children
    ):
        reject()
    return posterior_dataset(
        tree["posterior"].to_dataset(),
        manifest,
        state,
        source=True,
        max_bytes=max_bytes,
    )


def _native_types(regression):
    from pcntoolkit import BLR, HBR
    from pcntoolkit.math_functions import (
        basis_function as bf,
        prior as pr,
        likelihood as lk,
    )

    def basis(value):
        if type(value) not in (
            bf.LinearBasisFunction,
            bf.BsplineBasisFunction,
            bf.PolynomialBasisFunction,
        ):
            reject()

    def prior(value):
        if type(value) is pr.Prior:
            return
        if type(value) is pr.RandomPrior:
            for item in (value.mu, value.sigma, *value.sigmas.values()):
                prior(item)
        elif type(value) is pr.LinearPrior:
            basis(value.basis_function)
            prior(value.slope)
            prior(value.intercept)
        else:
            reject()

    if type(regression) is HBR:
        if type(regression.likelihood) not in (
            lk.NormalLikelihood,
            lk.SHASHbLikelihood,
        ):
            reject()
        for name in ("mu", "sigma", "epsilon", "delta"):
            if hasattr(regression.likelihood, name):
                prior(getattr(regression.likelihood, name))
    elif type(regression) is BLR:
        basis(regression.basis_function_mean)
        basis(regression.basis_function_var)
    else:
        reject()


def validate_adaptation_state(model, *, operation="fit"):
    """Check an HBR state, including transfer priors when validating a child."""
    from types import SimpleNamespace
    from pcntoolkit import HBR

    if type(model.template_regression_model) is not HBR:
        raise CompatibilityError(
            "Transfer and extension currently support HBR models only."
        )
    description = SimpleNamespace(
        adapter=SimpleNamespace(profile="hbr-native"),
        covariates=list(model.covariates),
        batch_effects=[
            SimpleNamespace(
                name=name,
                categories=[
                    SimpleNamespace(label=label, code=i)
                    for i, label in enumerate(labels)
                ],
            )
            for name, labels in model.unique_batch_effects.items()
        ],
        lineage=SimpleNamespace(operation=operation),
    )
    for name, regression in [
        (None, model.template_regression_model),
        *model.regression_models.items(),
    ]:
        _native_types(regression)
        model_pattern(
            description,
            SimpleNamespace(name=name) if name is not None else None,
            normalized_model(regression.to_dict(), name or "template"),
        )


def export_state(model, manifest, root, max_bytes):
    from pcntoolkit import NormativeModel, HBR, BLR
    from pcntoolkit.math_functions.scaler import StandardScaler, IdentityScaler

    if type(model) is not NormativeModel or model.is_fitted is not True:
        raise CompatibilityError("Supply a fitted native backend owned by MEGaNorm.")
    names = {r.name for r in manifest.responses}
    cls = HBR if manifest.adapter.profile == "hbr-native" else BLR
    if (
        set(model.regression_models) != names
        or set(model.outscalers) != names
        or list(model.response_vars) != [r.name for r in manifest.responses]
        or any(
            type(model[name]) is not cls or model[name].name != name for name in names
        )
        or type(model.template_regression_model) is not cls
    ):
        reject()
    for scaler in (*model.inscalers.values(), *model.outscalers.values()):
        if type(scaler) not in (StandardScaler, IdentityScaler):
            reject()
        if set(vars(scaler)) != (
            {"adjust_outliers", "m", "s", "min", "max"}
            if type(scaler) is StandardScaler
            else {"adjust_outliers", "min", "max"}
        ):
            reject()
    for regression in (
        model.template_regression_model,
        *model.regression_models.values(),
    ):
        _native_types(regression)
    top = primitive(model.to_dict())
    top.update(
        name=None,
        save_dir=".",
        savemodel=False,
        saveresults=False,
        saveplots=False,
        evaluate_model=False,
    )
    top["template_regression_model"] = normalized_model(
        top["template_regression_model"], "template"
    )
    validate_shared_state(top, manifest)
    (root / "model").mkdir()
    write_json(root / "model/normative_model.json", top)
    remaining = max_bytes
    for response in manifest.responses:
        regression = {
            "model": normalized_model(model[response.name].to_dict(), response.name),
            "outscaler": primitive(model.outscalers[response.name].to_dict()),
        }
        validate_regression(regression, manifest, response)
        if regression["outscaler"]["scaler_type"] != (
            "id" if top["outscaler"] == "none" else top["outscaler"]
        ):
            reject()
        sub = root / "model" / response.storage_key
        sub.mkdir()
        write_json(sub / "regression_model.json", regression)
        if manifest.adapter.profile == "hbr-native":
            ds = native_posterior(
                model[response.name].idata, manifest, regression["model"], remaining
            )
            remaining -= ds.nbytes
            write_posterior(ds, sub / "idata.nc")


def write_json(path, state):
    path.write_text(
        json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


def write_posterior(ds, path):
    ds.to_netcdf(
        path,
        engine="scipy",
        format="NETCDF3_64BIT",
        encoding={n: {"_FillValue": None} for n in ds.variables},
    )


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_posterior(path, manifest, state, max_bytes):
    with path.open("rb") as stream:
        if stream.read(4) not in (b"CDF\x01", b"CDF\x02"):
            reject()
    with xr.open_dataset(path, engine="scipy", decode_times=False) as ds:
        clean = posterior_dataset(
            ds, manifest, state, source=False, max_bytes=max_bytes
        )
    with tempfile.TemporaryDirectory(prefix="meganorm-posterior-") as temp:
        canonical = Path(temp) / "posterior.nc"
        write_posterior(clean, canonical)
        if file_hash(canonical) != file_hash(path):
            reject()
    return clean


def validate_payload(root, manifest, read_json, max_bytes):
    from .recipe import validate_recipe, canonical

    recipe = read_json(root / "recipe.json")
    validate_recipe(recipe, manifest)
    if (root / "recipe.json").read_bytes() != canonical(recipe):
        reject()
    if (root / "datasets.json").read_bytes() != canonical(
        [d.model_dump(mode="json") for d in manifest.metadata.datasets]
    ):
        reject()
    top = read_json(root / "model/normative_model.json")
    validate_shared_state(top, manifest)
    remaining = max_bytes
    for response in manifest.responses:
        sub = root / "model" / response.storage_key
        regression = read_json(sub / "regression_model.json")
        validate_regression(regression, manifest, response)
        if regression["outscaler"]["scaler_type"] != (
            "id" if top["outscaler"] == "none" else top["outscaler"]
        ):
            reject()
        if manifest.adapter.profile == "hbr-native":
            remaining -= read_posterior(
                sub / "idata.nc", manifest, regression["model"], remaining
            ).nbytes


def restore_basis(basis, state):
    for key, value in state.items():
        if key != "basis_function":
            setattr(basis, key, copy.deepcopy(value))


def restore_prior(prior, state):
    """Restore validated fitted fields that native constructors intentionally reset."""
    from pcntoolkit.math_functions.prior import BasePrior

    prior.dims = copy.deepcopy(state["dims"])
    if state["type"] == "LinearPrior":
        restore_basis(prior.basis_function, state["basis_function"])
        restore_prior(prior.slope, state["slope"])
        restore_prior(prior.intercept, state["intercept"])
        for key in ("covariate_dims", "one_dimensional"):
            if key in state:
                setattr(prior, key, copy.deepcopy(state[key]))
    elif state["type"] == "RandomPrior":
        restore_prior(prior.mu, state["mu"])
        restore_prior(prior.sigma, state["sigma"])
        prior.sigmas = {
            key[:-6]: BasePrior.from_dict(copy.deepcopy(value), version="1.4.0")
            for key, value in state.items()
            if key.endswith("_sigma")
        }


def restore_backend(root, manifest, max_bytes):
    from pcntoolkit import NormativeModel

    states, posteriors = {}, {}
    remaining = max_bytes
    for response in manifest.responses:
        sub = root / "model" / response.storage_key
        state = json.loads((sub / "regression_model.json").read_text())["model"]
        states[response.name] = state
        if manifest.adapter.profile == "hbr-native":
            path = sub / "idata.nc"
            ds = read_posterior(path, manifest, state, remaining)
            remaining -= ds.nbytes
            posteriors[response.name] = ds
            path.unlink()
            xr.DataTree.from_dict({"posterior": ds}).to_netcdf(path)
    model = NormativeModel.load(str(root))
    model.savemodel = model.saveresults = model.saveplots = model.evaluate_model = False
    model.save_dir = "."
    model.response_vars = [r.name for r in manifest.responses]
    model.regression_models = {name: model[name] for name in model.response_vars}
    model.outscalers = {name: model.outscalers[name] for name in model.response_vars}
    template = json.loads((root / "model/normative_model.json").read_text())[
        "template_regression_model"
    ]
    for reg, state in [
        (model.template_regression_model, template),
        *[(model[name], states[name]) for name in model.response_vars],
    ]:
        if "_parameter_dimensions" in state:
            reg._parameter_dimensions = copy.deepcopy(state["_parameter_dimensions"])
        if manifest.adapter.profile == "hbr-native":
            for name in (k for k in state["likelihood"] if k != "name"):
                restore_prior(getattr(reg.likelihood, name), state["likelihood"][name])
            if reg.is_fitted:
                reg.idata.close()
                reg.idata = xr.DataTree.from_dict({"posterior": posteriors[reg.name]})
        else:
            for key in ("basis_function_mean", "basis_function_var"):
                restore_basis(getattr(reg, key), state[key])
    return model
