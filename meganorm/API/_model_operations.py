"""Response-batched reuse of fitted models through the shared detached runner."""

import copy
from dataclasses import asdict
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr
from pcntoolkit import HBR, NormData

from meganorm.sharing.pcn_adapter import primitive, validate_adaptation_state
from meganorm.sharing.versions import capture_runtime_versions
from meganorm.utils.model_output import model_operation, model_output, sampling_progress
from ._adaptation import prepare_adaptation, finish_adaptation, _native_update
from ._detached import _gate
from ._model_run import ModelRun, _dump, _load, _state, _save, _receipt
from ._pcntoolkit import prepare_data, extract_test_outputs
from ._worker import _digest, _write_json
from .executors import CoordinationError
from .results import FeatureDataset, PredictionResults


def _subset_backend(backend, responses):
    """Copy only the requested fitted IDPs, without process-local PyMC graphs."""
    part = copy.copy(backend)
    part.response_vars = list(responses)
    part.outscalers = {r: backend.outscalers[r] for r in responses}
    part.regression_models = {r: copy.copy(backend[r]) for r in responses}
    for regression in part.regression_models.values():
        regression.pymc_model = None
    part = copy.deepcopy(part)
    part.savemodel = part.saveresults = part.saveplots = part.evaluate_model = False
    return part


def _synthetic_design(parent, count):
    """Use native sampling once; workers synthesize responses on this same design."""
    batches = parent.sample_batch_effects(count)
    covariates = parent.sample_covariates(batches, True)
    for name, labels in parent.unique_batch_effects.items():
        if not set(labels) <= set(
            batches.sel(batch_effect_dims=name).values.astype(str)
        ):
            raise ValueError(
                "Synthetic reference sampling omitted a batch category; increase n_synth_samples and retry."
            )
    if not np.isfinite(covariates.values).all():
        raise ValueError("Synthetic reference covariates must be finite.")
    return NormData(
        name="synthesized",
        data_vars={
            "X": covariates,
            "batch_effects": batches,
            "subject_ids": xr.DataArray(np.arange(count), dims=("observations",)),
        },
        coords={
            "observations": np.arange(count),
            "response_vars": parent.response_vars,
        },
        attrs={"real_ids": False},
    )


@model_operation("Model submission")
def submit_operation(
    executor,
    model,
    features,
    *,
    operation,
    output_dir,
    batch_size=1,
    n_synth_samples=None,
    verbosity="normal",
):
    if operation not in ("predict", "transfer", "extend"):
        raise ValueError("operation must be 'fit', 'predict', 'transfer', or 'extend'.")
    if not isinstance(model.estimator, HBR):
        raise ValueError("Detached model operations require an HBR model.")
    if not isinstance(features, FeatureDataset):
        raise TypeError("Pass a collected FeatureDataset to submit().")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if operation != "extend" and n_synth_samples is not None:
        raise ValueError("n_synth_samples applies only to extension.")
    root = Path(output_dir).expanduser().absolute()
    if root.is_symlink():
        raise FileExistsError("Model output directory already exists.")
    root = root.resolve()
    adaptation = None
    if operation == "predict":
        frame = model._prepare_prediction(features)
        if root.exists() or root.is_symlink():
            raise FileExistsError("Prediction output directory already exists.")
        protected = [features.output_dir, *features.paths.values(), model.output_dir]
        if features._provenance is not None:
            protected += [p for _, p in features._provenance._dataset_roots]
        if any(
            root.is_relative_to(Path(p).resolve()) for p in protected if p is not None
        ):
            raise ValueError(
                "Prediction output must be outside model and input data directories."
            )
        prepared = prepare_data(
            frame.reset_index(),
            responses=model._backend.response_vars,
            covariates=model.covariates,
            batch_effects=model.batch_effects,
            participant_id=model.participant_id,
            train_fraction=None,
            random_state=0,
        )
    else:
        adaptation = prepare_adaptation(
            model,
            features,
            operation=operation,
            output_dir=root,
            n_synth_samples=n_synth_samples,
        )
        frame, prepared = adaptation.frame, adaptation.prepared
    cores = max(
        model.estimator.cores,
        *(r.cores for r in model._backend.regression_models.values()),
    )
    if executor.cpus_per_task < cores:
        raise ValueError("Request at least as many CPUs per job as HBR cores.")
    executor.check_environment()
    responses = list(model._backend.response_vars)
    snapshot = copy.copy(model)
    snapshot._backend = _subset_backend(model._backend, responses)
    design = (
        _synthetic_design(snapshot._backend, adaptation.lineage["n_synth_samples"])
        if operation == "extend"
        else None
    )
    plan = SimpleNamespace(
        operation=operation,
        responses=responses,
        frame=frame,
        prepared=prepared,
        adaptation=adaptation,
    )
    settings = SimpleNamespace(
        name=model.name,
        save_models=False,
        save_plots=model.save_plots,
        evaluate=model.evaluate,
    )
    runtime = capture_runtime_versions()
    count = math.ceil(len(responses) / batch_size)
    # Claim a new run atomically; an existing parent directory is never cleared.
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    run = ModelRun(root)
    try:
        with TemporaryDirectory(dir=root, prefix=".prepare-model-") as temporary:
            staging = Path(temporary) / "checkpoint"
            staging.mkdir(mode=0o700)
            _dump(staging / "plan.pkl", (snapshot, plan, runtime))
            batches = []
            for i, chunk in enumerate(prepared.chunk(count)):
                names = chunk.response_vars.values.tolist()
                directory = staging / str(i)
                directory.mkdir()
                _dump(
                    directory / "input.pkl",
                    (
                        _subset_backend(snapshot._backend, names),
                        chunk,
                        design.sel(response_vars=names) if design is not None else None,
                        settings,
                        runtime,
                    ),
                )
                batches.append(dict(responses=names, attempt=0, id=None, state="NEW"))
            state = dict(
                version=2,
                operation=operation,
                verbosity=verbosity,
                root=str(root),
                responses=responses,
                cores=cores,
                resources=asdict(executor),
                batches=batches,
                n_synth_samples=(
                    adaptation.lineage["n_synth_samples"] if adaptation else None
                ),
            )
            _save(staging, state)
            staging.rename(run.directory)
    except BaseException:
        if not run.directory.exists():
            try:
                root.rmdir()
            except OSError:
                pass
        raise
    with _gate(run.directory):
        run._submit(state, range(count))
    return run


def run_batch(directory, attempt):
    parent, local, design, settings, runtime = _load(directory / "input.pkl")
    if runtime != capture_runtime_versions():
        raise ValueError("Worker runtime differs from submission.")
    state = _state(directory.parent)
    operation, verbosity = state["operation"], state["verbosity"]
    output = directory / str(attempt)
    output.mkdir()
    parent.save_dir = str(output / "reference")
    responses = local.response_vars.values.tolist()
    ids = tuple(local.subject_ids.values.astype(str))
    with model_output(verbosity, operation.capitalize() + " batch"):
        if operation == "predict":
            with sampling_progress(parent, verbosity):
                parent.predict(local)
            predictions, z_scores, _ = extract_test_outputs(
                parent, local, responses, evaluate=False
            )
            result = PredictionResults(predictions, z_scores, ids)
            _check_predictions(result, ids, responses)
        else:
            result = _native_update(
                parent,
                local,
                operation=operation,
                count=state["n_synth_samples"],
                work=output,
                settings=settings,
                verbosity=verbosity,
                synthetic_design=design,
            )
            for regression in result.regression_models.values():
                regression.pymc_model = None
    checkpoint = output / "results.pkl"
    _dump(checkpoint, (result, ids))
    _write_json(
        output / "complete.json", dict(responses=responses, sha256=_digest(checkpoint))
    )


def _check_predictions(result, ids, responses):
    if not isinstance(result, PredictionResults) or result.participant_index != ids:
        raise ValueError("Prediction participant identity mismatch.")
    for table in (result.predictions, result.z_scores):
        if (
            tuple(table.index) != ids
            or list(table.columns) != responses
            or not np.isfinite(table.to_numpy()).all()
        ):
            raise ValueError("Nonfinite or misaligned predictions.")


def _common_contract(backend):
    fields = (
        "covariates",
        "unique_batch_effects",
        "batch_effects_maps",
        "inverse_batch_effect_counts",
        "batch_effect_covariate_ranges",
        "covariate_ranges",
        "inscalers",
        "inscaler",
        "outscaler",
        "y_transform",
    )
    metadata = backend.to_dict()
    return primitive({key: metadata.get(key) for key in fields})


def assemble(run, state):
    model, plan, runtime = _load(run.directory / "plan.pkl")
    expected, ids = plan.responses, tuple(plan.frame.index)
    if expected != state["responses"] or plan.operation != state["operation"]:
        raise ValueError("Model operation contract differs from submission.")
    parts = []
    for i, batch in enumerate(state["batches"]):
        names = expected[i :: len(state["batches"])]
        output = run.directory / str(i) / str(batch["attempt"])
        try:
            if batch["responses"] != names:
                raise ValueError("Batch response contract differs from submission.")
            _receipt(output, names, verify=True)
            part, observed_ids = _load(output / "results.pkl")
            if observed_ids != ids:
                raise ValueError("Participant identity mismatch.")
            if plan.operation == "predict":
                _check_predictions(part, ids, names)
            else:
                validate_adaptation_state(part, operation=plan.operation)
                if (
                    part.response_vars != names
                    or set(part.regression_models) != set(names)
                    or set(part.outscalers) != set(names)
                    or any(part[r].name != r or not part[r].is_fitted for r in names)
                ):
                    raise ValueError("Response model identity mismatch.")
                if plan.operation == "transfer" and primitive(
                    part.to_dict()["inscalers"]
                ) != primitive(model._backend.to_dict()["inscalers"]):
                    raise ValueError(
                        "Transfer changed the fitted reference input scalers."
                    )
            parts.append(part)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            batch["state"] = "INVALID_OUTPUT"
            _save(run.directory, state)
            raise CoordinationError(
                f"Invalid output for batch {i}: {error}. Use resubmit()."
            ) from error
    if plan.operation != "predict" and any(
        _common_contract(part) != _common_contract(parts[0]) for part in parts[1:]
    ):
        # No inconsistent batch is a valid baseline for repairing the others.
        for batch in state["batches"]:
            batch["state"] = "INVALID_OUTPUT"
        _save(run.directory, state)
        raise CoordinationError(
            "Incompatible batch covariates, scalers or site categories. Use resubmit()."
        )
    attempts = [b["attempt"] for b in state["batches"]]
    publish = state.get("collected") != attempts
    if plan.operation == "predict":
        result = PredictionResults(
            pd.concat([p.predictions for p in parts], axis=1).loc[:, expected],
            pd.concat([p.z_scores for p in parts], axis=1).loc[:, expected],
            ids,
        )
        _check_predictions(result, ids, expected)
        if publish:
            with TemporaryDirectory(
                dir=run.output_dir, prefix=".collect-"
            ) as temporary:
                for name in ("predictions", "z_scores"):
                    path = Path(temporary) / f"{name}.csv"
                    getattr(result, name).to_csv(path)
                    path.replace(run.output_dir / path.name)
    else:
        backend = parts[0]
        regressions = {r: p[r] for p in parts for r in p.response_vars}
        scalers = {r: p.outscalers[r] for p in parts for r in p.response_vars}
        backend.response_vars = expected
        backend.regression_models = {r: regressions[r] for r in expected}
        backend.outscalers = {r: scalers[r] for r in expected}
        backend.set_save_dir(str(run.output_dir / "Normative_models"))
        backend.savemodel = model.save_models
        backend.saveresults = model.evaluate
        if publish and model.save_models:
            backend.save()
        if publish:
            for i, batch in enumerate(state["batches"]):
                source = (
                    run.directory / str(i) / str(batch["attempt"]) / "Normative_models"
                )
                for label in ("results", "plots"):
                    if (source / label).is_dir():
                        shutil.copytree(
                            source / label,
                            run.output_dir / "Normative_models" / label / f"batch-{i}",
                            dirs_exist_ok=True,
                        )
        result = finish_adaptation(
            model,
            plan.adaptation,
            backend,
            runtime,
            work=run.output_dir if publish else None,
        )
    if publish:
        state["collected"] = attempts
        _save(run.directory, state)
    return result
