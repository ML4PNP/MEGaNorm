"""Detached response-batched fitting, prediction, transfer and extension."""

import copy
import math
import os
import shlex
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr
from pcntoolkit import HBR, Runner
from pcntoolkit import NormativeModel as NativeModel

from meganorm.sharing.pcn_adapter import primitive, validate_adaptation_state
from meganorm.sharing.versions import capture_runtime_versions
from meganorm.utils.model_output import model_operation, model_output, sampling_progress

from .._modeling import (
    _native_update,
    _subset_backend,
    _synthetic_design,
    extract_test_outputs,
    finish_adaptation,
    prepare_adaptation,
    prepare_data,
)
from ..executors import SlurmExecutor
from ..modeling import NormativeModel
from ..results import FeatureDataset, PredictionResults
from . import scheduler
from .checkpoint import (
    CoordinationError,
    _digest,
    _dump,
    _gate,
    _load,
    _receipt,
    _save,
    _state,
    _write_json,
)
from .scheduler import _lookup, _scheduler_states


@model_operation("Fit submission")
def submit_fit(
    executor,
    model,
    features,
    *,
    responses,
    batch_size=1,
    test_data=None,
    train_fraction=0.8,
    random_state=42,
    verbosity="normal",
):
    if not isinstance(model, NormativeModel) or not isinstance(model.estimator, HBR):
        raise ValueError("Detached fitting requires a MEGaNorm HBR model.")
    if not isinstance(features, FeatureDataset):
        raise TypeError(
            "Pass the collected FeatureDataset as the second argument to submit()."
        )
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if model.estimator.cores > executor.cpus_per_task:
        raise ValueError("Request at least as many CPUs per job as HBR cores.")
    root = model.output_dir
    for source in (features, test_data):
        if isinstance(source, FeatureDataset) and root.is_relative_to(
            source.output_dir.resolve()
        ):
            raise ValueError("Choose a model directory outside the feature run.")
    executor.check_environment()
    plan = model._prepare_fit(
        features, responses, test_data, train_fraction, random_state
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(
            "Choose an empty model output directory or reopen the existing fit."
        )
    run = ModelRun(root)
    directory = run.directory
    # Stage all inputs before publishing a resumable run or contacting SLURM.
    with TemporaryDirectory(dir=root, prefix=".prepare-fit-") as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir(mode=0o700)
        runtime = capture_runtime_versions()
        _dump(staging / "plan.pkl", (model, plan, runtime))
        count = math.ceil(len(plan.responses) / batch_size)
        # NormData.chunk uses exactly the same strided response batches as Runner.
        tests = plan.test.chunk(count) if plan.test is not None else [None] * count
        batches = []
        for i, (train, test) in enumerate(
            zip(plan.train.chunk(count), tests, strict=True)
        ):
            batch_dir = staging / str(i)
            batch_dir.mkdir()
            _dump(batch_dir / "input.pkl", (model, train, test, runtime))
            batches.append(
                dict(
                    responses=train.response_vars.values.tolist(),
                    attempt=0,
                    id=None,
                    state="NEW",
                )
            )
        state = dict(
            version=3,
            verbosity=verbosity,
            root=str(root),
            responses=list(plan.responses),
            resources=asdict(executor),
            cores=model.estimator.cores,
            batches=batches,
        )
        _save(staging, state)
        staging.rename(directory)
    with _gate(directory):
        run._submit(state, range(count))
    return run


def _run_batch(directory, attempt):
    if _state(directory.parent).get("operation", "fit") != "fit":

        return run_batch(directory, attempt)
    model, train, test, runtime = _load(directory / "input.pkl")
    if runtime != capture_runtime_versions():
        raise ValueError("Worker runtime differs from submission.")
    output = directory / str(attempt)
    output.mkdir()
    verbosity = _state(directory.parent).get("verbosity", "normal")
    with model_output(verbosity, "Fit batch"):
        backend = NativeModel(
            template_regression_model=model.estimator,
            name=model.name,
            inscaler=model.input_scaler,
            outscaler=model.output_scaler,
            savemodel=False,
            saveplots=model.save_plots,
            saveresults=False,
            evaluate_model=model.evaluate,
            save_dir=str(output),
        )
        runner = Runner(log_dir=str(output), temp_dir=str(output))
        with sampling_progress(backend, verbosity):
            if test is None:
                runner.get_fit_chunk_fn(backend, str(output))(train)
            else:
                runner.get_fit_predict_chunk_fn(backend, str(output))(train, test)
    responses = train.response_vars.values.tolist()
    if backend.response_vars != responses or any(
        backend[r].name != r or not backend[r].is_fitted for r in responses
    ):
        raise ValueError("Incomplete or mislabelled HBR batch.")
    # Keep fitted priors, scalers and sampler stats. A native HBR reload drops
    # sampler stats and reinitializes fitted fields on some prior classes.
    # PyMC rebuilds its process-local graph when it next needs one.
    for response in responses:
        backend[response].pymc_model = None
    checkpoint = output / "results.pkl"
    _dump(checkpoint, (backend, train, test))
    _write_json(
        output / "complete.json",
        dict(
            responses=responses,
            sha256=_digest(checkpoint),
        ),
    )


@dataclass(frozen=True)
class ModelRun:
    """A detached model operation, identified by its original output directory."""

    output_dir: Path

    @property
    def directory(self):
        return self.output_dir / ".meganorm-fit"

    @property
    def log_dir(self):
        return self.output_dir / "logs"

    @classmethod
    def open(cls, output_dir):
        run = cls(Path(output_dir).expanduser().resolve())
        directory = run.directory
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"No detached model run in {run.output_dir}.")
        if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
            raise PermissionError("Open only your own private model checkpoints.")
        state = _state(directory)
        if (
            state["version"] not in (1, 2, 3)
            or state["root"] != str(run.output_dir)
            or state.get("operation", "fit")
            not in ("fit", "predict", "transfer", "extend", "simulate")
        ):
            raise ValueError("Unsupported or relocated model run.")
        return run

    @property
    def responses(self):
        return tuple(_state(self.directory)["responses"])

    @property
    def operation(self):
        """Name of the submitted model operation."""
        return _state(self.directory).get("operation", "fit")

    def _submit(self, state, indices):
        self.log_dir.mkdir(mode=0o700, exist_ok=True)
        resources = SlurmExecutor(**state["resources"])
        for i in indices:
            batch = state["batches"][i]
            attempt = batch["attempt"] + 1
            name = "mgn-" + state.get("operation", "fit") + "-" + uuid4().hex
            stem = self.log_dir / f"batch-{i}-attempt-{attempt}"
            batch.update(
                attempt=attempt,
                name=name,
                id=None,
                state="SUBMITTING",
                started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                log=str(stem) + ".err",
            )
            _save(self.directory, state)
            args = [
                "sbatch",
                "--parsable",
                "--no-requeue",
                f"--job-name={name}",
                f"--cpus-per-task={resources.cpus_per_task}",
                f"--time={resources.time}",
                f"--mem={resources.memory}",
                f"--error={batch['log'].replace('%','%%')}",
                f"--output={str(stem).replace('%','%%')}.out",
            ]
            for key in ("partition", "account"):
                if value := getattr(resources, key):
                    args.append(f"--{key}={value}")
            script = (
                "#!/bin/sh\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\nexec "
                + shlex.join(
                    [
                        sys.executable,
                        "-m",
                        "meganorm.API._executors.modeling",
                        str(self.directory / str(i)),
                        str(attempt),
                    ]
                )
            )
            reply = scheduler._command(args, input=script + "\n")
            if reply.returncode:
                if "batch job submission failed:" in reply.stderr.lower() and not any(
                    term in reply.stderr.lower()
                    for term in ("timeout", "socket", "communication")
                ):
                    batch["state"] = "REJECTED"
                    _save(self.directory, state)
                raise CoordinationError(
                    f"Batch {i}: {reply.stderr}. Reopen {self.output_dir}."
                )
            batch.update(id=scheduler._slurm_job_id(reply.stdout), state="SUBMITTED")
            _save(self.directory, state)

    def _rows(self, state, *, verify=False):
        rows = []
        pending = []
        for i, b in enumerate(state["batches"]):
            phase = b["state"]
            if phase == "SUBMITTING":
                b.update(id=_lookup(b["name"], b["started"]), state="SUBMITTED")
                _save(self.directory, state)
                phase = b["state"]
            if phase == "SUBMITTED":
                output = self.directory / str(i) / str(b["attempt"])
                # A committed worker receipt remains usable after accounting expires.
                if (output / "complete.json").exists():
                    try:
                        _receipt(output, b["responses"], verify=verify)
                        phase = "COMPLETED"
                    except (OSError, ValueError, KeyError):
                        phase = "INVALID_OUTPUT"
                else:
                    pending.append(b)
            rows.append(
                dict(
                    batch=i,
                    responses=tuple(b["responses"]),
                    job_id=b["id"],
                    state=phase,
                    stderr=b.get("log"),
                )
            )
        scheduler = _scheduler_states(pending)
        for row in rows:
            if row["state"] == "SUBMITTED":
                phase = scheduler.get(row["job_id"], "UNKNOWN")
                if phase == "COMPLETED":
                    i = row["batch"]
                    b = state["batches"][i]
                    output = self.directory / str(i) / str(b["attempt"])
                    try:
                        _receipt(output, b["responses"], verify=verify)
                    except (OSError, ValueError, KeyError):
                        phase = "INVALID_OUTPUT"
                row["state"] = phase
        return pd.DataFrame(rows).set_index("batch")

    def status(self):
        """Show one row per response batch with the latest job and stderr path."""
        with _gate(self.directory):
            return self._rows(_state(self.directory))

    def resubmit(self, *, executor=None):
        """Retry failed or unsubmitted batches; leave completed and active jobs alone."""
        with _gate(self.directory):
            state = _state(self.directory)
            rows = self._rows(state, verify=True)
            eligible = rows.state.isin(
                (scheduler._FAILED_STATES - {"CANCELLED"})
                | {"NEW", "REJECTED", "INVALID_OUTPUT"}
            )
            if executor is not None:
                if (
                    not isinstance(executor, SlurmExecutor)
                    or executor.cpus_per_task < state["cores"]
                ):
                    raise ValueError(
                        "Supply a SlurmExecutor with sufficient CPUs for the fitted HBR settings."
                    )
                state["resources"] = asdict(executor)
            self._submit(state, rows.index[eligible])
        return self

    def cancel(self):
        """Cancel active batch jobs belonging to this model run."""
        with _gate(self.directory):
            state = _state(self.directory)
            rows = self._rows(state)
            for i, row in rows.iterrows():
                if row.state == "NEW":
                    state["batches"][i]["state"] = "CANCELLED"
                elif row.state in {
                    "PENDING",
                    "RUNNING",
                    "CONFIGURING",
                    "SUSPENDED",
                    "REQUEUED",
                }:
                    reply = scheduler._command(["scancel", row.job_id])
                    if reply.returncode:
                        raise CoordinationError(reply.stderr)
                elif row.state == "UNKNOWN":
                    raise CoordinationError(
                        f"Unresolved scheduler state for batch {i}."
                    )
            _save(self.directory, state)

    def collect(self):
        """Wait and validate all batches, preserving participant and response order.

        Fit returns (NormativeModel, NormativeResults), predict returns
        PredictionResults, and transfer/extend return a shareable NormativeModel.
        Interrupting collection leaves submitted jobs running. Repeated collection
        revalidates checkpoints and reuses the already published outputs.
        """
        while True:
            with _gate(self.directory):
                state = _state(self.directory)
                rows = self._rows(state)
                if rows.state.eq("COMPLETED").all():
                    return self._assemble(state)
                blocked = ~rows.state.isin(
                    {
                        "RUNNING",
                        "SUBMITTED",
                        "PENDING",
                        "COMPLETED",
                        "CONFIGURING",
                        "COMPLETING",
                        "SUSPENDED",
                        "REQUEUED",
                    }
                )
                if blocked.any():
                    raise CoordinationError(
                        f"Incomplete {state.get('operation', 'fit')}. Inspect status and batch logs:\n{rows[blocked]}"
                    )
            time.sleep(scheduler._POLL)

    def _assemble(self, state):
        if state.get("operation", "fit") != "fit":

            return assemble(self, state)
        model, plan, runtime = _load(self.directory / "plan.pkl")
        expected = list(plan.responses)
        if expected != state["responses"]:
            raise ValueError("Response contract differs from the submitted fit.")
        parts = []
        trains, tests = [], []
        for i, b in enumerate(state["batches"]):
            names = expected[i :: len(state["batches"])]
            output = self.directory / str(i) / str(b["attempt"])
            try:
                _receipt(output, names, verify=True)
                part, train, test = _load(output / "results.pkl")
                if (
                    part.response_vars != names
                    or set(part.regression_models) != set(names)
                    or set(part.outscalers) != set(names)
                    or any(part[r].name != r or not part[r].is_fitted for r in names)
                ):
                    raise ValueError("Response model identity mismatch.")
                for original, chunk, group in (
                    (plan.train, train, trains),
                    (plan.test, test, tests),
                ):
                    if original is None and chunk is None:
                        continue
                    if (
                        original is None
                        or chunk is None
                        or list(chunk.response_vars.values) != names
                        or not chunk.subject_ids.equals(original.subject_ids)
                    ):
                        raise ValueError("Participant or response identity mismatch.")
                    group.append(chunk)
            except (OSError, ValueError, KeyError) as error:
                b["state"] = "INVALID_OUTPUT"
                _save(self.directory, state)
                raise CoordinationError(
                    f"Invalid output for batch {i}: {error}. Use resubmit()."
                ) from error
            parts.append(part)
        backend = parts[0]
        models = {r: p.regression_models[r] for p in parts for r in p.response_vars}
        scalers = {r: p.outscalers[r] for p in parts for r in p.response_vars}
        backend.response_vars = expected
        backend.regression_models = {r: models[r] for r in expected}
        backend.outscalers = {r: scalers[r] for r in expected}
        legacy = state["version"] < 3
        folder = self.output_dir / "Normative_models" if legacy else self.output_dir
        backend.set_save_dir(str(folder))
        backend.savemodel = model.save_models
        backend.saveresults = legacy and model.evaluate

        def combine(chunks):
            merged = xr.concat(
                [xr.Dataset(chunk.data_vars, coords=chunk.coords) for chunk in chunks],
                dim="response_vars",
                data_vars="minimal",
                coords="minimal",
                compat="equals",
                join="exact",
            ).sel(response_vars=expected)
            merged.attrs = chunks[0].attrs.copy()
            return type(chunks[0]).from_xarray(chunks[0].name, merged)

        plan.train = combine(trains)
        plan.test = combine(tests) if tests else None
        attempts = [b["attempt"] for b in state["batches"]]
        publish = state.get("collected") != attempts
        if publish:
            if model.save_models:
                backend.save()
            for data in (plan.train, plan.test):
                if legacy and data is not None and model.evaluate:
                    data.save_results(str(folder / "results"))
            if model.save_plots:
                for i, b in enumerate(state["batches"]):
                    source = self.directory / str(i) / str(b["attempt"]) / "plots"
                    if source.exists():
                        shutil.copytree(
                            source, folder / "plots" / f"batch-{i}", dirs_exist_ok=True
                        )
        results = model._finish_fit(
            plan, backend, runtime, write=publish, legacy=legacy
        )
        if publish:
            state["collected"] = attempts
            _save(self.directory, state)
        return model, results


@model_operation("Model submission")
def submit_operation(
    executor,
    model,
    features=None,
    *,
    operation,
    output_dir,
    batch_size=1,
    n_synth_samples=None,
    verbosity="normal",
    **simulation_options,
):
    from .. import _simulation

    if simulation_options and operation != "simulate":
        raise TypeError("Simulation options apply only to simulate.")
    if operation not in ("predict", "transfer", "extend", "simulate"):
        raise ValueError(
            "operation must be 'fit', 'predict', 'transfer', 'extend', or 'simulate'."
        )
    if operation != "simulate" and not isinstance(model.estimator, HBR):
        raise ValueError("Detached model operations require an HBR model.")
    if operation != "simulate" and not isinstance(features, FeatureDataset):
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
    simulation = None
    if operation == "simulate":
        if features is not None and "design" in simulation_options:
            raise TypeError("Supply the design once.")
        if root.exists() or (
            model.output_dir and root.is_relative_to(Path(model.output_dir).resolve())
        ):
            raise ValueError(
                "Choose a new simulation directory outside the fitted model."
            )
        frame, responses, seed = _simulation.prepare(
            model, simulation_options.pop("design", features), **simulation_options
        )
        simulation = _simulation.metadata(model, responses, seed)
        prepared = _simulation.native_design(frame, model._backend, responses)
    elif operation == "predict":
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
    cores = (
        1
        if simulation
        else max(
            model.estimator.cores,
            *(r.cores for r in model._backend.regression_models.values()),
        )
    )
    if executor.cpus_per_task < cores:
        raise ValueError("Request at least as many CPUs per job as HBR cores.")
    executor.check_environment()
    snapshot = None
    if simulation is None:
        responses = list(model._backend.response_vars)
        snapshot = copy.copy(model)
        snapshot._backend = _subset_backend(model._backend, responses)
    design = (
        _synthetic_design(
            snapshot._backend,
            adaptation.lineage["n_synth_samples"],
            model._categorical_levels,
        )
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
                        _subset_backend(model._backend, names),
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
            if simulation is not None:
                state["simulation"] = simulation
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
        if operation == "simulate":
            from .._simulation import draw

            result = draw(parent, local, state["simulation"]["random_state"], verbosity)
        elif operation == "predict":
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
            if plan.operation == "simulate":
                if (
                    not isinstance(part, pd.DataFrame)
                    or tuple(part.index) != ids
                    or list(part.columns) != names
                    or not np.isfinite(part.to_numpy()).all()
                ):
                    raise ValueError("Misaligned or nonfinite simulation batch.")
            elif plan.operation == "predict":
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
    if plan.operation in ("transfer", "extend") and any(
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
    if plan.operation == "simulate":
        result = pd.concat(
            [plan.frame, pd.concat(parts, axis=1).loc[:, expected]], axis=1
        )
        result.attrs = state["simulation"]
        if publish:
            with TemporaryDirectory(dir=run.output_dir) as temporary:
                path = Path(temporary) / "simulation.csv"
                result.to_csv(path)
                path.replace(run.output_dir / path.name)
            _write_json(run.output_dir / "simulation.json", result.attrs)
    elif plan.operation == "predict":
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


if __name__ == "__main__":
    _run_batch(Path(sys.argv[1]), int(sys.argv[2]))
