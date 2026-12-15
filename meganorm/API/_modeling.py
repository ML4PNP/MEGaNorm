"""Data preparation and native PCNToolkit prediction and adaptation."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr
from pcntoolkit import NormData
from pcntoolkit import NormativeModel as NativeModel

from meganorm.sharing.errors import CompatibilityError
from meganorm.sharing.pcn_adapter import fitted_state_digest, validate_adaptation_state
from meganorm.sharing.recipe import PortableProvenance
from meganorm.sharing.versions import capture_runtime_versions
from meganorm.utils.model_output import sampling_progress

from ._provenance import _FitProvenance, _known_ids
from .results import FeatureDataset


def extract_test_outputs(model, test, responses, *, evaluate):
    """Return label-aligned original-scale predictions, deviations, and metrics."""
    try:
        if test.attrs.get("is_scaled") is not False:
            raise ValueError("test data are still scaled")
        ids = pd.Index(test.subject_ids.values.astype(str), name="participant_id")
        if ids.has_duplicates:
            raise ValueError("duplicate test participant IDs")
        tables = []
        for field in ("Yhat", "Z"):
            array = (
                test[field]
                .sel(response_vars=list(responses))
                .transpose("observations", "response_vars")
            )
            tables.append(
                pd.DataFrame(array.values.copy(), index=ids, columns=list(responses))
            )
        metrics = None
        if evaluate:
            array = (
                test["statistics"]
                .sel(response_vars=list(responses))
                .transpose("response_vars", "statistic")
            )
            metrics = pd.DataFrame(
                array.values.copy(),
                index=pd.Index(responses, name="response"),
                columns=array.statistic.values,
            )
        return *tables, metrics
    except (AttributeError, KeyError, ValueError, TypeError) as error:
        raise RuntimeError(f"Unsupported PCNtoolkit results schema: {error}") from error


def prepare_data(
    frame,
    *,
    responses,
    covariates,
    batch_effects,
    participant_id,
    train_fraction,
    random_state,
):
    """Prepare data without imputation or outlier removal.

    Delegate to prepare_nm_data when NormData accepts its outlier arguments;
    otherwise call NormData directly. Both paths use its native split.
    """
    import inspect

    from meganorm.src.normative_modeling import prepare_nm_data

    parameters = inspect.signature(NormData.from_dataframe).parameters
    if "remove_outliers_approach" in parameters or any(
        p.kind == p.VAR_KEYWORD for p in parameters.values()
    ):
        return prepare_nm_data(
            df=frame,
            response_vars=list(responses),
            covariate_list=list(covariates),
            batch_effect_list=list(batch_effects),
            subject_id_col_name=participant_id,
            train_split_size=train_fraction,
            random_state=random_state,
            missing_value_handling_method=None,
            remove_outliers=False,
        )
    data = NormData.from_dataframe(
        name="reference_data",
        dataframe=frame,
        covariates=list(covariates),
        batch_effects=list(batch_effects),
        response_vars=list(responses),
        subject_ids=participant_id,
        remove_Nan=False,
        remove_outliers=False,
    )
    if train_fraction is not None:
        return data.train_test_split(
            splits=(train_fraction, 1 - train_fraction),
            split_names=["train", "test"],
            random_state=random_state,
        )
    return data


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


def _synthetic_design(parent, count, categorical_levels=None):
    """Use native sampling once; workers synthesize responses on this same design."""
    batches = parent.sample_batch_effects(count)
    covariates = parent.sample_covariates(batches, True)
    for name, levels in (categorical_levels or {}).items():
        if count < len(levels):
            raise ValueError(
                f"Increase n_synth_samples to include all fitted {name} levels."
            )
        values = np.concatenate(
            [levels, np.random.choice(levels, size=count - len(levels))]
        )
        covariates.loc[dict(covariates=name)] = np.random.permutation(values)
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


def _native_update(
    parent, local, *, operation, count, work, settings, verbosity, synthetic_design=None
):
    """Use native statistical primitives while controlling ordering and outputs.

    PCNToolkit 1.4's NormativeModel.transfer/extend hard-code saving, plotting and
    evaluation. Its transfer also intersects responses through an unordered set.
    Delegate to HBR.transfer, NormativeModel.synthesize and NormativeModel.fit;
    keep their prior, basis, scaling and sampling mathematics unchanged.
    """
    child = NativeModel(
        copy.deepcopy(parent.template_regression_model),
        savemodel=settings.save_models,
        evaluate_model=settings.evaluate,
        saveresults=settings.evaluate,
        saveplots=settings.save_plots,
        inscaler=parent.inscaler,
        outscaler=parent.outscaler,
        y_transform=parent.y_transform,
        save_dir=str(work / "Normative_models"),
        name=settings.name,
    )
    responses = list(parent.response_vars)
    expected = {
        name: set(labels) for name, labels in local.unique_batch_effects.items()
    }
    if operation == "transfer":
        child.covariates = copy.deepcopy(parent.covariates)
        child.response_vars = responses
        child.inscalers = copy.deepcopy(parent.inscalers)
        child.outscalers = copy.deepcopy(parent.outscalers)
        child.preprocess(local)
        child.register_batch_effects(local)
        for response in responses:
            x, batch, mapping, y, _ = child.extract_data(
                local.sel(response_vars=response)
            )
            with sampling_progress(parent, verbosity):
                child[response] = parent[response].transfer(x, batch, mapping, y)
            child[response].progressbar = parent[response].progressbar
        child.is_fitted = True
        child.postprocess(local)
        if child.savemodel:
            child.save()
        child.predict(local)
        fitted = local
    else:
        synth = (
            parent.synthesize(data=synthetic_design)
            if synthetic_design is not None
            else parent.synthesize(
                n_samples=count, covariate_range_per_batch_effect=True
            )
        )
        parent.postprocess(synth)
        parent.postprocess(local)
        if synth.sizes["observations"] != count or any(
            not np.isfinite(synth[field].values).all() for field in ("X", "Y")
        ):
            raise ValueError(
                "PCNToolkit returned invalid synthetic reference observations."
            )
        for name, labels in parent.unique_batch_effects.items():
            observed = set(
                synth.batch_effects.sel(batch_effect_dims=name).values.astype(str)
            )
            if not set(labels) <= observed:
                raise ValueError(
                    "Synthetic reference sampling omitted a batch category; increase n_synth_samples and retry."
                )
            expected[name].update(labels)
        fitted = local.merge(synth).sel(
            response_vars=responses,
            covariates=list(parent.covariates),
            batch_effect_dims=list(parent.unique_batch_effects),
        )
        if fitted.sizes["observations"] != local.sizes["observations"] + count:
            raise RuntimeError(
                "PCNToolkit unexpectedly changed the combined observation count."
            )
        with sampling_progress(child, verbosity):
            child.fit(fitted)
    if (
        list(child.response_vars) != responses
        or list(child.covariates) != list(parent.covariates)
        or {name: set(labels) for name, labels in child.unique_batch_effects.items()}
        != expected
        or any(not child[name].is_fitted for name in responses)
        or any(not np.isfinite(fitted[field].values).all() for field in ("Yhat", "Z"))
    ):
        raise RuntimeError(
            "Adaptation returned incomplete model definitions, batch support or predictions."
        )
    return child


@dataclass
class _AdaptationPlan:
    prepared: object
    frame: pd.DataFrame
    root: Path
    record: object
    keys: frozenset
    known_ids: frozenset
    fitting_ids: frozenset
    lineage: dict
    datasets: dict


def prepare_adaptation(model, data, *, output_dir, operation, n_synth_samples=None):
    """Validate the complete adaptation before creating outputs or scheduling jobs."""
    frame = model._validated_input(data, operation)
    if json.loads(model._lineage_json)["operation"] == "transfer":
        raise ValueError(
            "Transferred models support local prediction and sharing; start from an original or extended reference for another adaptation."
        )
    validate_adaptation_state(model._backend)
    if (
        model._release_json is not None
        and fitted_state_digest(model._backend) != model._release_state_digest
    ):
        raise ValueError(
            "The reference model changed after its release. Export the current model before creating a shareable child."
        )
    count = None
    if operation == "extend":
        if not model.batch_effects:
            raise CompatibilityError(
                "Native HBR extension currently requires at least one batch-effect column."
            )
        count = (
            model._backend.n_fit_observations
            if n_synth_samples is None
            else n_synth_samples
        )
        if type(count) is not int or not 0 < count <= 10**9:
            raise ValueError("n_synth_samples must be a positive integer or None.")

    record = data._provenance if isinstance(data, FeatureDataset) else None
    source = data.data if isinstance(data, FeatureDataset) else data
    keys = (
        record.fitting_keys(source, model.participant_id, frame.index)
        if record
        else frozenset()
    )
    known_ids = _known_ids(source, model.participant_id)
    fitting_ids = frozenset(frame.index)
    previous = model._fit_provenance
    if previous is not None:
        overlap = (
            keys & previous.fitting_keys
            if record is not None
            else fitting_ids & previous.fitting_ids
        )
        if overlap:
            raise ValueError(
                "Adaptation participants overlap known parent fitting participants; supply an independent local cohort."
            )
        keys |= previous.fitting_keys
        known_ids |= previous.known_ids
        fitting_ids |= previous.fitting_ids
    root = Path(output_dir).expanduser().absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(
            "Adaptation output directory already exists; choose a new directory."
        )
    protected = [model.output_dir] if model.output_dir is not None else []
    if isinstance(data, FeatureDataset):
        protected += [data.output_dir, *data.paths.values()]
        if record is not None:
            protected += [path for _, path in record._dataset_roots]
        if "recording_paths" in data.manifest:
            protected += [
                path for paths in data.manifest.recording_paths for path in paths
            ]
    if any(
        root.resolve().is_relative_to(Path(path).resolve())
        for path in protected
        if path is not None
    ):
        raise ValueError(
            "Adaptation output must be outside parent model and input data directories."
        )

    # Snapshot release identity now; subsequent parent exports cannot relabel it.
    lineage = dict(
        operation=operation,
        parent=json.loads(model._release_json) if model._release_json else None,
        n_synth_samples=count,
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
    if tuple(prepared.subject_ids.values.astype(str)) != tuple(frame.index):
        raise RuntimeError(
            "PCNToolkit preparation unexpectedly changed local participants."
        )
    return _AdaptationPlan(
        prepared,
        frame,
        root,
        record,
        keys,
        known_ids,
        fitting_ids,
        lineage,
        (
            {str(k): int(v) for k, v in source.groupby("dataset").size().items()}
            if "dataset" in source
            else {}
        ),
    )


def finish_adaptation(model, plan, backend, runtime, *, work=None):
    """Restore the same MEGaNorm contract for inline and detached children."""
    frame, root, record = plan.frame, plan.root, plan.record
    keys, known_ids, fitting_ids = plan.keys, plan.known_ids, plan.fitting_ids
    lineage = plan.lineage
    operation, count = lineage["operation"], lineage["n_synth_samples"]
    provenance = (
        PortableProvenance(model.recipe, record._config_json)
        if model.recipe is not None
        else None
    )
    categories = {}
    for name, levels in model._categorical_levels.items():
        local_levels = set(frame[name].astype(float))
        categories[name] = sorted(
            local_levels.union(levels) if operation == "extend" else local_levels
        )
    child = type(model)._from_fitted(
        backend,
        categorical_levels=categories,
        provenance=provenance,
        runtime=runtime,
        units=model.units,
        participant_id=model.participant_id,
        name=model.name,
        output_dir=root,
        evaluate=model.evaluate,
        save_models=model.save_models,
        save_plots=model.save_plots,
    )
    child._lineage_json = json.dumps(lineage, sort_keys=True, allow_nan=False)
    child._resource_descriptions = copy.deepcopy(model._resource_descriptions)
    child._fit_provenance = _FitProvenance(
        record,
        None,
        tuple((index, "train") for index in frame.index),
        keys,
        known_ids,
        fitting_ids,
    )
    summary = dict(
        operation=operation,
        local_participants=len(frame),
        synthetic_reference_participants=count or 0,
        datasets=plan.datasets,
        covariates=list(model.covariates),
        responses=list(backend.response_vars),
        batch_effects=list(model.batch_effects),
        supported_categories=copy.deepcopy(backend.unique_batch_effects),
        input_scaler=model.input_scaler,
        output_scaler=model.output_scaler,
        lineage=lineage,
        evaluation="in-sample diagnostics only; evaluate separately with predict",
    )
    if work is not None:
        (work / "analysis_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        pd.DataFrame(
            {"role": "adaptation"},
            index=pd.Index(frame.index, name=model.participant_id),
        ).to_csv(work / "participants.csv")
    return child


def adapt_model(
    model, data, *, output_dir, operation, n_synth_samples=None, verbosity="normal"
):
    """Validate and fit privately; publish the local directory only on success."""
    plan = prepare_adaptation(
        model,
        data,
        output_dir=output_dir,
        operation=operation,
        n_synth_samples=n_synth_samples,
    )
    root = plan.root
    runtime = capture_runtime_versions()
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as temporary:
        work = Path(temporary)
        parent = copy.deepcopy(model._backend)
        parent.savemodel = parent.saveresults = parent.saveplots = (
            parent.evaluate_model
        ) = False
        parent.save_dir = str(work / "reference")
        design = None
        if operation == "extend" and model._categorical_levels:
            design = _synthetic_design(
                parent, plan.lineage["n_synth_samples"], model._categorical_levels
            )
        backend = _native_update(
            parent,
            plan.prepared,
            operation=operation,
            count=plan.lineage["n_synth_samples"],
            work=work,
            settings=model,
            synthetic_design=design,
            verbosity=verbosity,
        )
        child = finish_adaptation(model, plan, backend, runtime, work=work)
        if root.exists() or root.is_symlink():
            raise FileExistsError(
                "Adaptation destination appeared while fitting; choose a new directory."
            )
        work.rename(root)
        backend.save_dir = str(root / "Normative_models")
    return child
