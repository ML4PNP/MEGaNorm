"""Data validation and local normative-model orchestration."""

from dataclasses import dataclass
import copy
import shutil
import json
import logging
import warnings
from tempfile import TemporaryDirectory
from pathlib import Path, PureWindowsPath
from collections.abc import Sequence
from typing import Literal
import numpy as np
import pandas as pd
from pcntoolkit.regression_model.regression_model import RegressionModel
from pcntoolkit.math_functions.scaler import Scaler
from meganorm.src.normative_modeling import nm_model_train
from meganorm.utils.model_output import model_operation, sampling_progress
from .datasets import _path
from ._datasets import DEFAULT_ID_COLUMN, normalize_ids, resolve_id_column
from ._modeling import extract_test_outputs, prepare_data
from .results import FeatureDataset, NormativeResults, PredictionResults
from ._provenance import (
    require_compatible_recipes,
    validate_model_values,
    _FitProvenance,
    _PipelineContract,
    _known_ids,
)
from meganorm.sharing.versions import capture_runtime_versions

_LOG = logging.getLogger("meganorm.API.modeling")


def _names(values, label, *, allow_empty=False):
    if isinstance(values, str):
        raise ValueError(f"{label} must be a sequence of column names, not a string.")
    values = tuple(values)
    if (
        (not values and not allow_empty)
        or len(set(values)) != len(values)
        or any(not isinstance(v, str) or not v for v in values)
    ):
        raise ValueError(f"{label} must contain unique nonempty column names.")
    return values


def _validate_scalers(input_scaler, output_scaler):
    for label, value in (
        ("input_scaler", input_scaler),
        ("output_scaler", output_scaler),
    ):
        if not isinstance(value, str):
            raise ValueError(f"{label} must name a supported PCNtoolkit scaler.")
        try:
            Scaler.from_string(value)
        except ValueError as error:
            raise ValueError(f"Invalid {label}: {value!r}.") from error


def _validate_responses(responses):
    unsafe = [
        response
        for response in responses
        if response.endswith((".", " "))
        or PureWindowsPath(response).is_reserved()
        or any(
            character in '<>:"/\\|?*' or ord(character) < 32 for character in response
        )
        or response.casefold() == "normative_model.json"
    ]
    if unsafe:
        raise ValueError(
            f"Response names must be portable model directory names; unsafe names: {unsafe}."
        )
    if len({response.casefold() for response in responses}) != len(responses):
        raise ValueError(
            "Response names must be unique ignoring case to prevent saved model overwrites."
        )


@dataclass
class _FitPlan:
    train: object
    test: object
    responses: tuple
    participants: pd.DataFrame
    summary: dict
    provenance: _FitProvenance
    units: dict


class NormativeModel:
    """Fit and reuse an explicitly configured PCNtoolkit regression model.

    Responses and covariates must be numeric. missing='drop' performs complete
    case filtering only over selected model columns. No imputation is applied.
    Response names must be portable directory names, unique ignoring case and
    distinct from normative_model.json, which stores native model metadata.
    New analyses in the same output directory warn and clear managed results
    after validation; an already fitted wrapper cannot be fitted again.
    participant_id_column names the input table's identifier column or index,
    defaulting to "participant_id". The old participant_id column keyword is
    deprecated for one release; do not supply both names.
    """

    def __init__(
        self,
        *,
        estimator: RegressionModel,
        covariates: Sequence[str],
        batch_effects: Sequence[str] = (),
        categorical_covariates: Sequence[str] | None = None,
        output_dir: str | Path,
        name: str = "meganorm",
        participant_id_column: str = DEFAULT_ID_COLUMN,
        input_scaler: str = "standardize",
        output_scaler: str = "standardize",
        evaluate: bool = True,
        save_models: bool = True,
        save_native_results: bool = False,
        save_plots: bool = True,
        missing: Literal["raise", "drop"] = "raise",
        participant_id: str | None = None,
    ):
        if not isinstance(estimator, RegressionModel) or estimator.is_fitted:
            raise ValueError(
                "estimator must be an unfitted PCNtoolkit regression template (HBR or BLR)."
            )
        self.estimator = copy.deepcopy(estimator)
        self.covariates = _names(covariates, "covariates")
        if categorical_covariates is None:
            categorical_covariates = [
                c for c in self.covariates if c.casefold() == "sex"
            ]
        self.categorical_covariates = _names(
            categorical_covariates, "categorical_covariates", allow_empty=True
        )
        if set(self.categorical_covariates) - set(self.covariates):
            raise ValueError("categorical_covariates must be declared covariates.")
        self.batch_effects = _names(batch_effects, "batch_effects", allow_empty=True)
        if set(self.covariates) & set(self.batch_effects):
            raise ValueError("Covariates and batch effects must not overlap.")
        if missing not in {"raise", "drop"}:
            raise ValueError("missing must be 'raise' or 'drop'.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be nonempty.")
        participant_id = resolve_id_column(participant_id_column, participant_id)
        _validate_scalers(input_scaler, output_scaler)
        self.output_dir = _path(output_dir)
        self.name, self.participant_id = name, participant_id
        self.input_scaler, self.output_scaler = input_scaler, output_scaler
        self.evaluate, self.save_models, self.save_plots = (
            evaluate,
            save_models,
            save_plots,
        )
        self.save_native_results = save_native_results
        self.missing = missing
        self._fitted = False
        self._backend = None
        self._provenance = None
        self._training_runtime = None
        self._fit_contract = None
        self._fit_provenance = None
        self._units = {}
        self._manifest = None
        self._bundle_sha256 = None
        self._release_json = None
        self._release_state_digest = None
        self._resource_descriptions = {}
        self._lineage_json = json.dumps(
            dict(operation="fit", parent=None, n_synth_samples=None)
        )

    @property
    def is_fitted(self):
        """Whether this MEGaNorm object owns a successfully fitted model."""
        return self._fitted

    @property
    def recipe(self):
        """Immutable pipeline recipe, or None for a local DataFrame fit."""
        return self._provenance.recipe if self._provenance is not None else None

    @property
    def config(self):
        """Return an independent local Config captured by the fitted pipeline.

        The original model keeps local resource bindings for local reuse. These
        bindings are excluded from its portable recipe and must be rebound when
        processing raw recordings with a loaded bundle on another machine.
        Pipeline checks the retained scientific recipe, profiles, resources and
        model-input units automatically. Local output settings may be changed;
        changing scientific settings makes the Config incompatible for replay.
        """
        if self._provenance is None:
            raise RuntimeError(
                "This model has no captured pipeline Config; fit a Pipeline FeatureDataset first."
            )
        fitted = json.loads(self._fit_contract)
        config = self._provenance.config
        config._pipeline_contract = _PipelineContract(
            self.recipe,
            tuple(fitted["covariates"]),
            tuple(fitted["responses"]),
            tuple(fitted["batch_effects"]),
            fitted["participant_id"],
            tuple(self._units.items()),
        )
        return config

    def _normalize(self, data, responses):
        if isinstance(data, FeatureDataset):
            data = data.data
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a FeatureDataset or DataFrame.")
        frame = normalize_ids(data, self.participant_id)
        required = [*self.covariates, *self.batch_effects, *responses]
        if missing := set(required) - set(frame.columns):
            raise ValueError(f"Missing model columns: {sorted(missing)}")
        for col in (*self.covariates, *responses):
            if not pd.api.types.is_numeric_dtype(frame[col]):
                raise ValueError(
                    f"Model column {col!r} must be numeric; explicitly encode categorical covariates."
                )
        selected = frame[required].copy()
        bad = selected.isna().any(axis=1)
        for col in (*self.covariates, *responses):
            bad |= ~np.isfinite(selected[col].to_numpy(dtype=float, na_value=np.nan))
        for col in self.batch_effects:
            bad |= selected[col].astype(str).str.strip().eq("")
        excluded = selected.index[bad].tolist()
        if excluded and self.missing == "raise":
            columns = selected.columns[selected.isna().any()].tolist()
            raise ValueError(
                f"Missing/nonfinite model values in {required}; affected IDs: {excluded}; missing columns: {columns}"
            )
        return selected.loc[~bad], excluded

    @property
    def participant_id_column(self):
        """Name of the input table's identifier column or index."""
        return self.participant_id

    @participant_id_column.setter
    def participant_id_column(self, value):
        self.participant_id = resolve_id_column(value, None)

    @model_operation("Fit")
    def fit(
        self,
        data,
        *,
        responses,
        test_data=None,
        train_fraction=0.8,
        random_state=42,
        verbosity="normal",
    ):
        """Fit, optionally splitting data or using an explicit held-out cohort.

        Explicit test_data requires train_fraction=None. With neither a test
        cohort nor a split, fit all eligible participants and return no holdout
        predictions. A wrapper cannot silently refit after a successful fit.

        verbosity="normal" shows concise progress; "quiet" keeps warnings and
        errors only; "debug" includes backend messages and configured sampling
        progress bars. Console settings are restored after the call.
        """
        plan = self._prepare_fit(
            data, responses, test_data, train_fraction, random_state
        )
        self._prepare_fit_outputs(data, test_data)
        train, test = plan.train, plan.test
        root = self.output_dir
        training_runtime = capture_runtime_versions()
        model = nm_model_train(
            train=train,
            test=test,
            project_dir=str(root),
            experiment_name=self.name,
            template_regression_model=copy.deepcopy(self.estimator),
            model_name=self.name,
            inscaler_method=self.input_scaler,
            outscaler_method=self.output_scaler,
            if_parallel=False,
            if_cross_validate=False,
            if_evaluate_models=self.evaluate,
            if_save_models=self.save_models,
            if_save_plots=self.save_plots,
            return_model=True,
            save_results=False,
            save_dir=root,
            verbosity=verbosity,
        )
        return self._finish_fit(plan, model, training_runtime)

    def _prepare_fit(self, data, responses, test_data, train_fraction, random_state):
        if self._fitted:
            raise RuntimeError(
                "This wrapper is already fitted; create another analysis."
            )
        _validate_scalers(self.input_scaler, self.output_scaler)
        responses = _names(
            [responses] if isinstance(responses, str) else responses, "responses"
        )
        _validate_responses(responses)
        if set(responses) & set((*self.covariates, *self.batch_effects)):
            raise ValueError(
                "Responses, covariates, and batch effects must not overlap."
            )
        if train_fraction is not None and (
            isinstance(train_fraction, bool)
            or not isinstance(train_fraction, (float, int))
            or not 0 < train_fraction < 1
        ):
            raise ValueError(
                "train_fraction must be strictly between 0 and 1, or None."
            )
        if test_data is not None and train_fraction is not None:
            raise ValueError("Explicit test_data requires train_fraction=None.")
        provenance = data._provenance if isinstance(data, FeatureDataset) else None
        test_provenance = (
            test_data._provenance if isinstance(test_data, FeatureDataset) else None
        )
        columns = [*self.covariates, *self.batch_effects, *responses]
        units = provenance.units_for(self.covariates) if provenance else {}
        if (
            test_provenance is not None
            and test_provenance.units_for(self.covariates) != units
        ):
            raise ValueError("Training and held-out Dataset units must match.")
        for source, record in ((data, provenance), (test_data, test_provenance)):
            if record is not None:
                identity = [
                    name
                    for name in (
                        self.participant_id,
                        "dataset",
                        "source_participant_id",
                    )
                    if name in source.data.columns
                ]
                record.validate(
                    source.data, source.feature_names, [*columns, *identity]
                )
                if not set(responses) <= set(source.feature_names):
                    raise ValueError("Responses must be extracted pipeline features.")
        if test_data is not None and (
            provenance is not None or test_provenance is not None
        ):
            if provenance is None or test_provenance is None:
                raise ValueError(
                    "Training and held-out data require compatible pipeline provenance and recipes."
                )
            require_compatible_recipes(provenance.recipe, test_provenance.recipe)
            if provenance.overlaps(test_provenance):
                raise ValueError(
                    "Training and test participant IDs overlap in local pipeline provenance."
                )
        frame, excluded = self._normalize(data, responses)
        source_train_ids = {index: index for index in frame.index}
        test_frame, test_excluded = (
            self._normalize(test_data, responses)
            if test_data is not None
            else (None, [])
        )
        if test_frame is not None and (set(frame.index) | set(excluded)) & (
            set(test_frame.index) | set(test_excluded)
        ):
            if provenance is None or test_provenance is None:
                raise ValueError("Training and test participant IDs overlap.")
            # Physical membership was checked above. Separate, verified cohorts
            # may legitimately reuse local numbering; qualify before preparation.
            from ._pipeline import _qualified

            frame.index = frame.index.map(lambda value: _qualified("train", value))
            source_train_ids = {
                _qualified("train", key): value
                for key, value in source_train_ids.items()
            }
            test_frame.index = test_frame.index.map(
                lambda value: _qualified("test", value)
            )
            excluded = [_qualified("train", value) for value in excluded]
            test_excluded = [_qualified("test", value) for value in test_excluded]
        if not len(frame) or (test_frame is not None and not len(test_frame)):
            raise ValueError(
                "Training and test cohorts must contain eligible participants."
            )

        def prepare(table, fraction):
            return prepare_data(
                table.reset_index(),
                responses=responses,
                covariates=self.covariates,
                batch_effects=self.batch_effects,
                participant_id=self.participant_id,
                train_fraction=fraction,
                random_state=random_state,
            )

        prepared = prepare(frame, train_fraction)
        if train_fraction is not None:
            train, test = prepared
        else:
            train = prepared
            test = prepare(test_frame, None) if test_frame is not None else None
        train.name = "train"
        if test is not None:
            test.name = "test"
        train_ids = train.subject_ids.values.astype(str).tolist()
        test_ids = (
            test.subject_ids.values.astype(str).tolist() if test is not None else []
        )
        if not train_ids or (test is not None and not test_ids):
            raise ValueError("The split produced an empty cohort.")
        if set(train_ids) & set(test_ids):
            raise ValueError("Prepared training and test participant IDs overlap.")
        if set(train_ids + test_ids) != set(frame.index) | (
            set(test_frame.index) if test_frame is not None else set()
        ):
            raise RuntimeError(
                "PCNtoolkit preparation unexpectedly omitted participants."
            )
        if test is not None:
            for col in self.batch_effects:
                train_labels = set(
                    train.batch_effects.sel(batch_effect_dims=col).values.astype(str)
                )
                test_labels = set(
                    test.batch_effects.sel(batch_effect_dims=col).values.astype(str)
                )
                if unseen := test_labels - train_labels:
                    raise ValueError(
                        f"Unseen test batch labels for {col}: {sorted(unseen)}. Choose a supported split or use the advanced transfer workflow."
                    )
        participants = pd.DataFrame(
            [(i, "train", None) for i in train_ids]
            + [(i, "test", None) for i in test_ids]
            + [
                (i, "excluded", "missing/nonfinite selected model values")
                for i in excluded + test_excluded
            ],
            columns=["participant_id", "split", "exclusion_reason"],
        ).set_index("participant_id")
        summary = dict(
            input=len(frame)
            + len(excluded)
            + (len(test_frame) + len(test_excluded) if test_frame is not None else 0),
            eligible=len(train_ids) + len(test_ids),
            excluded=len(excluded) + len(test_excluded),
            train=len(train_ids),
            test=len(test_ids),
            covariates=list(self.covariates),
            batch_effects=list(self.batch_effects),
            responses=list(responses),
            participant_id=self.participant_id,
            train_fraction=train_fraction,
            random_state=random_state,
            missing=self.missing,
            input_scaler=self.input_scaler,
            output_scaler=self.output_scaler,
            evaluate=self.evaluate,
        )
        if self.categorical_covariates:
            summary["categorical_levels"] = {
                name: sorted(frame.loc[train_ids, name].astype(float).unique().tolist())
                for name in self.categorical_covariates
            }
        fit_provenance = _FitProvenance(
            provenance,
            test_provenance,
            tuple((str(index), row.split) for index, row in participants.iterrows()),
            (
                provenance.fitting_keys(
                    data.data,
                    self.participant_id,
                    [source_train_ids[index] for index in train_ids],
                )
                if provenance
                else frozenset()
            ),
            frozenset().union(
                *[
                    _known_ids(
                        source.data if isinstance(source, FeatureDataset) else source,
                        self.participant_id,
                    )
                    for source in (data, test_data)
                    if source is not None
                ]
            ),
            frozenset(source_train_ids[index] for index in train_ids),
        )
        return _FitPlan(
            train, test, responses, participants, summary, fit_provenance, units
        )

    def _prepare_fit_outputs(self, data, test_data):
        root = self.output_dir
        if (root / ".meganorm-fit").exists():
            raise ValueError("This output directory belongs to a detached fit.")
        managed = [
            "Normative_models",
            "predictions.csv",
            "z_scores.csv",
            "metrics.csv",
            "participants.csv",
            "analysis_summary.json",
        ]
        # Generic directory names can also belong to a different project.
        # An earlier fit can own these directories even if it was interrupted.
        summary_path = root / "analysis_summary.json"
        previous_layout = None
        if summary_path.is_file() and not summary_path.is_symlink():
            try:
                previous_layout = json.loads(summary_path.read_text()).get(
                    "output_layout"
                )
            except (ValueError, AttributeError, UnicodeError):
                pass
        for name in ("model", "results", "plots"):
            path = root / name
            if (
                previous_layout != "split"
                and (path.exists() or path.is_symlink())
                and (path.is_symlink() or not path.is_dir() or any(path.iterdir()))
            ):
                raise FileExistsError(
                    f"Existing {path} is not a managed fit output. Choose a new output directory."
                )
            managed.append(name)
        existing_outputs = [
            root / name
            for name in managed
            if (root / name).exists() or (root / name).is_symlink()
        ]
        protected = []
        for source in (data, test_data):
            if isinstance(source, FeatureDataset):
                protected.extend([source.output_dir, *source.paths.values()])
                if "recording_paths" in source.manifest:
                    for recordings in source.manifest.recording_paths:
                        protected.extend(recordings)
        protected = [Path(path).resolve() for path in protected]
        for path in existing_outputs:
            if not path.is_symlink() and any(
                source.is_relative_to(path.resolve()) for source in protected
            ):
                raise ValueError(
                    f"Cannot remove managed model output {path}: it contains input data."
                )
        if existing_outputs:
            message = (
                "Existing managed model output(s) will be removed before fitting: "
                + ", ".join(str(path) for path in existing_outputs)
            )
            warnings.warn(message, UserWarning, stacklevel=2)
            _LOG.warning(message)
            for path in existing_outputs:
                if path.is_symlink() or not path.is_dir():
                    path.unlink()
                else:
                    shutil.rmtree(path)
        root.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps({"output_layout": "split", "status": "incomplete"}),
            encoding="utf-8",
        )

    def _finish_fit(self, plan, model, training_runtime, *, write=True, legacy=False):
        train, test, responses = plan.train, plan.test, plan.responses
        participants, summary = plan.participants, plan.summary
        provenance = plan.provenance.training
        root = self.output_dir
        model_root = root / "Normative_models" if legacy else root
        results_dir = root if legacy else root / "results"
        paths = {
            "model_outputs": model_root,
            "participants": results_dir / "participants.csv",
        }
        if write:
            results_dir.mkdir(exist_ok=True)
            participants.to_csv(paths["participants"])
        prediction = z_scores = metrics = None
        for split, cohort in (("train", train), ("test", test)):
            if cohort is None or (legacy and split == "train"):
                continue
            tables = extract_test_outputs(
                model, cohort, responses, evaluate=self.evaluate
            )
            if split == "test":
                prediction, z_scores, metrics = tables
            for label, table in zip(
                ("predictions", "z_scores", "metrics"), tables, strict=True
            ):
                if table is None:
                    continue
                key = label if legacy else f"{label}_{split}"
                path = results_dir / f"{key}.csv"
                paths[key] = path
                if split == "test":
                    paths[label] = path
                if write:
                    table.to_csv(path)
        if not legacy:
            summary["output_layout"] = "split"
            summary["save_native_results"] = self.save_native_results
            if self.save_native_results:
                paths["native_results"] = results_dir / "native"
                if write:
                    self._write_native_results(paths["native_results"], train, test)
        paths["summary"] = root / "analysis_summary.json"
        if write:
            paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for folder in ["model", "results", "plots"]:
            path = model_root / folder
            if path.exists():
                paths[folder] = path
        self._fitted = True
        self._backend = model
        if provenance is not None:
            model._meganorm_pipeline_recipe = provenance.recipe
        self._provenance = provenance
        self._training_runtime = training_runtime
        self._fit_contract = json.dumps(summary, sort_keys=True, allow_nan=False)
        self.categorical_covariates = tuple(summary.get("categorical_levels", {}))
        self._units = plan.units
        self._fit_provenance = plan.provenance
        return NormativeResults(
            model,
            train,
            test,
            responses,
            prediction,
            z_scores,
            metrics,
            participants,
            root,
            paths,
            summary,
            training_runtime,
            provenance,
        )

    def _write_native_results(self, destination, train, test):
        # The native writer merges into existing CSVs and creates lock files.
        # Stage a fresh export to avoid merging stale columns or publishing locks.
        with TemporaryDirectory(dir=destination.parent) as stage:
            for cohort in (train, test):
                if cohort is None:
                    continue
                if self.evaluate:
                    cohort.save_results(stage)
                else:
                    cohort.save_zscores(stage)
                    cohort.save_centiles(stage)
                    cohort.save_logp(stage)
                    if hasattr(cohort, "save_yhat"):
                        cohort.save_yhat(stage)
            destination.mkdir(exist_ok=True)
            for path in Path(stage).glob("*.csv"):
                path.replace(destination / path.name)

    @classmethod
    def _from_fitted(
        cls,
        backend,
        *,
        provenance,
        runtime,
        units,
        participant_id,
        name,
        output_dir=None,
        evaluate=False,
        save_models=False,
        save_plots=False,
        categorical_levels=None,
    ):
        """One construction boundary for loaded and newly adapted native models."""
        model = object.__new__(cls)
        model.estimator = copy.deepcopy(backend.template_regression_model)
        model.covariates = tuple(backend.covariates)
        model.categorical_covariates = tuple(categorical_levels or {})
        model.batch_effects = tuple(backend.unique_batch_effects)
        model.output_dir, model.name = output_dir, name
        model.participant_id = participant_id
        model.input_scaler, model.output_scaler = backend.inscaler, backend.outscaler
        model.evaluate, model.save_models, model.save_plots = (
            evaluate,
            save_models,
            save_plots,
        )
        model.save_native_results = False
        model.missing = "raise"
        model._fitted, model._backend = True, backend
        model._provenance, model._training_runtime = provenance, runtime
        if provenance is not None:
            backend._meganorm_pipeline_recipe = provenance.recipe
        model._fit_contract = json.dumps(
            dict(
                participant_id=participant_id,
                categorical_levels=categorical_levels or {},
                covariates=list(model.covariates),
                batch_effects=list(model.batch_effects),
                responses=list(backend.response_vars),
                input_scaler=backend.inscaler,
                output_scaler=backend.outscaler,
            )
        )
        model._units = dict(units)
        model._fit_provenance = model._manifest = model._bundle_sha256 = (
            model._release_json
        ) = None
        model._resource_descriptions = {}
        model._release_state_digest = None
        model._lineage_json = json.dumps(
            dict(operation="fit", parent=None, n_synth_samples=None)
        )
        return model

    @property
    def _categorical_levels(self):
        return json.loads(self._fit_contract).get("categorical_levels", {})

    def _validate_fitted_contract(self, *, allow_dummy_batch=False):
        contract = json.loads(self._fit_contract)
        backend = self._backend
        if (
            self.participant_id != contract["participant_id"]
            or list(self.covariates) != contract["covariates"]
            or list(self.batch_effects) != contract["batch_effects"]
            or list(backend.covariates) != contract["covariates"]
            or list(backend.response_vars) != contract["responses"]
            or (
                list(backend.unique_batch_effects) != contract["batch_effects"]
                and not (
                    allow_dummy_batch
                    and not contract["batch_effects"]
                    and list(backend.unique_batch_effects) == ["dummy_batch_effect"]
                    and len(backend.unique_batch_effects["dummy_batch_effect"]) == 1
                )
            )
            or backend.inscaler != contract["input_scaler"]
            or backend.outscaler != contract["output_scaler"]
            or self.input_scaler != contract["input_scaler"]
            or self.output_scaler != contract["output_scaler"]
        ):
            raise ValueError("Fitted model definitions changed after fitting.")

    @property
    def units(self):
        """Independent copy of captured input measurement units; None means unspecified."""
        return dict(self._units)

    @property
    def manifest(self):
        """Validated bundle metadata for a loaded model, otherwise None."""
        return self._manifest.model_copy(deep=True) if self._manifest else None

    @property
    def bundle_sha256(self):
        """Digest of the most recently exported or loaded release."""
        return self._bundle_sha256

    @property
    def capabilities(self):
        """Operations implemented for the current fitted model."""
        from meganorm.sharing.errors import SharingError
        from meganorm.sharing.pcn_adapter import validate_adaptation_state
        from meganorm.sharing.schema import model_capabilities

        if not self.is_fitted:
            return ()
        operation = json.loads(self._lineage_json)["operation"]
        if operation == "transfer":
            return ("predict", "simulate")
        try:
            validate_adaptation_state(self._backend)
        except SharingError:
            return ("predict", "simulate")
        return model_capabilities(
            "hbr-native", operation, has_batches=bool(self.batch_effects)
        )

    @property
    def response_table(self):
        """Fitted responses in model order with available spatial annotations."""
        from ._simulation import response_table

        return response_table(self)

    def select_responses(self, *, feature=None, channels=None, regions=None):
        """Select fitted response names by exact feature, channel or region."""
        from ._simulation import select

        return select(self, feature, channels, regions)

    @property
    def simulation_inputs(self):
        """Fitted numeric ranges, categorical levels and batch labels."""
        from ._simulation import require_model

        require_model(self)
        return copy.deepcopy(
            dict(
                covariates=self._backend.covariate_ranges,
                categorical_levels=self._categorical_levels,
                batch_effects={
                    key: self._backend.unique_batch_effects[key]
                    for key in self.batch_effects
                },
            )
        )

    @model_operation("Simulation")
    def simulate(
        self,
        design=None,
        *,
        n=None,
        covariates=None,
        batch_effects=None,
        groups=None,
        responses=None,
        random_state=None,
        verbosity="normal",
    ):
        """Draw synthetic IDPs in original units and return a pandas DataFrame.

        Supply a design DataFrame or a total n and optional input settings.
        A tuple specifies a uniform interval and a list specifies discrete values.
        Groups each specify n and may override shared settings. Each IDP uses an
        independent response draw conditional on the same generated design.
        """
        from . import _simulation
        from ._modeling import _subset_backend

        frame, names, seed = _simulation.prepare(
            self,
            design,
            n=n,
            covariates=covariates,
            batch_effects=batch_effects,
            groups=groups,
            responses=responses,
            random_state=random_state,
        )
        backend = _subset_backend(self._backend, names)
        values = _simulation.draw(
            backend, _simulation.native_design(frame, backend, names), seed, verbosity
        )
        result = pd.concat([frame, values], axis=1)
        result.attrs = _simulation.metadata(self, names, seed)
        return result

    @model_operation("Transfer")
    def transfer(self, data, *, output_dir, verbosity="normal"):
        """Adapt an HBR reference to local participants using reference-informed priors.

        Return an independent NormativeModel for local prediction and sharing.
        Keep the reference processing Config, scalers and fitted basis functions.
        Pipeline models require compatible FeatureDataset input. All responses
        must be present and finite; no rows are dropped. Use a new directory and
        separate participants for evaluation. Transferred models cannot be
        transferred or extended again through this interface.

        verbosity="normal" shows concise progress; "quiet" keeps warnings and
        errors only; "debug" includes backend messages and configured sampling
        progress bars. Console settings are restored after the call.
        """
        from ._modeling import adapt_model

        return adapt_model(
            self, data, output_dir=output_dir, operation="transfer", verbosity=verbosity
        )

    def diagnostics(self):
        """Return read-only HBR convergence summaries, one row per response.

        Reports chain/draw counts, maximum parameter R-hat, minimum bulk/tail
        ESS and divergences. Undefined statistics remain missing. Downloaded
        bundles retain posterior parameters but omit sampler statistics, so
        their divergence counts are unavailable rather than zero. This method
        neither refits nor certifies scientific validity and needs no saved files.
        """
        from pcntoolkit import HBR
        from meganorm.src.normative_modeling import _parameter_diagnostics

        if not self.is_fitted:
            raise RuntimeError("Fit or load a model before requesting diagnostics.")
        self._validate_fitted_contract()
        rows = []
        for response in self._backend.response_vars:
            regression = self._backend[response]
            if not isinstance(regression, HBR):
                raise ValueError("MCMC diagnostics require a fitted HBR model.")
            idata = regression.idata
            summary = _parameter_diagnostics(idata)
            divergences = pd.NA
            if "sample_stats" in idata and "diverging" in idata["sample_stats"]:
                values = idata["sample_stats"]["diverging"].values
                if not np.isin(values, [0, 1]).all():
                    raise ValueError("Invalid sampler divergence statistics.")
                divergences = int(values.sum())
            rows.append(
                dict(
                    response=response,
                    chains=idata["posterior"].sizes["chain"],
                    draws=idata["posterior"].sizes["draw"],
                    r_hat_max=summary.r_hat.max(skipna=False),
                    ess_bulk_min=summary.ess_bulk.min(skipna=False),
                    ess_tail_min=summary.ess_tail.min(skipna=False),
                    divergences=divergences,
                )
            )
        result = pd.DataFrame(rows)
        result["divergences"] = result["divergences"].astype("Int64")
        return result

    @model_operation("Extension")
    def extend(self, data, *, output_dir, n_synth_samples=None, verbosity="normal"):
        """Extend an HBR reference using local and generated reference observations.

        Return a new NormativeModel with the same processing recipe. PCNToolkit
        synthesizes reference observations and refits scalers, bases and model
        on their combination with local participants. The default synthetic
        count is the parent's fitted-observation count. An explicit positive
        count changes the balance of reference and local data. The resulting
        model must retain all parent and local batch categories.

        verbosity="normal" shows concise progress; "quiet" keeps warnings and
        errors only; "debug" includes backend messages and configured sampling
        progress bars. Console settings are restored after the call.
        """
        from ._modeling import adapt_model

        return adapt_model(
            self,
            data,
            output_dir=output_dir,
            operation="extend",
            n_synth_samples=n_synth_samples,
            verbosity=verbosity,
        )

    def _validated_input(self, data, operation):
        """Shared fitted recipe, measurement and response boundary; no filtering."""
        if not self.is_fitted:
            raise RuntimeError(f"Fit or load a model before {operation}.")
        self._validate_fitted_contract()
        responses = tuple(self._backend.response_vars)
        required = [*self.covariates, *self.batch_effects, *responses]
        if self.recipe is not None:
            if not isinstance(data, FeatureDataset) or data._provenance is None:
                raise ValueError(
                    f"{operation.capitalize()} requires a FeatureDataset with pipeline provenance."
                )
            require_compatible_recipes(self.recipe, data.recipe)
            identity = [
                name
                for name in (self.participant_id, "dataset", "source_participant_id")
                if name in data.data.columns
            ]
            data._provenance.validate(
                data.data, data.feature_names, [*required, *identity]
            )
            if data._provenance.units_for(self.covariates) != self._units:
                raise ValueError(
                    f"{operation.capitalize()} Dataset units must match the fitted measurement units."
                )
        if not isinstance(data, (FeatureDataset, pd.DataFrame)):
            raise TypeError("data must be a FeatureDataset or DataFrame.")
        frame = normalize_ids(
            data.data if isinstance(data, FeatureDataset) else data, self.participant_id
        )
        validate_model_values(frame, (*self.covariates, *responses), self.batch_effects)
        return frame[required].copy()

    def _prepare_prediction(self, data):
        """Validate all responses and batch labels before prediction or submission."""
        frame = self._validated_input(data, "prediction")
        for name, labels in self._backend.unique_batch_effects.items():
            if (
                frame[name].isna().any()
                or not frame[name].astype(str).isin(labels).all()
            ):
                raise ValueError(
                    "Unknown batch categories require transfer or extension before prediction."
                )
        return frame

    @model_operation("Prediction")
    def predict(self, data, *, output_dir=None, verbosity="normal"):
        """Predict and calculate z-scores without refitting or changing model state.

        Pipeline-fitted models require a compatible, unmodified FeatureDataset.
        Measurement units come from Dataset metadata. All modeled responses are
        required for z-scores; missing/nonfinite values and unknown batch labels
        are rejected. Returns PredictionResults in input participant order and
        fitted response order. An optional new local directory receives CSVs.

        verbosity="normal" shows concise progress; "quiet" keeps warnings and
        errors only; "debug" includes backend messages and configured sampling
        progress bars. Console settings are restored after the call.
        """
        frame = self._prepare_prediction(data)
        responses = tuple(self._backend.response_vars)
        output = Path(output_dir).expanduser() if output_dir is not None else None
        if output is not None and (output.exists() or output.is_symlink()):
            raise FileExistsError("Prediction output directory already exists.")
        # Native predict lazily builds graphs and changes cached state. Work on an
        # independent copy to preserve both original and loaded fitted objects.
        backend = copy.deepcopy(self._backend)
        backend.savemodel = backend.saveresults = backend.saveplots = (
            backend.evaluate_model
        ) = False
        with TemporaryDirectory(prefix="meganorm-predict-") as work:
            backend.save_dir = work
            prepared = prepare_data(
                frame.reset_index(),
                responses=responses,
                covariates=self.covariates,
                batch_effects=self.batch_effects,
                participant_id=self.participant_id,
                train_fraction=None,
                random_state=0,
            )
            with sampling_progress(backend, verbosity):
                backend.predict(prepared)
            predictions, z_scores, _ = extract_test_outputs(
                backend, prepared, responses, evaluate=False
            )
        for table in (predictions, z_scores):
            if (
                tuple(table.index) != tuple(frame.index)
                or list(table.columns) != list(responses)
                or not np.isfinite(table.to_numpy()).all()
            ):
                raise RuntimeError(
                    "PCNToolkit returned nonfinite or misaligned predictions."
                )
        if output is not None:
            output.mkdir(parents=True, mode=0o700)
            predictions.to_csv(output / "predictions.csv")
            z_scores.to_csv(output / "z_scores.csv")
        return PredictionResults(predictions, z_scores, tuple(frame.index))
