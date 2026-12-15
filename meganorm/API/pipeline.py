"""Sequential orchestration over the existing feature extraction engine."""

import copy
import json
from contextlib import nullcontext
from functools import partial
import logging
import shutil
import warnings
from pathlib import Path
from collections.abc import Sequence
from typing import Literal
import pandas as pd
from meganorm.utils.IO import Config, select_session_path
from ._executors.scheduler import Executor
from .executors import _SerialExecutor
from .datasets import Dataset, _path
from ._datasets import attach_metadata
from ._pipeline import (
    _NoUsableParticipants,
    _FeatureSchemaError,
    WorkerFailure,
    process_participant,
    process_erp_participant,
)
from ._executors.checkpoint import component, participant_dir
from meganorm.utils.extraction_paths import ParticipantOutputs
from .results import FeatureDataset
from ._pipeline import serialize_manifest, processing_row, build_run_report
from ._provenance import (
    capture_provenance,
    finish_provenance,
    _PipelineCompatibilityError,
    _resource_identity,
)

_LOG = logging.getLogger("meganorm.API.pipeline")


def _extract_participant(info, *, participant_id, config_path, temp_dir, log_root=None):
    """Require each worker invocation to produce a fresh participant file."""
    (temp_dir / f"{participant_id}.csv").unlink(missing_ok=True)
    if log_root is not None:
        logs = participant_dir(log_root, (info["dataset"], participant_id))
        info = dict(info, _outputs=ParticipantOutputs(temp_dir.parent, logs))
    process_participant(
        info, participant_id=participant_id, config_path=config_path, temp_dir=temp_dir
    )


_METADATA = {"subject", "scanner", "if_eroom", "number_of_epochs"}
_AUXILIARY = {
    "empty-room": (
        "empty_room_record",
        ("empty_room_path", "empty_room_task", "empty_room_ending"),
    ),
    "event": (
        "event_record",
        (
            "event_file_path",
            "event_file_task",
            "event_file_ending",
            "event_of_interest",
        ),
    ),
    "annotation": (
        "annotation_path",
        ("annotation_path", "annotaion_task_name", "annotation_ending"),
    ),
    "position": ("pos_path", ("pos_path", "pos_file_ending")),
    "transform": ("trans_path", ("trans_path",)),
}


class Pipeline:
    """Extract features locally, preserving processing outcomes and metadata.

    Reruns warn and clear managed outputs after input validation. By default,
    participant failures are reported and processing continues; only valid
    current-run feature files are collected. on_error='raise' stops at the
    first processing failure. Interrupts always stop the run.
    """

    def __init__(
        self,
        *,
        config: Config,
        output_dir: str | Path,
        on_error: Literal["raise", "continue"] = "continue",
        progress: bool = True,
    ):
        if not isinstance(config, Config):
            raise TypeError("config must be an existing MEGaNorm Config.")
        if on_error not in {"raise", "continue"}:
            raise ValueError("on_error must be 'raise' or 'continue'.")
        self._cohort_child = False
        self.config = config._validated_copy()
        self._contract = self.config._pipeline_contract
        if self._contract is not None:
            self._contract.validate_settings(self.config)
        self.output_dir = _path(output_dir)
        self.on_error, self.progress = on_error, progress

    def _preflight(self, datasets, manifest):
        root = self.output_dir
        requested = {}

        for dataset in datasets:
            if root.is_relative_to(dataset.root):
                raise ValueError("output_dir must be outside every input dataset root.")

            requested[dataset.name] = []

            for family, (field, keys) in _AUXILIARY.items():
                if any(dataset.options.get(key) is not None for key in keys):
                    missing = [
                        key
                        for key in keys
                        if dataset.options.get(key) is None
                        or dataset.options.get(key) == ""
                    ]

                    if missing:
                        raise ValueError(
                            f"Incomplete {family} options for dataset "
                            f"{dataset.name}: missing {missing}."
                        )

                    requested[dataset.name].append((family, field, keys))

        # Validate metadata before any costly processing or output creation.
        _, counts = attach_metadata(
            pd.DataFrame(index=manifest.participant_id),
            datasets,
            manifest,
        )

        selected = []

        for row in manifest.to_dict("records"):
            for family, field, keys in requested[row["dataset"]]:
                if not row.get(field):
                    raise FileNotFoundError(
                        f"Requested {family} files missing for dataset "
                        f"{row['dataset']} participant "
                        f"{row['participant_id']}; options: {keys}."
                    )

            if self.config.which_sensor == "eeg" and row.get("device") is not None:
                raise ValueError(
                    "EEG readers are inferred from extension; "
                    "omit the MEG device setting."
                )

            try:
                path = row["recording_paths"][self.config.which_meg_session]
            except IndexError as error:
                raise ValueError(
                    f'Invalid session index for {row["participant_id"]}: '
                    f"{self.config.which_meg_session}"
                ) from error

            if not path.exists():
                raise FileNotFoundError(f"Selected recording missing: {path}")

            selected.append(path)

            if (
                self.config.apply_source_localization
                and not self.config.apply_mri_template
            ):
                surface = row.get("mri_surface")

                if not surface or not (Path(surface) / row["participant_id"]).is_dir():
                    raise FileNotFoundError(
                        f"FreeSurfer derivatives missing for "
                        f'{row["participant_id"]}.'
                    )

            if self.config.apply_source_localization and self.config.apply_mri_template:
                template = self.config.freesurfer_template_path

                if not template or not Path(template).is_dir():
                    raise FileNotFoundError(
                        "Source localization requires a valid "
                        "freesurfer_template_path."
                    )

            for key, index in [
                ("empty_room_record", -1),
                ("event_record", self.config.which_meg_session),
                ("pos_path", -1),
                ("trans_path", self.config.which_meg_session),
                ("annotation_path", self.config.which_meg_session),
            ]:
                if row.get(key):
                    try:
                        auxiliary = select_session_path(
                            row[key],
                            index,
                        )
                    except IndexError as error:
                        raise ValueError(
                            f"Invalid auxiliary session for {key}."
                        ) from error

                    if not Path(auxiliary).exists():
                        raise FileNotFoundError(f"Missing {key}: {auxiliary}")

            if row.get("event_record"):
                try:
                    int(row["event_of_interest"])
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        "event_of_interest must be an integer "
                        "when event files are used."
                    ) from error

            if row.get("layout_path") and not Path(row["layout_path"]).is_file():
                raise FileNotFoundError(f'Missing layout_path: {row["layout_path"]}')

        manifest["selected_recording"] = selected

        return counts

    def _prepare_outputs(self, datasets, manifest, executor):
        from ._executors.scheduler import _SlurmRun

        if isinstance(executor, _SlurmRun) and executor.recovering:
            return
        if not (
            isinstance(executor, _SlurmRun)
            and executor.generation
            and executor.eligible is not None
        ):
            self._reset_outputs(datasets, manifest)
        else:
            # Aggregates describe only the current extraction, including an all-failed cohort.
            for filename in (
                "Features/all_features.csv",
                "features_with_demographics.csv",
            ):
                (self.output_dir / filename).unlink(missing_ok=True)
        if isinstance(executor, _SlurmRun):
            if executor.initial_state is not None:
                from ._executors.checkpoint import _write_json

                executor.directory.mkdir(parents=True, exist_ok=True)
                _write_json(
                    executor.directory.parent / "current.json", executor.initial_state
                )
                if executor.initial_state.get("detached"):
                    from ._executors.checkpoint import control_file

                    control_file(
                        executor.directory, executor.generation, "prepared"
                    ).touch()
                executor.initial_state = None
        else:
            (self.output_dir / ".meganorm-slurm" / "current.json").unlink(
                missing_ok=True
            )

    def _reset_outputs(self, datasets, manifest):
        """Remove this pipeline's previous outputs without following symlinks."""
        existing = [
            self.output_dir / name
            for name in (
                "config.json",
                "Features",
                "run_summary.json",
                "manifest.csv",
                "processing.csv",
                "features_with_demographics.csv",
            )
            if (self.output_dir / name).exists()
            or (self.output_dir / name).is_symlink()
        ]
        protected = []
        for field in (
            "freesurfer_template_path",
            "freesurfer_home",
            "freesurfer_license",
            "parcellation_annot_fname",
        ):
            if value := getattr(self.config, field):
                protected.append(Path(value).expanduser())
        for dataset in datasets:
            protected.append(dataset.root)
            if dataset.demographics is not None:
                protected.append(dataset.demographics)
            protected.extend(
                value for value in dataset.options.values() if isinstance(value, Path)
            )
        for row in manifest.to_dict("records"):
            protected.extend(row["recording_paths"])
            for field in {field for field, _ in _AUXILIARY.values()} | {
                "layout_path",
                "mri_surface",
            }:
                value = row.get(field)
                if isinstance(value, str) and value and value != "None":
                    protected.extend(Path(part) for part in value.split("*") if part)
        protected = [Path(path).resolve() for path in protected]
        # Check every deletion before changing anything. A managed directory
        # may be an ancestor of an input even when output_dir is outside root.
        for path in existing:
            if path.is_symlink():
                continue
            resolved = path.resolve()
            if any(source.is_relative_to(resolved) for source in protected):
                raise ValueError(
                    f"Cannot remove managed output {path}: it contains input data."
                )
        if existing:
            message = (
                "Existing managed output(s) will be removed before rerun: "
                + ", ".join(str(path) for path in existing)
            )
            warnings.warn(message, UserWarning, stacklevel=2)
            _LOG.warning(message)
        for path in existing:
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)

    def run(
        self, dataset: Dataset | Sequence[Dataset], *, executor: Executor | None = None
    ) -> FeatureDataset:
        """Process datasets with optional participant execution for resting-state data."""
        if executor is not None:
            if not isinstance(executor, Executor):
                raise TypeError("executor must be a MEGaNorm Executor.")
            if self.config.analysis_type == "erp":
                raise ValueError(
                    "ERP currently supports only default serial execution."
                )
        datasets = self._prepare_run(dataset)
        from ._executors.extraction import run_slurm
        from .executors import SlurmExecutor

        if isinstance(executor, SlurmExecutor):
            return run_slurm(self, datasets, executor)
        return self._run_datasets(datasets, executor)

    def _prepare_run(self, dataset):
        self._last_report = None
        self.config = self.config._validated_copy()
        self.config._pipeline_contract = self._contract
        if self._contract is not None:
            self._contract.validate_settings(self.config)
        datasets = [dataset] if isinstance(dataset, Dataset) else list(dataset)
        if not datasets or not all(isinstance(d, Dataset) for d in datasets):
            raise ValueError(
                "Provide one Dataset or a nonempty sequence of Dataset objects."
            )
        if len({d.name for d in datasets}) != len(datasets):
            raise ValueError("Dataset names must be unique.")
        return copy.deepcopy(datasets)

    def rerun(self, *, executor=None) -> FeatureDataset:
        """Recover a recorded SLURM run, giving failed participants one new attempt."""
        from ._executors.checkpoint import output_lock
        from ._executors.extraction import run_slurm

        self.config = self.config._validated_copy()
        self.config._pipeline_contract = self._contract
        if not (self.output_dir / ".meganorm-slurm/current.json").is_file():
            raise ValueError(f"No recorded SLURM run in {self.output_dir}.")
        with output_lock(self.output_dir):
            return run_slurm(self, executor=executor)

    @staticmethod
    def _check_output_names(datasets):
        # The aggregate table shares the Features directory with named cohorts.
        names = [component(d.name).casefold() for d in datasets]
        if "all_features.csv" in names or len(set(names)) != len(names):
            raise ValueError(
                "Dataset names conflict with another extraction output path."
            )

    def _run_datasets(self, datasets, executor, manifests=None):
        if self.config.analysis_type != "erp" and getattr(
            executor, "named_outputs", executor is None
        ):
            self._check_output_names(datasets)
        if len(datasets) > 1:
            from ._pipeline import run_cohorts

            try:
                result = run_cohorts(
                    self, datasets, executor=executor, captured=manifests
                )
                if self._contract is not None:
                    self._contract.validate_result(result)
                return result
            except (_PipelineCompatibilityError, _FeatureSchemaError) as error:
                if self._contract is not None:
                    self._reject_report(error)
                raise
        manifest = manifests[0] if manifests is not None else datasets[0].discover()
        return self._run_single(datasets, manifest, executor=executor)

    def _snapshot(self, datasets, manifest):
        snapshot = capture_provenance(
            self.config, datasets, pd.DataFrame(), (), manifest=manifest
        )
        if self._contract is not None:
            self._contract.preflight(snapshot, datasets, manifest)
        return snapshot

    def _reject_report(self, error):
        if self._last_report is None:
            return
        processing, summary, manifest, paths, root = self._last_report
        processing, summary = processing.copy(), copy.deepcopy(summary)
        if "status" in processing:
            rejected = processing.status.isin(["success", "partial"])
            processing.loc[rejected, "status"] = "failed"
            processing.loc[rejected, "error_type"] = type(error).__name__
            processing.loc[rejected, "error_message"] = str(error)
        counts = dict(
            succeeded=0,
            partial=0,
            collected=0,
            matched_demographics=0,
            status="rejected",
        )
        summary.update(
            **counts,
            failed=(
                int(processing.status.eq("failed").sum())
                if "status" in processing
                else 0
            ),
        )
        for name, detail in summary.get("datasets", {}).items():
            rows = (
                processing.loc[processing.dataset == name]
                if "dataset" in processing
                else processing
            )
            if len(rows):
                detail.update(**counts, failed=int(rows.status.eq("failed").sum()))
        if not self._cohort_child:
            processing.to_csv(paths["processing"])
            paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._last_report = processing, summary, manifest, paths, root

    def _worker_config_path(self, config_path, feature_dir):
        """Prepare mutable template derivatives outside verified shared inputs.

        A private working copy per dataset also isolates duplicate local subject
        IDs across cohorts. Provenance retains the verified input resource.
        """
        if self._contract is None or not (
            self.config.apply_source_localization and self.config.apply_mri_template
        ):
            return config_path
        expected = self._contract.recipe.to_dict()["resources"][
            "freesurfer_template_path"
        ]
        source = Path(self.config.freesurfer_template_path)
        target = feature_dir / "resources" / "template"
        try:
            shutil.copytree(source, target)
        except OSError as error:
            raise _PipelineCompatibilityError(
                "Could not create the local template working copy; check disk space and permissions."
            ) from error
        if (
            _resource_identity(target) != expected
            or _resource_identity(source) != expected
        ):
            raise _PipelineCompatibilityError(
                "Template resource changed while creating its local working copy."
            )
        config = self.config.model_copy(deep=True)
        config.freesurfer_template_path = str(target)
        path = target.parent / "worker_config.json"
        config.save(str(path))
        return path

    def _run_single(self, datasets, manifest, *, executor=None):
        try:
            result = self._execute_single(datasets, manifest, executor=executor)
            if self._contract is not None:
                self._contract.validate_result(result)
            return result
        except (_PipelineCompatibilityError, _FeatureSchemaError) as error:
            if self._contract is not None:
                self._reject_report(error)
            raise

    def _execute_single(self, datasets, manifest, *, executor=None):
        """Execute a captured discovery manifest without re-discovering inputs."""
        self._last_report = None
        if manifest.participant_id.duplicated().any():
            raise ValueError(
                "Duplicate participant IDs across datasets; globally unique IDs are required."
            )
        if self.config.analysis_type == "erp":
            self._preflight_erp(datasets, manifest)
            snapshot = self._snapshot(datasets, manifest)
            result = self._run_erp(datasets, manifest)
            result._provenance = finish_provenance(
                snapshot, result.data, result.feature_names
            )
            return result
        counts = self._preflight(datasets, manifest)
        snapshot = self._snapshot(datasets, manifest)
        from ._executors.extraction import extraction_lock

        with (
            nullcontext()
            if self._cohort_child
            else extraction_lock(self.output_dir, executor)
        ):
            return self._extract_rest(datasets, manifest, executor, counts, snapshot)

    def _participant_result(self, info, attempt, temp, backend, named, feature_names):
        """Validate one participant and atomically expose products from an isolated attempt."""
        from ._executors.checkpoint import CoordinationError
        from ._executors.scheduler import _SlurmRun

        participant = info["participant_id"]
        path = temp / f"{participant}.csv"
        if attempt is not None:
            from ._executors.worker import read_attempt, publish_attempt

            path = read_attempt(attempt, info)
        header = pd.read_csv(path, nrows=0)
        id_column = header.columns[0]
        frame = pd.read_csv(path, dtype={id_column: str}).set_index(id_column)
        if (
            len(frame) != 1
            or str(frame.index[0]) != participant
            or not frame.columns.is_unique
        ):
            raise ValueError(
                f"Invalid feature table for {participant}; expected one correctly indexed row."
            )
        names = tuple(c for c in frame if c not in _METADATA and "__" in c)
        if not names:
            raise _FeatureSchemaError(f"No extracted features for {participant}.")
        if feature_names is not None and names != feature_names:
            raise _FeatureSchemaError(
                f"Inconsistent extracted feature columns for {participant}."
            )
        if self._contract is not None:
            self._contract.validate_features(frame, names)
        if attempt is not None:
            try:
                if isinstance(backend, _SlurmRun) and backend.generation:
                    publish_attempt(
                        attempt,
                        path,
                        temp,
                        named=named,
                        registry=backend.publication_registry(info),
                        features_root=backend.directory.parent.parent / "Features",
                    )
                else:
                    publish_attempt(attempt, path, temp, named=named)
            except OSError as error:
                if isinstance(backend, _SlurmRun):
                    raise CoordinationError(
                        f"Could not publish attempt {attempt}; rerun to finish publication."
                    ) from error
                raise
        return frame, names

    def _prepare_named_outputs(self, datasets, executor):
        """Create cohort directories and connect SLURM completion to publication."""
        from ._executors.scheduler import _SlurmRun

        root = self.output_dir / "Features"
        for dataset in datasets:
            (participant_dir(root, (dataset.name,)) / "participants").mkdir(
                parents=True, exist_ok=True
            )
        if not isinstance(executor, _SlurmRun):
            return

        def publish(key):
            dataset, participant = key
            info = {"dataset": dataset, "participant_id": participant}
            temp = participant_dir(root, (dataset,)) / "participants"
            try:
                result = self._participant_result(
                    info,
                    executor.tasks[key],
                    temp,
                    executor,
                    True,
                    executor.published_schema,
                )
            except (OSError, ValueError, KeyError, WorkerFailure):
                # Ordered collection records participant failures using the run's on_error policy.
                return
            executor.ready[key] = result
            executor.published_schema = result[1]
            executor.outcome(info, True)

        executor.publish_completed = publish
        for key, job in executor.jobs.items():
            if job["state"] == "COMPLETED" and not executor.needs_submission(key):
                publish(key)

    def _extract_rest(self, datasets, manifest, executor, counts, snapshot):
        if not self._cohort_child:
            self._prepare_outputs(datasets, manifest, executor)
        root = self.output_dir
        named = getattr(executor, "named_outputs", executor is None)
        feature_dir = root / "Features"
        if named:
            if not self._cohort_child:
                self._prepare_named_outputs(datasets, executor)
            feature_dir = participant_dir(feature_dir, (datasets[0].name,))
        temp = feature_dir / ("participants" if named else "temp")
        temp.mkdir(parents=True, exist_ok=True)
        if self.config.save_preprocessed_data and not named:
            (root / "Features" / "Saved_outputs" / "Preprocessed_data").mkdir(
                parents=True, exist_ok=True
            )
        config_path = root / "config.json"
        if not self._cohort_child:
            self.config.save(str(config_path), overwrite=True)
        rows = []
        successful = {}
        feature_names = None
        from ._executors.checkpoint import CoordinationError
        from ._executors.scheduler import _SlurmRun, Unattempted

        processing_columns = [
            "dataset",
            "status",
            "error_type",
            "error_message",
            "feature_path",
            "log_path",
        ]
        if isinstance(executor, _SlurmRun):
            processing_columns += [
                "job_id",
                "attempt",
                "scheduler_state",
                "scheduler_log",
            ]
        paths = {
            "config": config_path,
            "manifest": root / "manifest.csv",
            "processing": root / "processing.csv",
            "summary": root / "run_summary.json",
        }
        serial_manifest = serialize_manifest(manifest)
        if not self._cohort_child:
            serial_manifest.to_csv(paths["manifest"], index=False)

        def report():
            table, summary = build_run_report(
                rows,
                columns=["participant_id", *processing_columns],
                counts=counts,
                discovered=len(manifest),
                succeeded=len(successful),
                demo_names={d.name for d in datasets if d.demographics is not None},
            )
            if not self._cohort_child:
                table.to_csv(paths["processing"])
                paths["summary"].write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
            self._last_report = (table, summary, manifest, paths.copy(), root)
            return table, summary

        if self.progress:
            _LOG.info("Found %d participants", len(manifest))
        try:
            worker_config_path = self._worker_config_path(config_path, feature_dir)
            records = manifest.to_dict("records")
            backend = _SerialExecutor() if executor is None else executor
            with backend.execute(
                records,
                worker=(
                    partial(_extract_participant, log_root=root / "logs")
                    if named
                    else _extract_participant
                ),
                config_path=worker_config_path,
                temp_dir=temp,
            ) as result_for:
                for info in records:
                    participant = info["participant_id"]
                    path = temp / f"{participant}.csv"
                    log = (
                        root
                        / "Features"
                        / "Saved_outputs"
                        / "log_summary"
                        / f"subject_{participant}_report.log"
                    )
                    if named:
                        log = (
                            participant_dir(
                                root / "logs", (info["dataset"], participant)
                            )
                            / "processing.log"
                        )
                    row = processing_row(info, feature_path=path, log_path=log)
                    rows.append(row)
                    try:
                        if self.progress:
                            _LOG.info(
                                "Processing %s (%d/%d)",
                                participant,
                                len(rows),
                                len(manifest),
                            )
                        attempt = result_for(info)
                        ready = (
                            backend.ready.pop((info["dataset"], participant), None)
                            if isinstance(backend, _SlurmRun)
                            else None
                        )
                        if ready is None:
                            expected = (
                                backend.published_schema
                                if isinstance(backend, _SlurmRun)
                                and backend.published_schema is not None
                                else feature_names
                            )
                            frame, names = self._participant_result(
                                info, attempt, temp, backend, named, expected
                            )
                        else:
                            frame, names = ready
                        feature_names = names
                        row["status"] = "success"
                        successful[participant] = frame.assign(subject=participant)
                        if ready is None and isinstance(backend, _SlurmRun):
                            backend.outcome(info, True)
                    except Exception as error:
                        if named and executor is None:
                            path.unlink(missing_ok=True)
                        if isinstance(error, CoordinationError):
                            raise
                        if isinstance(backend, _SlurmRun):
                            if backend.jobs.get((info["dataset"], participant), {}).get(
                                "validated"
                            ):
                                raise CoordinationError(
                                    "Previously accepted participant output failed validation."
                                ) from error
                            backend.outcome(info, False)
                            if backend.generation:
                                registry = backend.publication_registry(info)
                                if registry.exists():
                                    from ._executors.worker import registered_products

                                    for product in registered_products(
                                        registry,
                                        backend.directory.parent.parent / "Features",
                                    ):
                                        product.unlink(missing_ok=True)
                                    registry.unlink()
                                (temp / f"{participant}.csv").unlink(missing_ok=True)
                        if isinstance(error, WorkerFailure):
                            row["log_path"] = str(error.log_path)
                        row.update(
                            status=(
                                "not_started"
                                if isinstance(error, Unattempted)
                                else "failed"
                            ),
                            error_type=(
                                error.error_type
                                if isinstance(error, WorkerFailure)
                                else type(error).__name__
                            ),
                            error_message=str(error),
                        )
                        if (
                            isinstance(error, WorkerFailure)
                            and error.error_type == "CANCELLED"
                        ):
                            row["status"] = "cancelled"
                        skipped = (
                            row["status"] in {"not_started", "cancelled"}
                            and isinstance(backend, _SlurmRun)
                            and backend.recovering
                        )
                        if (
                            isinstance(backend, _SlurmRun)
                            and backend.eligible is not None
                        ):
                            skipped |= (
                                info["dataset"],
                                participant,
                            ) not in backend.eligible
                        if (self.on_error == "raise" and not skipped) or isinstance(
                            error, (_FeatureSchemaError, _PipelineCompatibilityError)
                        ):
                            raise
                    finally:
                        if isinstance(backend, _SlurmRun):
                            row.update(backend.diagnostics(info))
                        report()
            if not successful:
                raise _NoUsableParticipants(
                    "All participants failed; inspect processing.csv and per-participant logs."
                )
            features = pd.concat(successful.values())
            features.index = pd.Index(
                features.subject.to_numpy(), name="participant_id"
            )
            data, counts = attach_metadata(features, datasets, manifest)
            data_path = root / "features_with_demographics.csv"
            if not self._cohort_child:
                features_path = root / "Features" / "all_features.csv"
                features.to_csv(features_path)
                data.to_csv(data_path)
                paths.update(features=features_path, data=data_path)
            processing, summary = report()
            if self.progress:
                _LOG.info(
                    "%d processed successfully; %d failed",
                    summary["succeeded"],
                    summary["failed"],
                )
            return FeatureDataset(
                data,
                feature_names,
                manifest,
                processing,
                summary,
                root,
                paths,
                finish_provenance(snapshot, data, feature_names),
            )
        finally:
            report()

    def _preflight_erp(self, datasets, manifest):
        """Validate every ERP input before processing or replacing outputs."""
        from meganorm.src.erp import extract_erp_idps, _erp_components
        from meganorm.utils.erp import (
            ERPEventSpec,
            erp_metadata_paths,
            validate_erp_subject_id,
        )

        settings = self.config.erp
        if self.config.save_preprocessed_data or self.config.save_segmented_data:
            raise ValueError(
                "ERP cohort raw/epoch saving is not supported yet; use the standalone API."
            )
        components = _erp_components(self.config)
        schema = tuple(extract_erp_idps("_schema", {}, components)[0].columns)
        parent = (self.output_dir / "erp").resolve()
        for dataset in datasets:
            if parent.is_relative_to(dataset.root) or dataset.root.is_relative_to(
                parent
            ):
                raise ValueError(
                    "ERP output directory must be separate from input datasets."
                )
            if dataset.options:
                raise ValueError(
                    "ERP datasets currently use embedded events and local EEG sidecars; legacy dataset options are unsupported."
                )
            if dataset.device is not None:
                raise ValueError(
                    "EEG ERP readers infer format; omit the MEG device setting."
                )
            if dataset.erp_events is None:
                raise ValueError(f"Dataset {dataset.name} requires erp_events.")
            spec = ERPEventSpec.model_validate(dataset.erp_events.model_dump())
            settings.validate_events(spec)
        selected = []
        for info in manifest.to_dict("records"):
            validate_erp_subject_id(info["participant_id"])
            try:
                path = info["recording_paths"][self.config.which_meg_session]
            except IndexError as error:
                raise ValueError(
                    f"Invalid session index for {info['participant_id']}."
                ) from error
            if not path.exists():
                raise FileNotFoundError(f"Selected recording missing: {path}")
            erp_metadata_paths(path)
            selected.append(path)
        manifest["selected_recording"] = selected
        _, counts = attach_metadata(
            pd.DataFrame(index=manifest.participant_id, columns=schema),
            datasets,
            manifest,
        )
        return schema, counts

    def _run_erp(self, datasets, manifest):
        """Run EEG ERP participants without resetting any prior run outputs."""
        import uuid
        import numpy as np
        from meganorm.utils.erp import (
            write_erp_json,
            write_erp_table,
        )

        config = self.config.model_copy(deep=True)
        settings = config.erp
        schema, counts = self._preflight_erp(datasets, manifest)
        parent = (self.output_dir / "erp").resolve()
        root = parent / uuid.uuid4().hex
        root.mkdir(parents=True, exist_ok=False)
        paths = {
            name: root / filename
            for name, filename in (
                ("config", "config.json"),
                ("manifest", "manifest.csv"),
                ("processing", "processing.csv"),
                ("summary", "run_summary.json"),
                ("schema", "feature_schema.json"),
                ("datasets", "datasets.json"),
            )
        }
        write_erp_json(paths["config"], config.model_dump(mode="json"))
        write_erp_json(paths["schema"], list(schema))
        write_erp_json(paths["datasets"], {d.name: d._settings() for d in datasets})
        serial = serialize_manifest(manifest, structured=True)
        write_erp_table(paths["manifest"], serial, index=False)
        rows, frames, quality = [], [], []
        columns = [
            "participant_id",
            "dataset",
            "status",
            "error_type",
            "error_message",
            "feature_path",
            "qc_path",
            "log_path",
        ]

        def report():
            processing, summary = build_run_report(
                rows,
                columns=columns,
                counts=counts,
                analysis_type="erp",
                discovered=len(manifest),
                succeeded=sum(r["status"] == "success" for r in rows),
                collected=len(frames),
                demo_names={d.name for d in datasets if d.demographics is not None},
            )
            write_erp_table(paths["processing"], processing)
            write_erp_json(paths["summary"], summary)
            self._last_report = (processing, summary, manifest, paths.copy(), root)
            if settings.save_report:
                try:
                    from meganorm.plots.erp_report import write_erp_index

                    paths["report"] = write_erp_index(root, processing)
                except Exception as error:
                    if not paths.get("report", root / "index.html").is_file():
                        paths.pop("report", None)
                    _LOG.warning("Could not update ERP cohort report: %s", error)
            return processing, summary

        report()
        try:
            for info in manifest.to_dict("records"):
                participant = info["participant_id"]
                directory = root / "participants" / participant
                row = processing_row(
                    info,
                    feature_path=directory / "features.csv",
                    qc_path=directory / "qc.csv",
                    log_path=directory / "processing.log",
                )
                rows.append(row)
                try:
                    if self.progress:
                        _LOG.info(
                            "Processing ERP participant %s (%d/%d)",
                            participant,
                            len(rows),
                            len(manifest),
                        )
                    process_erp_participant(
                        info,
                        participant_id=participant,
                        config=config.model_copy(deep=True),
                        output_root=root,
                    )
                    complete = json.loads((directory / "complete.json").read_text())
                    for name in (
                        "features.csv",
                        "qc.csv",
                        "preprocessing.json",
                        "provenance.json",
                        "processing.log",
                    ):
                        if not (directory / name).is_file():
                            raise ValueError(f"Incomplete ERP output: {name}.")
                    frame = pd.read_csv(
                        directory / "features.csv",
                        index_col=0,
                        dtype={0: str},
                        keep_default_na=False,
                    )
                    if (
                        frame.index.tolist() != [participant]
                        or tuple(frame.columns) != schema
                        or complete.get("subject") != participant
                        or complete.get("feature_names") != list(schema)
                    ):
                        raise _FeatureSchemaError(
                            f"Invalid ERP feature identity/schema for {participant}."
                        )
                    frame = frame.apply(
                        lambda column: pd.to_numeric(
                            column.where(column != "", np.nan), errors="raise"
                        )
                    )
                    if np.isinf(frame.to_numpy()).any():
                        raise ValueError("ERP features must be finite or NaN.")
                    finite = np.isfinite(frame.to_numpy())
                    status = (
                        "success"
                        if finite.all()
                        else "partial" if finite.any() else "failed"
                    )
                    if complete.get("status") != status:
                        raise ValueError(
                            "ERP completion status disagrees with feature values."
                        )
                    if self._contract is not None:
                        self._contract.validate_features(frame, schema)
                    qc = pd.read_csv(
                        directory / "qc.csv",
                        dtype={"subject": str},
                        keep_default_na=False,
                    )
                    if (
                        not {"subject", "idp", "status"}.issubset(qc)
                        or qc.idp.tolist() != list(schema)
                        or not qc.subject.eq(participant).all()
                    ):
                        raise _FeatureSchemaError(
                            "ERP QC identity/schema does not match features."
                        )
                    if status == "failed":
                        raise ValueError(
                            "No requested ERP IDP is usable; inspect participant QC."
                        )
                    row["status"] = status
                    frames.append(frame)
                    quality.append(qc)
                except Exception as error:
                    row.update(
                        status="failed",
                        error_type=type(error).__name__,
                        error_message=str(error),
                    )
                    if self.on_error == "raise" or isinstance(
                        error, (_FeatureSchemaError, _PipelineCompatibilityError)
                    ):
                        raise
                except BaseException as error:
                    row.update(
                        error_type=type(error).__name__, error_message=str(error)
                    )
                    raise
                finally:
                    report()
            if not frames:
                raise _NoUsableParticipants(
                    "All participants failed; inspect processing.csv and participant logs."
                )
            features = pd.concat(frames)
            features.index.name = "participant_id"
            data, _ = attach_metadata(features, datasets, manifest)
            paths.update(
                features=root / "features.csv",
                data=root / "features_with_demographics.csv",
                qc=root / "qc.csv",
            )
            write_erp_table(paths["features"], features)
            write_erp_table(paths["data"], data)
            write_erp_table(
                paths["qc"], pd.concat(quality, ignore_index=True), index=False
            )
            processing, summary = report()
            return FeatureDataset(
                data, schema, manifest, processing, summary, root, paths
            )
        finally:
            report()
