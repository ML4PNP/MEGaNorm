"""Combine ordinary dataset runs without changing recording-level identities."""

from contextlib import nullcontext
import json
import logging
import uuid
from urllib.parse import quote

import pandas as pd

from ._metadata import attach_metadata
from ._provenance import finish_provenance
from ._reporting import serialize_manifest
from .results import FeatureDataset

_LOG = logging.getLogger(__name__)


def _qualified(dataset, subject):
    return f"{quote(dataset, safe='')}::{quote(str(subject), safe='')}"


def run_cohorts(pipeline, datasets, *, executor=None, captured=None):
    """Keep worker IDs local and qualify the combined modeling/report indices."""
    from ._slurm_run import extraction_lock

    is_erp = pipeline.config.analysis_type == "erp"
    root = (
        pipeline.output_dir / "erp" / uuid.uuid4().hex
        if is_erp
        else pipeline.output_dir
    )
    manifests = []
    seen_recordings = set()
    # Validate every source before clearing outputs or processing any cohort.
    for position, dataset in enumerate(datasets):
        if root.is_relative_to(dataset.root):
            raise ValueError("output_dir must be outside every input dataset root.")
        manifest = dataset.discover() if captured is None else captured[position]
        for paths in manifest.recording_paths:
            resolved = {path.resolve() for path in paths}
            if resolved & seen_recordings:
                raise ValueError(
                    "Duplicate recordings across datasets; resolve overlapping cohorts before processing."
                )
            seen_recordings.update(resolved)
        attach_metadata(
            pd.DataFrame(index=manifest.participant_id), [dataset], manifest
        )
        if pipeline.config.analysis_type != "erp":
            pipeline._preflight([dataset], manifest)
        else:
            pipeline._preflight_erp([dataset], manifest)
        manifests.append(manifest)
    snapshot = pipeline._snapshot(datasets, pd.concat(manifests, ignore_index=True))
    guard = nullcontext() if is_erp else extraction_lock(root, executor)
    with guard:
        return _collect_cohorts(
            pipeline, datasets, manifests, snapshot, root, executor, is_erp
        )


def _collect_cohorts(pipeline, datasets, manifests, snapshot, root, executor, is_erp):
    from .pipeline import Pipeline, _NoUsableParticipants, _FeatureSchemaError
    from ._slurm_run import queue_cohorts

    config = snapshot.config
    config._pipeline_contract = pipeline._contract
    if not is_erp:
        pipeline._prepare_outputs(
            datasets, pd.concat(manifests, ignore_index=True), executor
        )
    root.mkdir(parents=True, exist_ok=True)
    config.save(str(root / "config.json"), overwrite=True)
    paths = {
        "config": root / "config.json",
        "manifest": root / "manifest.csv",
        "processing": root / "processing.csv",
        "summary": root / "run_summary.json",
        "data": root / "features_with_demographics.csv",
        "features": root / "Features" / "all_features.csv",
    }
    if is_erp:
        paths.update(
            schema=root / "feature_schema.json", datasets=root / "datasets.json"
        )
        paths["datasets"].write_text(
            json.dumps(
                {d.name: d._settings() for d in datasets}, indent=2, default=str
            ),
            encoding="utf-8",
        )
    frames, reports, combined_manifests, per_dataset, quality = [], [], [], {}, []
    for dataset, manifest in zip(datasets, manifests):
        per_dataset[dataset.name] = dict(
            discovered=len(manifest),
            attempted=0,
            succeeded=0,
            partial=0,
            failed=0,
            interrupted=0,
            collected=0,
            matched_demographics=0,
            status="not_started",
        )
    feature_names = None

    def report():
        processing = pd.concat(reports) if reports else pd.DataFrame()
        manifest = (
            pd.concat(combined_manifests, ignore_index=True)
            if combined_manifests
            else pd.DataFrame()
        )
        summary = {
            "analysis_type": config.analysis_type,
            "datasets": per_dataset.copy(),
        }
        for name in (
            "discovered",
            "attempted",
            "succeeded",
            "partial",
            "failed",
            "interrupted",
            "collected",
            "matched_demographics",
        ):
            summary[name] = sum(value.get(name, 0) for value in per_dataset.values())
        processing.to_csv(paths["processing"])
        serialize_manifest(manifest, structured=True).to_csv(
            paths["manifest"], index=False
        )
        paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if is_erp and config.erp.save_report:
            try:
                from meganorm.plots.erp_report import write_erp_index

                paths["report"] = write_erp_index(root, processing)
            except Exception as error:
                if not paths.get("report", root / "index.html").is_file():
                    paths.pop("report", None)
                _LOG.warning("Could not update ERP cohort report: %s", error)
        pipeline._last_report = (processing, summary, manifest, paths.copy(), root)
        return processing, summary, manifest

    queue_cohorts(executor, manifests, paths["config"])
    for position, dataset in enumerate(datasets):
        runner = Pipeline(
            config=config.model_copy(deep=True),
            output_dir=root / "Features" / "cohorts" / f"dataset_{position + 1:03d}",
            on_error=pipeline.on_error,
            progress=pipeline.progress,
        )
        result = None
        accepted = False
        rejection = None
        try:
            result = runner._run_single(
                [dataset], manifests[position].copy(deep=True), executor=executor
            )
            if (
                feature_names is not None
                and tuple(result.feature_names) != feature_names
            ):
                raise _FeatureSchemaError(
                    "Incompatible feature schema across datasets."
                )
            feature_names = tuple(result.feature_names)
            data = result.data.copy()
            if "source_participant_id" in data.columns:
                raise ValueError(
                    "source_participant_id is reserved for multi-dataset identity."
                )
            data["source_participant_id"] = data.index.astype(str)
            data.index = pd.Index(
                [_qualified(dataset.name, value) for value in data.index],
                name="participant_id",
            )
            if is_erp:
                qc = pd.read_csv(
                    result.paths["qc"], dtype={"subject": str}, keep_default_na=False
                )
                qc["source_participant_id"] = qc.subject
                qc["dataset"] = dataset.name
                qc["subject"] = qc.subject.map(
                    lambda value: _qualified(dataset.name, value)
                )
                quality.append(qc)
            frames.append(data)
            accepted = True
        except _NoUsableParticipants:
            eligible = getattr(executor, "eligible", None)
            retained = eligible is not None and not any(
                (dataset.name, subject) in eligible
                for subject in manifests[position].participant_id
            )
            if (
                pipeline.on_error == "raise"
                and not retained
                and not (
                    getattr(executor, "recovering", False)
                    and runner._last_report is not None
                    and runner._last_report[0]
                    .status.isin(["not_started", "cancelled"])
                    .all()
                )
            ):
                raise
        except Exception as error:
            rejection = error
            raise
        finally:
            if runner._last_report is not None:
                processing, summary, manifest, _, child_root = runner._last_report
                processing, manifest = processing.copy(), manifest.copy()
                processing["source_participant_id"] = processing.index.astype(str)
                processing.index = pd.Index(
                    [_qualified(dataset.name, value) for value in processing.index],
                    name="participant_id",
                )
                manifest["source_participant_id"] = manifest.participant_id.astype(str)
                manifest["participant_id"] = manifest.participant_id.map(
                    lambda value: _qualified(dataset.name, value)
                )
                if is_erp:
                    manifest["participant_output_dir"] = (
                        manifest.source_participant_id.map(
                            lambda value: child_root / "participants" / value
                        )
                    )
                if result is not None and not accepted:
                    rejected_rows = processing.status.isin(["success", "partial"])
                    processing.loc[rejected_rows, "status"] = "failed"
                    processing.loc[rejected_rows, "error_type"] = type(
                        rejection
                    ).__name__
                    processing.loc[rejected_rows, "error_message"] = str(rejection)
                    summary = {
                        **summary,
                        "succeeded": 0,
                        "partial": 0,
                        "failed": int(processing.status.eq("failed").sum()),
                        "matched_demographics": 0,
                    }
                summary = {
                    **summary,
                    "collected": len(result.data) if accepted else 0,
                    "status": (
                        "completed"
                        if accepted
                        else (
                            "rejected"
                            if result is not None
                            else "failed_or_interrupted"
                        )
                    ),
                }
                reports.append(processing)
                combined_manifests.append(manifest)
                per_dataset[dataset.name] = summary
            report()
    if not frames:
        raise _NoUsableParticipants(
            "All participants failed; inspect per-dataset processing reports."
        )
    data = pd.concat(frames)
    paths["features"].parent.mkdir(parents=True, exist_ok=True)
    data[list(feature_names)].to_csv(paths["features"])
    data.to_csv(paths["data"])
    if is_erp:
        paths["schema"].write_text(
            json.dumps(list(feature_names), indent=2), encoding="utf-8"
        )
        paths["qc"] = root / "qc.csv"
        pd.concat(quality, ignore_index=True).to_csv(paths["qc"], index=False)
    processing, summary, manifest = report()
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
