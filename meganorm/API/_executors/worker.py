"""Execution and validation of one preflighted participant task."""

import argparse
import json
import os
import shutil
import traceback
from pathlib import Path
from uuid import uuid4

from meganorm.utils.extraction_paths import scientific_dir
from meganorm.utils.IO import Config, select_session_path

from .._pipeline import _FLAGS, WorkerFailure
from .checkpoint import _digest, _write_json


def _validate_subject(subject):
    if (
        not isinstance(subject, str)
        or Path(subject).name != subject
        or subject in {"", ".", ".."}
    ):
        raise ValueError("Expected a single participant identifier.")


def prepare_task(run_dir, info, *, config_path, token=None, logs=None):
    """Create an independent attempt inside the caller's run directory."""
    _validate_subject(info["participant_id"])
    directory = Path(run_dir).resolve()
    if token is None:
        directory /= uuid4().hex
    config_path = Path(config_path).resolve(strict=True)
    record = {
        key: info[key]
        for key in (
            "dataset",
            "participant_id",
            "selected_recording",
            "rest_record",
            *_FLAGS,
        )
        if key in info
    }
    record = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in record.items()
    }
    task = dict(
        version=1,
        run=str(directory.parent),
        attempt=directory.name,
        config=str(config_path),
        config_sha256=_digest(config_path),
        record=record,
    )
    if token is not None:
        task["token"] = token
    if logs is not None:
        task["logs"] = str(logs)
    directory.mkdir(parents=True, exist_ok=token is not None)
    path = directory / "task.json"
    _write_json(path, task)
    return path


def _read_task(path):
    task = json.loads(path.read_text(encoding="utf-8"))
    _validate_subject(task["record"]["participant_id"])
    if (
        task["version"] != 1
        or task["attempt"] != path.parent.name
        or task["run"] != str(path.parent.parent)
    ):
        raise ValueError("Invalid participant task identity or version.")
    return task


def _feature_path(directory, subject):
    return directory / "Features" / "temp" / f"{subject}.csv"


def execute_task(path):
    """Execute once. An interrupted attempt keeps its private partial files."""
    from ..pipeline import _extract_participant

    path = Path(path).resolve()
    task = _read_task(path)
    directory = path.parent
    if "token" in task:
        expected = os.environ.get("MEGANORM_WORKER_TOKEN", task["token"])
        if expected != task["token"]:
            raise ValueError("Superseded SLURM worker.")
        started = directory / "started"
        if started.exists() and started.read_text() == expected:
            raise ValueError("Duplicate worker launch.")
        started.write_text(expected)
        logs = Path(task["logs"])
        (directory / "result.json").unlink(missing_ok=True)
        if (directory / "Features").exists():
            shutil.rmtree(directory / "Features")
        summary = directory / "Features" / "Saved_outputs" / "log_summary"
        summary.mkdir(parents=True)
        (summary / f"subject_{task['record']['participant_id']}_report.log").symlink_to(
            logs / "processing.log"
        )
    info = task["record"]
    subject = info["participant_id"]
    feature = _feature_path(directory, subject)
    # Exclusive creation prevents a duplicate launch from modifying this attempt.
    feature.parent.mkdir(parents=True, exist_ok=False)
    if "logs" in task:
        logs = Path(task["logs"])
        (logs / "error.log").unlink(missing_ok=True)
        (logs / "processing.log").write_text("")
    result = {"task_sha256": _digest(path)}
    try:
        config_path = Path(task["config"])
        if _digest(config_path) != task["config_sha256"]:
            raise ValueError("Worker configuration changed after task preparation.")
        config = Config.load(str(config_path))
        if config.analysis_type != "rest" or config.apply_source_localization:
            raise ValueError(
                "This worker supports sensor-space resting-state extraction."
            )
        selected = select_session_path(info["rest_record"], config.which_meg_session)
        if Path(selected).resolve() != Path(info["selected_recording"]).resolve():
            raise ValueError("Recording selection differs from the preflight manifest.")
        _extract_participant(
            info,
            participant_id=subject,
            config_path=config_path,
            temp_dir=feature.parent,
        )
        result.update(status="success", feature_sha256=_digest(feature))
    except Exception as error:
        (directory / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        result.update(
            status="failed", error_type=type(error).__name__, error_message=str(error)
        )
        _write_json(directory / "result.json", result)
        raise
    _write_json(directory / "result.json", result)


def read_attempt(path, info):
    """Verify the completion record for the requested cohort and participant."""
    path = Path(path).resolve()
    task = _read_task(path)
    if any(task["record"][key] != info[key] for key in ("dataset", "participant_id")):
        raise ValueError("Completion record belongs to a different participant.")
    result = json.loads((path.parent / "result.json").read_text(encoding="utf-8"))
    if result["task_sha256"] != _digest(path):
        raise ValueError("Completion record belongs to a different task.")
    subject = task["record"]["participant_id"]
    feature = _feature_path(path.parent, subject)
    saved = feature.parent.parent / "Saved_outputs"
    if result["status"] == "failed":
        log = saved / "log_summary" / f"subject_{subject}_report.log"
        raise WorkerFailure(result, log if log.is_file() else path.parent / "error.log")
    if result["status"] != "success" or _digest(feature) != result["feature_sha256"]:
        raise ValueError("Incomplete or changed participant output.")

    return feature


def registered_products(registry, features_root):
    if not registry.exists():
        return set()
    products = {Path(value) for value in json.loads(registry.read_text())}
    if any(
        not path.parent.resolve().is_relative_to(features_root) for path in products
    ):
        raise ValueError("Invalid path in participant publication record.")
    return products


def publish_attempt(
    path, feature, temp_dir, *, registry=None, features_root=None, named=False
):
    """Expose validated participant products in the cohort output layout."""
    saved = feature.parent.parent / "Saved_outputs"
    subject = feature.stem
    # Immutable attempt files remain available for inspection. Install the
    # feature link last so interrupted publication can be retried idempotently.
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    owner = temp_dir / ".attempts" / subject
    outputs = [] if registry is not None or named else [(path, owner)]
    for source in sorted(saved.rglob("*")):
        if not source.is_file():
            continue
        target = temp_dir.parent / source.relative_to(saved.parent)
        if named:
            category, *parts = source.relative_to(saved).parts
            if category == "log_summary":
                continue
            if category == "PSDs" and source.suffix == ".png":
                category = "PSD_figures"
            target = scientific_dir(temp_dir.parent, category).joinpath(*parts)
        outputs.append((source, target))
    outputs.append((feature, temp_dir / feature.name))
    previous = registered_products(registry, features_root) if registry else set()
    for source, target in outputs:
        target.parent.mkdir(parents=True, exist_ok=True)
        if registry is not None:
            if not target.parent.resolve().is_relative_to(features_root):
                raise ValueError(
                    "Participant output is outside the managed Features directory."
                )
            if target.is_file() and target.samefile(source):
                continue
            if target.exists() and target not in previous:
                legacy = (
                    owner.is_symlink()
                    and target.is_symlink()
                    and target.readlink().is_relative_to(owner.readlink().parent)
                )
                if not legacy:
                    raise FileExistsError(
                        f"Participant output already exists: {target}"
                    )
            temporary = target.with_name(target.name + ".publishing")
            temporary.unlink(missing_ok=True)
            if source == path or source.is_symlink():
                temporary.symlink_to(source.resolve())
            else:
                os.link(source, temporary)
            temporary.replace(target)
            continue
        try:
            target.symlink_to(source)
        except FileExistsError:
            if not target.is_symlink() or target.readlink() != source:
                raise FileExistsError(
                    f"Participant output already exists: {target}"
                ) from None

    if registry is not None:
        current = {target for _, target in outputs}
        for stale in previous - current:
            Path(stale).unlink(missing_ok=True)
        registry.parent.mkdir(parents=True, exist_ok=True)
        _write_json(registry, sorted(map(str, current)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    execute_task(parser.parse_args().task)


if __name__ == "__main__":
    main()
