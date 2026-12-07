"""Filesystem protocol for one preflighted resting-state participant attempt."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path
from uuid import uuid4

from ._processing import WorkerFailure, _FLAGS
from meganorm.utils.IO import Config, select_session_path


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _validate_subject(subject):
    if (
        not isinstance(subject, str)
        or Path(subject).name != subject
        or subject in {"", ".", ".."}
    ):
        raise ValueError("Expected a single participant identifier.")


def prepare_task(run_dir, info, *, config_path):
    """Create an independent attempt inside the caller's run directory."""
    _validate_subject(info["participant_id"])
    directory = Path(run_dir).resolve() / uuid4().hex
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
    directory.mkdir(parents=True, exist_ok=False)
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
    from .pipeline import _extract_participant

    path = Path(path).resolve()
    task = _read_task(path)
    directory = path.parent
    info = task["record"]
    subject = info["participant_id"]
    feature = _feature_path(directory, subject)
    # Exclusive creation prevents a duplicate launch from modifying this attempt.
    feature.parent.mkdir(parents=True, exist_ok=False)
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


def publish_attempt(path, feature, temp_dir):
    """Expose validated participant products in the cohort output layout."""
    saved = feature.parent.parent / "Saved_outputs"
    subject = feature.stem
    # Immutable attempt files remain available for inspection. Install the
    # feature link last so interrupted publication can be retried idempotently.
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    owner = temp_dir / ".attempts" / subject
    outputs = [(path, owner)]
    outputs += [
        (p, temp_dir.parent / p.relative_to(saved.parent))
        for p in sorted(saved.rglob("*"))
        if p.is_file()
    ]
    outputs.append((feature, temp_dir / feature.name))
    for source, target in outputs:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.symlink_to(source)
        except FileExistsError:
            if not target.is_symlink() or target.readlink() != source:
                raise FileExistsError(
                    f"Participant output already exists: {target}"
                ) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    execute_task(parser.parse_args().task)
