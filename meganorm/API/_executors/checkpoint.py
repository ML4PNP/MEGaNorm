"""Filesystem identities, atomic checkpoints and trusted local serialization."""

import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from pickle import Unpickler
from urllib.parse import quote

import cloudpickle as pickle


class CoordinationError(RuntimeError):
    """The coordinator cannot safely infer a participant outcome."""


class SubmissionQuota(CoordinationError):
    """Confirmed rejection after bounded submission backoff."""


class Unattempted(RuntimeError):
    """A previous run stopped before submitting this participant."""


def component(label):
    encoded = quote(label, safe="")
    if label in {".", "..", "coordinator.out", "coordinator.err"}:
        encoded = encoded.replace(".", "%2E")
    if len(encoded) > 160:
        encoded = encoded[:96] + "-" + hashlib.sha256(label.encode()).hexdigest()
    return encoded


def participant_dir(root, key):
    directory = root.joinpath(*(component(value) for value in key))
    if directory.resolve() != directory:
        raise ValueError(f"Unexpected symlink in participant directory {directory}")
    return directory


def control_file(directory, generation, name):
    if directory.name == "current":
        return directory / f"{generation}.{name}"
    return directory / name


def current_directory(pointer, state):
    return pointer.parent / ("current" if state.get("in_place") else state["run"])


def latest_pointer(root):
    """Follow accepted parent-child edges; parallel leaves require an explicit choice."""
    pointer = root / ".meganorm-slurm" / "current.json"
    while True:
        state = json.loads(pointer.read_text())
        if (
            state.get("version") != 1
            or not state.get("detached")
            or state.get("root") != str(pointer.parent.parent)
            or not re.fullmatch(r"[a-f0-9]{32}", state.get("run", ""))
        ):
            raise ValueError(f"Unsupported or relocated SLURM checkpoint: {pointer}")
        if state.get("in_place"):
            return pointer, state
        source = str(current_directory(pointer, state))
        children = []
        for candidate in sorted(
            (pointer.parent.parent / "revisions").glob("*/.meganorm-slurm/current.json")
        ):
            if candidate.resolve() != candidate:
                raise ValueError(f"Unexpected symlink in legacy revision: {candidate}")
            child = json.loads(candidate.read_text())
            if child.get("submission_rejected"):
                continue
            if child.get("revision", {}).get("source") == source:
                children.append(candidate)
        if not children:
            return pointer, state
        if len(children) > 1:
            paths = ", ".join(str(p.parent.parent) for p in children)
            raise ValueError(
                f"Competing SLURM revisions: {paths}. Choose the intended scientific branch and open its output directory."
            )
        pointer = children[0]


def arm_launch(directory, token, stdout, stderr, *, participant=False):
    """Fence a stable log pair before truncation, including duplicate batch launches."""
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = directory / "launch.lock"
    ticket = directory / "launch.token"
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        ticket.write_text(token)

    return [
        sys.executable,
        str(Path(__file__).resolve()),
        str(directory),
        token,
        str(stdout),
        str(stderr),
        "worker" if participant else "coordinator",
    ]


def launch(directory, token, stdout, stderr, role, command):
    import fcntl

    directory = Path(directory)
    with (directory / "launch.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ticket = directory / "launch.token"
        if ticket.read_text() != token:
            return
        ticket.write_text("")
        for stream, name in ((1, stdout), (2, stderr)):
            path = Path(name)
            path.unlink(missing_ok=True)
            with path.open("xb") as target:
                os.dup2(target.fileno(), stream)
        if role == "worker":
            logs = Path(stderr).parent
            (logs / "processing.log").unlink(missing_ok=True)
            (logs / "processing.log").touch()
            (logs / "error.log").unlink(missing_ok=True)
            os.environ["MEGANORM_WORKER_TOKEN"] = token
        else:
            os.environ["MEGANORM_COORDINATOR"] = token
        os.set_inheritable(lock.fileno(), True)
        os.execv(command[0], command)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _read(path):
    return json.loads(path.read_text())


@contextmanager
def _gate(directory, *, wait=True):
    import fcntl

    with (directory / "submission.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


@contextmanager
def output_lock(root, *, fresh=False, wait=False):
    """Lock a writable file shared by coordinators, including on NFS."""
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / ".meganorm-slurm" / "current.json"
    if os.name == "posix":
        import fcntl

        legacy = root / ".meganorm-run.lock"
        if legacy.exists():
            handle = legacy.open("a+b")
        else:
            pointer.parent.mkdir(exist_ok=True)
            handle = (pointer.parent / "run.lock").open("a+b")
    else:
        handle = nullcontext()
    with handle:
        if os.name == "posix":
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as error:
                raise CoordinationError(f"Another pipeline is using {root}.") from error
        if (
            fresh
            and pointer.exists()
            and not json.loads(pointer.read_text())["complete"]
        ):
            raise RuntimeError(
                "Use Pipeline.rerun() to recover this SLURM run, or choose another output directory."
            )
        yield


def _dump(path, value):
    with path.open("xb") as stream:
        pickle.dump(value, stream, protocol=-1)


class _CheckpointUnpickler(Unpickler):
    """Resolve internal names recorded by earlier trusted local model runs."""

    def find_class(self, module, name):
        module = {
            "meganorm.API._metadata": "meganorm.API._datasets",
            "meganorm.API._adaptation": "meganorm.API._modeling",
            "meganorm.API._model_run": "meganorm.API._executors.modeling",
            "meganorm.API._detached": "meganorm.API._executors.extraction",
        }.get(module, module)
        return super().find_class(module, name)


def _load(path):
    with path.open("rb") as stream:
        return _CheckpointUnpickler(stream).load()


def _state(directory):
    return json.loads((directory / "state.json").read_text())


def _save(directory, state):
    _write_json(directory / "state.json", state)


def _receipt(output, responses, *, verify):
    receipt = json.loads((output / "complete.json").read_text())
    if receipt["responses"] != responses:
        raise ValueError("Unexpected response order or membership.")
    if verify and _digest(output / "results.pkl") != receipt["sha256"]:
        raise ValueError("Changed batch output.")
    return receipt


if __name__ == "__main__":
    launch(*sys.argv[1:6], sys.argv[6:])
