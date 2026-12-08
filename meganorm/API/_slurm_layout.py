"""Filesystem identities shared by detached submitters, coordinators and workers."""

import hashlib
import json
import os
import sys
import re
from pathlib import Path
from urllib.parse import quote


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


if __name__ == "__main__":
    launch(*sys.argv[1:6], sys.argv[6:])
