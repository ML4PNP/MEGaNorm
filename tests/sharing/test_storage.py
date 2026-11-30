"""Local state rejects devices and bounds actual reads, not only declared size."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from meganorm.sharing._storage import read_state
from meganorm.sharing.errors import IntegrityError


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX pipe check")
def test_receipt_pipe_is_rejected_without_blocking(tmp_path):
    pipe = tmp_path / "receipt.json"
    os.mkfifo(pipe)
    script = """
import sys
from pathlib import Path
from meganorm.sharing._storage import read_state
from meganorm.sharing.errors import IntegrityError
try:
    read_state(Path(sys.argv[1]))
except IntegrityError:
    sys.exit(0)
raise AssertionError('Special file accepted')
"""
    subprocess.run([sys.executable, "-c", script, str(pipe)], check=True, timeout=10)


def test_actual_state_read_is_bounded_if_stat_understates_size(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    path.write_text('{"value":"' + "a" * (64 * 1024) + '"}')
    original = os.fstat

    def fake(fd):
        result = original(fd)
        values = list(result)
        values[6] = 1
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", fake)
    original_stat = Path.stat

    def fake_path_stat(value, *args, **kwargs):
        result = original_stat(value, *args, **kwargs)
        if value == path:
            values = list(result)
            values[6] = 1
            return os.stat_result(values)
        return result

    monkeypatch.setattr(Path, "stat", fake_path_stat)
    with pytest.raises(IntegrityError):
        read_state(path)


def test_atomic_write_failure_does_not_retain_private_exception_context(
    tmp_path, monkeypatch
):
    from meganorm.sharing._storage import write_state

    def fail(*args, **kwargs):
        raise OSError("PRIVATE_STORAGE_PATH")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(IntegrityError) as caught:
        write_state(tmp_path / "receipt.json", {"schema_version": 1})
    assert "PRIVATE_STORAGE_PATH" not in str(caught.value)
    assert caught.value.__context__ is None
    assert list(tmp_path.iterdir()) == []


def test_directory_failure_does_not_retain_private_exception_context(
    tmp_path, monkeypatch
):
    from meganorm.sharing._storage import private_root

    def fail(*args, **kwargs):
        raise OSError("PRIVATE_STORAGE_PATH")

    monkeypatch.setattr(Path, "mkdir", fail)
    with pytest.raises(IntegrityError) as caught:
        private_root(tmp_path / "state")
    assert "PRIVATE_STORAGE_PATH" not in str(caught.value)
    assert caught.value.__context__ is None


def test_lock_contention_does_not_retain_private_exception_context(tmp_path):
    from filelock import FileLock
    from meganorm.sharing._storage import locked
    from meganorm.sharing.errors import IncompletePublicationError

    with FileLock(tmp_path / "state.lock"):
        with pytest.raises(IncompletePublicationError) as caught:
            with locked(tmp_path, "state"):
                raise AssertionError("Lock unexpectedly acquired")
    assert str(tmp_path) not in str(caught.value)
    assert caught.value.__context__ is None
