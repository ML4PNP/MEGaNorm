"""Bounded reads, safe errors, atomic state and locks for sharing operations."""

import hashlib
import json
import os
import stat
import tempfile
import zipfile
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from .errors import IncompletePublicationError, IntegrityError, SharingError


def _clean_errors(operation):
    """Discard private OS context attached by generator context managers."""

    @wraps(operation)
    def wrapped(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except SharingError as exc:
            error = type(exc)(str(exc))
        raise error from None

    return wrapped


def key(*values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


@_clean_errors
def private_root(path):
    with sanitized():
        root = Path(path).expanduser().absolute()
        if any(p.is_symlink() for p in (root, *root.parents)):
            raise IntegrityError(
                "Sharing state directories must not traverse symbolic links."
            )
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not root.is_dir():
            raise IntegrityError("Sharing state path is not a directory.")
        return root


@_clean_errors
def read_state(path):
    # Nonblocking open and fstat check the actual handle before any read. A FIFO,
    # device, symlink or growing file must not block or defeat the byte budget.
    try:
        if path.is_symlink():
            raise IntegrityError("Sharing state must not be a symbolic link.")
        try:
            fd = os.open(
                path,
                os.O_RDONLY
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024:
                raise IntegrityError("Sharing state must be a bounded regular file.")
            data = stream.read(64 * 1024 + 1)
        if len(data) > 64 * 1024:
            raise IntegrityError("Sharing state exceeds its size limit.")
        return json.loads(
            data, object_pairs_hook=pairs, parse_constant=lambda _: invalid()
        )
    except IntegrityError:
        raise
    except (OSError, ValueError, TypeError):
        pass
    raise IntegrityError("Sharing state could not be safely read.") from None


@_clean_errors
def write_state(path, document):
    with sanitized():
        if path.is_symlink():
            raise IntegrityError("Sharing state must not be a symbolic link.")
        data = json.dumps(
            document, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        if len(data) > 64 * 1024:
            raise IntegrityError("Sharing state exceeds its size limit.")
        fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            if os.name == "posix":
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            Path(temporary).unlink(missing_ok=True)


@contextmanager
def locked(root, name):
    try:
        from filelock import FileLock, Timeout
    except ImportError:
        raise ImportError(
            "Install meganorm[sharing] for publication and cache locking."
        ) from None
    target = root / (name + ".lock")
    if target.is_symlink():
        raise IntegrityError("Sharing lock must not be a symbolic link.")
    try:
        lock = FileLock(target, timeout=0)
        lock.acquire()
    except Timeout:
        busy = True
    else:
        busy = False
    if busy:
        raise IncompletePublicationError(
            "Another process is using this model state; retry after it finishes."
        ) from None
    try:
        yield
    finally:
        lock.release()


def invalid():
    raise IntegrityError("Bundle inventory, bytes, or resource limits are invalid.")


@contextmanager
def sanitized():
    """Do not expose input-bearing parser/backend exceptions or chained context."""
    try:
        yield
    except SharingError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
        RecursionError,
        OverflowError,
        EOFError,
        zipfile.BadZipFile,
    ):
        pass
    else:
        return
    raise IntegrityError(
        "Bundle could not be safely exported, validated, or loaded."
    ) from None


def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            invalid()
        result[key] = value
    return result


def read_json(path, limit):
    if path.stat().st_size > limit:
        invalid()
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=pairs,
        parse_constant=lambda _: invalid(),
    )


def copy_stream(src, dst, limit):
    """Copy and hash bounded chunks, including a one-byte overflow probe."""
    digest = hashlib.sha256()
    size = 0
    while chunk := src.read(min(1024**2, limit - size + 1)):
        size += len(chunk)
        if size > limit:
            invalid()
        digest.update(chunk)
        dst.write(chunk)
    return size, digest.hexdigest()
