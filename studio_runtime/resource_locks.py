"""Thread-safe keyed re-entrant locks and collision-free atomic file helpers."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
from typing import Any, Iterator
import uuid

_REGISTRY_LOCK = threading.Lock()
_KEYED_LOCKS: dict[str, threading.RLock] = {}


def get_resource_lock(key: str) -> threading.RLock:
    """Return a deterministic re-entrant lock for the given logical resource key."""
    norm = str(key or "__default__").strip() or "__default__"
    with _REGISTRY_LOCK:
        lock = _KEYED_LOCKS.get(norm)
        if lock is None:
            lock = threading.RLock()
            _KEYED_LOCKS[norm] = lock
        return lock


@contextmanager
def resource_lock(key: str) -> Iterator[threading.RLock]:
    """Acquire and release the keyed re-entrant lock around shared resource I/O."""
    lock = get_resource_lock(key)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


def unique_tmp_path(path: Path, suffix: str = ".tmp") -> Path:
    """Generate a collision-free sibling temp path (PID + TID + random hex + suffix)."""
    tag = f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    clean_suf = suffix if suffix.startswith(".") else f".{suffix}"
    return path.with_name(f"{path.name}{tag}{clean_suf}")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to a unique sibling temp file with fsync and atomically replace path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path, ".tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write text atomically via unique sibling temp file + fsync + os.replace."""
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    """Serialize JSON atomically via unique sibling temp file + fsync + os.replace."""
    atomic_write_text(path, json.dumps(data, indent=indent), encoding="utf-8")


def atomic_save_png(im: Any, path: Path, **save_kwargs: Any) -> None:
    """Save a PIL image as PNG via a unique sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path, ".tmp.png")
    try:
        im.save(tmp, "PNG", **save_kwargs)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
