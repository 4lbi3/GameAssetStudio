"""Install and verify a local audio snapshot from immutable publisher files."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def default_models_dir() -> Path:
    return Path(os.environ.get("AUDIO_MODELS_DIR", Path(__file__).resolve().parents[1] / "models" / "audio"))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary_path = Path(tmp.name)
        try:
            json.dump(payload, tmp)
            tmp.close()
            temporary_path.replace(path)
        finally:
            tmp.close()
            temporary_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class AudioSnapshot:
    repo: str
    revision: str
    subdir: str
    files: Mapping[str, tuple[int, str]]

    def _inventory(self, directory: Path) -> dict[str, list[int]]:
        inventory = {}
        for relative_path, (expected_size, _) in self.files.items():
            path = directory / relative_path
            if not path.is_file() or path.resolve() != directory.resolve() / relative_path:
                raise FileNotFoundError(f"Audio snapshot file missing or redirected: {path}")
            stats = path.stat()
            if stats.st_size != expected_size:
                raise FileNotFoundError(f"Audio snapshot file has an invalid size: {path}")
            inventory[relative_path] = [stats.st_size, stats.st_mtime_ns, stats.st_ctime_ns]

        files = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        if extra := files.difference(self.files):
            raise FileNotFoundError(f"Audio snapshot contains unexpected files: {', '.join(sorted(extra))}")
        return inventory

    def verify(self, directory: Path) -> dict[str, list[int]]:
        inventory = self._inventory(directory)
        for relative_path, (_, expected_hash) in self.files.items():
            path = directory / relative_path
            if sha256(path) != expected_hash:
                raise FileNotFoundError(f"Audio snapshot file failed SHA-256 verification: {path}")
        if self._inventory(directory) != inventory:
            raise OSError("Audio snapshot changed during verification.")
        return inventory

    def installed(self, directory: Path) -> bool:
        # Status compares file metadata. Loading always rehashes the bytes.
        try:
            receipt = json.loads(directory.with_suffix(".verified.json").read_text(encoding="utf-8"))
            return receipt == {"revision": self.revision, "files": self._inventory(directory)}
        except (OSError, ValueError):
            return False

    def install(self, directory: Path, *, download: bool = False) -> None:
        if download:
            self._download(directory)
        files = self.verify(directory)
        atomic_write_json(directory.with_suffix(".verified.json"), {"revision": self.revision, "files": files})

    def _download(self, directory: Path) -> None:
        for relative_path, (expected_size, expected_hash) in self.files.items():
            path = directory / relative_path
            if path.resolve() != directory.resolve() / relative_path:
                raise OSError(f"Refusing to overwrite redirected snapshot file: {path}")
            if path.is_file() and path.stat().st_size == expected_size and sha256(path) == expected_hash:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{relative_path}"
            print(f"Downloading {relative_path} ({expected_size:,} bytes)", flush=True)
            with NamedTemporaryFile(dir=directory.parent, prefix="audio-snapshot-", suffix=".part", delete=False) as tmp:
                temporary_path = Path(tmp.name)
                try:
                    with urlopen(url, timeout=60) as response:
                        shutil.copyfileobj(response, tmp, length=1024 * 1024)
                    tmp.close()
                    if temporary_path.stat().st_size != expected_size or sha256(temporary_path) != expected_hash:
                        raise OSError(f"Download failed size or SHA-256 verification: {relative_path}")
                    temporary_path.replace(path)
                finally:
                    tmp.close()
                    temporary_path.unlink(missing_ok=True)
