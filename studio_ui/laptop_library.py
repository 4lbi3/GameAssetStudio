"""Install only the selected laptop files from their recorded publishers."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
from urllib.parse import quote

import aiohttp

from studio_runtime.laptop_models import FILES
from studio_runtime.resource_locks import atomic_write_json
from studio_ui.model_library import ModelLibrary, CatalogError, file_digest, file_size


def reviewed_file(spec, info):
    """Check the exact publisher, release terms and single-file LFS identity."""
    if not isinstance(info, dict) or not isinstance(info.get("cardData"), dict) or not isinstance(info.get("siblings"), list):
        raise CatalogError("Missing publisher license or file metadata. Download blocked.")
    card = info["cardData"]
    if (str(info.get("id")).lower() != spec["repo"].lower() or info.get("gated") or
            card.get("license") != "apache-2.0"):
        raise CatalogError("Publisher or license conditions differ from the reviewed Apache-2.0 model. Download blocked.")
    if "parent" in spec:
        parent = card.get("base_model")
        if parent not in (spec["parent"], [spec["parent"]]):
            raise CatalogError("The quantizer has not identified the reviewed base model. Download blocked.")
    revision = str(info.get("sha", ""))
    matches = [f for f in info["siblings"]
               if isinstance(f, dict) and isinstance(f.get("rfilename"), str) and
               PurePosixPath(f["rfilename"]).name.casefold() == spec["filename"].casefold()]
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or len(matches) != 1:
        raise CatalogError("The reviewed filename or immutable revision is unavailable. Download blocked.")
    entry = matches[0]
    name = entry["rfilename"]
    size = entry.get("size")
    lfs = entry.get("lfs")
    if not isinstance(lfs, dict):
        raise CatalogError("Missing publisher LFS record. Download blocked.")
    if (any(p in {"", ".", ".."} for p in name.split("/")) or "\\" in name or
            type(size) is not int or size <= 0 or size != lfs.get("size") or
            not re.fullmatch(r"[a-f0-9]{64}", str(lfs.get("sha256", "")))):
        raise CatalogError("The publisher did not provide a valid LFS size and SHA-256. Download blocked.")
    return dict(expected_bytes=size, sha256=lfs["sha256"], revision=revision,
                url=f"https://huggingface.co/{spec['repo']}/resolve/{revision}/{quote(name)}")


# SHA-256 of whitespace-normalized SPDX Apache-2.0 text, with and without
# the application appendix, plus the reviewed Qwen copyright example.
APACHE_TEXT = {
    "948703bcf1cb4a2dafd21676dd01e40a58fe21bd9b425c000b9070eccb441092",
    "95cef6332b35354c12f9d666ab9ff47002e6f7ef937924896882b2e0cdb7a0d6",
    "1129f2a95a666b62e6af2157bb4fea593d5dedf77d21a354e48f431ba75cec97",
}


async def check_release_notices(session, spec, info, headers):
    for entry in info["siblings"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("rfilename"), str):
            raise CatalogError("Incomplete release listing. Retry before downloading.")
        path = entry["rfilename"]
        if "/" in path or not path.casefold().startswith(("license", "licence", "copying")):
            continue
        if (not re.fullmatch(r"[a-z0-9._-]+", path, re.I) or
                type(entry.get("size")) is not int or not 0 < entry["size"] <= 131072):
            raise CatalogError("Unexpected release license file. Manual review required.")
        url = f"https://huggingface.co/{spec['repo']}/resolve/{info['sha']}/{quote(path)}"
        async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=20)) as response:
            response.raise_for_status()
            try:
                raw = await response.content.readexactly(entry["size"])
            except EOFError as exc:
                raise CatalogError("Incomplete license notice. Retry before downloading.") from exc
            if await response.content.read(1):
                raise CatalogError("Unexpected release license length. Manual review required.")
        normalized = " ".join(raw.decode("utf-8-sig").casefold().replace("https://", "http://").split())
        if hashlib.sha256(normalized.encode()).hexdigest() not in APACHE_TEXT:
            raise CatalogError("The release includes additional or unrecognized legal text. Download blocked pending review.")


class LaptopLibrary(ModelLibrary):
    def __init__(self, models_dir, audio_dir):
        super().__init__(models_dir, audio_dir)
        self.visual = FILES
        self.audio = {}
        self.state_dir = self.models_dir / ".studio-laptop"

    @contextmanager
    def install_lock(self, key):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / (key + ".lock")).open("a+b") as lock:
            try:
                if os.name == "nt":
                    import msvcrt
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise CatalogError("This file is being checked or installed. Retry when that operation finishes.") from exc
            yield

    def state(self, key):
        try:
            with (self.state_dir / (key + ".json")).open(encoding="utf-8") as stream:
                value = json.load(stream)
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def record(self, key, state):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.state_dir / (key + ".json"), state)

    def can_check_size(self, key):
        return key in FILES and "repo" in FILES[key]

    def inventory(self):
        rows = []
        for key, spec in FILES.items():
            dest = self.models_dir / spec["rel_dest"]
            state = self.state(key)
            source = spec.get("source") or f"https://huggingface.co/{spec['repo']}"
            identity = spec
            if "repo" in spec and "metadata" in state:
                try:
                    identity = reviewed_file(spec, state["metadata"])
                    source += "/tree/" + identity["revision"]
                except (KeyError, ValueError, TypeError):
                    pass
            expected = identity.get("expected_bytes")
            digest = identity.get("sha256")
            actual = file_size(dest)
            revision = identity.get("revision", "")
            suffix = ("." + revision if revision else "") + ".studio-part"
            partial = file_size(dest.with_name(dest.name + suffix))
            try:
                verified = (actual == expected and state.get("verified") == [digest, dest.stat().st_mtime_ns])
            except FileNotFoundError:
                verified = False
            status = "available" if verified else "unverified" if actual else "partial" if partial else "missing"
            rows.append(dict(id=key, name=spec["name"], group="Images", usage=spec["usage"],
                             path=str(dest), status=status, expected=expected, local=actual + partial,
                             estimate=spec.get("estimated_bytes"), source=source, terms=spec["terms"],
                             game_asset_use="compatible" if digest else "unreviewed",
                             license=spec["license"] if digest else "Apache-2.0 expected. Check size to verify the publisher’s current release metadata."))
        return rows

    def unverified_for_inference(self, keys):
        """Rehash selected weights before inference rather than trusting file timestamps."""
        missing = []
        for key in sorted(keys):
            spec = FILES[key]
            path = self.models_dir / spec["rel_dest"]
            state = self.state(key)
            try:
                identity = reviewed_file(spec, state.get("metadata")) if "repo" in spec else spec
                before = path.stat()
                if (before.st_size != identity["expected_bytes"] or
                        state.get("verified") != [identity["sha256"], before.st_mtime_ns] or
                        file_digest(path) != identity["sha256"]):
                    missing.append(spec["name"])
                    continue
                after = path.stat()
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    missing.append(spec["name"])
            except (OSError, ValueError):
                missing.append(spec["name"])
        return missing

    async def resolve(self, key, session):
        spec = FILES[key]
        if "repo" not in spec:
            return spec
        state = self.state(key)
        if "metadata" in state:
            return reviewed_file(spec, state["metadata"])
        url = f"https://huggingface.co/api/models/{spec['repo']}?blobs=true"
        async with session.get(url, headers=self.headers(url), timeout=aiohttp.ClientTimeout(total=20)) as response:
            response.raise_for_status()
            info = await response.json()
        identity = reviewed_file(spec, info)
        await check_release_notices(session, spec, info, self.headers(url))
        self.record(key, {"metadata": {k: info[k] for k in ("id", "sha", "cardData", "siblings", "gated") if k in info}})
        return identity

    async def fetch_size(self, key, session):
        with self.install_lock(key):
            return (await self.resolve(key, session))["expected_bytes"]

    async def transfer_model(self, key, session, job):
        with self.install_lock(key):
            identity = await self.resolve(key, session)
            job["total"] = identity["expected_bytes"]
            dest = self.models_dir / FILES[key]["rel_dest"]
            if not dest.resolve().is_relative_to(self.models_dir.resolve()):
                raise CatalogError("Destination outside the model directory.")
            await self.download_file(session, identity["url"], dest, job["total"], job,
                                     identity.get("revision", ""), identity["sha256"])
            state = self.state(key)
            state["verified"] = [identity["sha256"], dest.stat().st_mtime_ns]
            self.record(key, state)
