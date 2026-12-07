"""Local model inventory and explicit, resumable downloads for the Studio UI."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path, PureWindowsPath
import re
from urllib.parse import quote

import aiohttp

from scripts.download_audio_models import MODEL_SPECS
from scripts.download_models import DOWNLOADS
from studio_runtime.resource_locks import atomic_write_json

# Descriptions refer to Studio features; the download manifests own names, paths and sizes.
USES = {
    "edit": "Edits reference images to create poses and variations of the same character.",
    "edit_lora": "Reduces the number of steps needed to generate poses and variations with Qwen Edit.",
    "concept": "Generates sprites, icons and environments from a text description.",
    "concept_lora": "Speeds up text-to-image generation with Qwen Image.",
    "qwen_te": "Encodes prompts for Qwen image generation and editing.",
    "qwen_vae": "Decodes Qwen outputs into images and encodes reference images.",
    "birefnet": "Removes backgrounds from sprites and animation frames.",
    "flux_klein": "Generates image variations with FLUX.2 Klein.",
    "flux_tiny_encoder": "Encodes reference images for FLUX.2 Klein. Install both TAEF2 files for the tiny VAE option.",
    "flux_tiny_decoder": "Decodes FLUX.2 Klein latents into images. Install both TAEF2 files for the tiny VAE option.",
    "flux_te": "Encodes text prompts for FLUX.2 Klein.",
    "flux_vae": "Encodes and decodes images for FLUX.2 Klein.",
    "wan_hi": "Establishes motion in the first stage of Wan animation.",
    "wan_lo": "Refines frames in the second stage of Wan animation.",
    "wan_lora": "Accelerates the specified stage of Wan animation.",
    "wan_te": "Encodes motion descriptions for Wan.",
    "wan_vae": "Decodes Wan output into animation and VFX frames.",
    "wan_fun": "Guides Wan motion using a control video.",
    "qwen_depth_control": "Guides Qwen image composition using a depth map.",
    "h3_audio_vae": "Decodes synchronized stereo audio for MiniMax H3 videos.",
    "h3_video_vae": "Encodes and decodes MiniMax H3 video frames.",
    "h3_turbo_8step": "Speeds up MiniMax H3 video generation.",
    "h3_qwen3vl_nvfp4": "Encodes prompts and reference images for MiniMax H3.",
    "h3_fl2va_int8": "Generates synchronized video and audio for MiniMax H3 animations.",
}
AUDIO_USES = {
    "sfx": "Generates sound effects from text in Audio Studio.",
    "tts": "Synthesizes voices and character dialogue in Audio Studio.",
    "music": "Generates music and background loops in Audio Studio.",
}


class CatalogError(ValueError):
    pass


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_size(path):
    try:
        return path.stat().st_size if path.is_file() else 0
    except FileNotFoundError:
        return 0


def snapshot_files(info):
    revision = info["sha"]
    if not re.fullmatch(r"[a-fA-F0-9]{40,64}", revision):
        raise ValueError("Invalid model revision.")
    files = {}
    for entry in info["siblings"]:
        name, size = entry["rfilename"], entry["size"]
        if (PureWindowsPath(name).drive or "\\" in name or ":" in name or
                any(part in {"", ".", "..", ".cache", ".studio-installing"} or PureWindowsPath(part).is_reserved()
                    or part.endswith((" ", ".")) for part in name.split("/"))):
            raise ValueError("Invalid path in the remote catalog.")
        if not isinstance(size, int) or size < 0:
            raise ValueError("File size unavailable.")
        files[name] = size
    if not files:
        raise ValueError("The remote catalog is empty.")
    return {"revision": revision, "files": files}


class ModelLibrary:
    def __init__(self, models_dir, audio_dir):
        self.models_dir = Path(models_dir)
        self.audio_dir = Path(audio_dir)
        self.visual = {item["id"]: item for item in DOWNLOADS}
        self.audio = MODEL_SPECS
        self.manifests = {}
        self.metadata_locks = {key: asyncio.Lock() for key in MODEL_SPECS}
        self.jobs = {}
        self.tasks = {}
        self.transfer = asyncio.Lock()

    def manifest_path(self, key):
        return self.audio_dir / ".studio-manifests" / (key + ".json")

    def manifest(self, key):
        if key not in self.manifests:
            try:
                data = json.loads(self.manifest_path(key).read_text(encoding="utf-8"))
                self.manifests[key] = snapshot_files(data)
            except (OSError, ValueError, KeyError, TypeError):
                return None
        return self.manifests[key]

    def inventory(self):
        rows = []
        for key, item in self.visual.items():
            dest = self.models_dir / item["rel_dest"]
            expected = item["expected_bytes"]
            actual = file_size(dest)
            partial = file_size(dest.with_name(dest.name + ".studio-part"))
            status = "available" if actual == expected else "partial" if actual or partial else "missing"
            group = "Video" if key.startswith(("wan_", "h3_")) else "Images"
            usage_key = max((k for k in USES if key == k or key.startswith(k + "_")), key=len, default="")
            source = item.get("source") or item["url"].split("/resolve/")[0].split("/releases/download/")[0]
            rows.append(dict(id=key, source=source, name=item["name"], group=group,
                             game_asset_use=item.get("game_asset_use", "unreviewed"),
                             reviewed_license=item.get("reviewed_license"), usage=USES.get(usage_key, item["name"]),
                             expected=expected, local=actual + partial, status=status, path=str(dest)))
        for key, spec in self.audio.items():
            folder = self.audio_dir / spec["subdir"]
            manifest = self.manifest(key)
            local = sum(file_size(p) for p in folder.rglob("*") if ".cache" not in p.relative_to(folder).parts)
            expected = None
            status = "unverified" if local else "missing"
            if manifest:
                files = manifest["files"]
                expected = sum(files.values())
                complete = all((folder / p).is_file() and file_size(folder / p) == size for p, size in files.items())
                status = "available" if complete and not (folder / ".studio-installing").exists() else "partial" if local else "missing"
            rows.append(dict(id=key, name=spec["repo_id"].split("/")[-1], group="Audio",
                             source=f"https://huggingface.co/{spec['repo_id']}",
                             game_asset_use=spec.get("game_asset_use", "unreviewed"),
                             usage=AUDIO_USES[spec["target"]], license=spec["license_note"],
                             expected=expected, local=local, status=status, path=str(folder)))
        return rows

    def headers(self, url):
        token = os.environ.get("HF_TOKEN")
        return {"Authorization": f"Bearer {token}"} if token and url.startswith("https://huggingface.co/") else {}

    async def fetch_manifest(self, key, session):
        async with self.metadata_locks[key]:
            cached = self.manifest(key)
            if cached:
                return cached
            repo = MODEL_SPECS[key]["repo_id"]
            url = f"https://huggingface.co/api/models/{repo}?blobs=true"
            async with session.get(url, headers=self.headers(url), timeout=aiohttp.ClientTimeout(total=15)) as response:
                response.raise_for_status()
                info = await response.json()
            manifest = snapshot_files(info)
            self.manifest_path(key).parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.manifest_path(key), {"sha": info["sha"], "siblings": [
                {"rfilename": name, "size": size} for name, size in manifest["files"].items()
            ]})
            self.manifests[key] = manifest
            return manifest

    def can_check_size(self, key):
        return key in self.audio

    async def fetch_size(self, key, session):
        manifest = await self.fetch_manifest(key, session)
        return sum(manifest["files"].values())

    async def download_file(self, session, url, dest, expected, job, revision="", sha256=None):
        suffix = "." + revision if revision else ""
        part = dest.with_name(dest.name + suffix + ".studio-part")
        if part.is_symlink() or dest.is_symlink():
            raise ValueError("The destination is a symbolic link.")
        if dest.is_file() and file_size(dest) == expected and (not sha256 or await asyncio.to_thread(file_digest, dest) == sha256):
            job["bytes"] += expected
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        offset = file_size(part)
        headers = self.headers(url)
        if 0 < offset < expected:
            headers["Range"] = f"bytes={offset}-"
        async with session.get(url, headers=headers) as response:
            response.raise_for_status()
            if response.status == 206:
                if headers.get("Range") is None or response.headers.get("Content-Range") != f"bytes {offset}-{expected - 1}/{expected}":
                    raise ValueError("Invalid byte range for resumed download.")
            elif response.status == 200:
                offset = 0
            else:
                raise ValueError("Unexpected download response.")
            reusable = file_size(part) if not offset else 0
            if shutil.disk_usage(dest.parent).free + reusable < expected - offset:
                raise OSError(28, "Disk full")
            job["bytes"] += offset
            written = offset
            with part.open("ab" if offset else "wb") as stream:
                async for chunk in response.content.iter_chunked(512 * 1024):
                    if written + len(chunk) > expected:
                        raise ValueError("The file exceeds its expected size.")
                    await asyncio.to_thread(stream.write, chunk)
                    written += len(chunk)
                    job["bytes"] += len(chunk)
        if written != expected:
            raise ValueError("Download incomplete. Retry to resume.")
        if sha256 and await asyncio.to_thread(file_digest, part) != sha256:
            part.unlink()
            raise CatalogError("SHA-256 mismatch. The corrupt transfer was discarded. Retry the download.")
        part.replace(dest)

    def start(self, key):
        if key not in self.visual and key not in self.audio:
            raise KeyError(key)
        if key not in self.tasks:
            self.jobs[key] = {"phase": "queued", "bytes": 0, "total": None}
            self.tasks[key] = asyncio.create_task(self.run(key))

    async def run(self, key):
        job = self.jobs[key]
        try:
            async with self.transfer, self.session() as session:
                job["phase"] = "downloading"
                await self.transfer_model(key, session, job)
                job["phase"] = "complete"
        except (aiohttp.ClientError, OSError, ValueError, KeyError, TypeError) as exc:
            job.update(phase="error", error=self.error_message(exc))
        finally:
            self.tasks.pop(key, None)

    async def transfer_model(self, key, session, job):
        if key in self.visual:
            item = self.visual[key]
            job["total"] = item["expected_bytes"]
            await self.download_file(session, item["url"], self.models_dir / item["rel_dest"], job["total"], job)
        else:
            spec = MODEL_SPECS[key]
            manifest = await self.fetch_manifest(key, session)
            revision = manifest["revision"]
            folder = self.audio_dir / spec["subdir"]
            folder.mkdir(parents=True, exist_ok=True)
            marker = folder / ".studio-installing"
            marker.touch()
            job["total"] = sum(manifest["files"].values())
            for name, size in manifest["files"].items():
                dest = folder / name
                if not dest.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Destination outside the model directory.")
                url = f"https://huggingface.co/{spec['repo_id']}/resolve/{revision}/{quote(name)}"
                await self.download_file(session, url, dest, size, job, revision)
            marker.unlink(missing_ok=True)

    @staticmethod
    def session():
        return aiohttp.ClientSession(trust_env=True, timeout=aiohttp.ClientTimeout(total=None, sock_connect=15, sock_read=60))

    @staticmethod
    def error_message(exc):
        if isinstance(exc, CatalogError):
            return str(exc)
        if isinstance(exc, aiohttp.ClientResponseError):
            if exc.status in (401, 403):
                return "Access denied. Check the license terms, HF_TOKEN and network permissions."
            return f"The remote server returned HTTP {exc.status}."
        if isinstance(exc, OSError) and exc.errno == 28:
            return "Not enough disk space. Free up space and retry."
        if isinstance(exc, ValueError):
            return "Invalid metadata or download size."
        return "Operation failed. Check your connection, available disk space and permissions."

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
