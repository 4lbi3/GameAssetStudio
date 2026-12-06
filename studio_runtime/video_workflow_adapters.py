"""Pluggable Local ComfyUI Video Workflow & MiniMax H3 (Video + Synced Audio) Adapter.

Supports:
- `wan2.2`          : Built-in Two-Phase High->Low Wan 2.2 14B pipeline (default).
- `minimax_h3`      : MiniMax H3 Image-to-Video / First-Last-Frame-to-Video + synchronized stereo audio.
- `ltx_video`       : LTX-Video single-pass lightweight local I2V preset.
- `custom_workflow` : Bring-Your-Own ComfyUI API workflow JSON (`Export (API)`) with zero-edit smart node
                      binding, explicit `{{TOKEN}}` substitution, universal MP4/PNG frame extraction, and
                      automatic synchronized audio attachment to Studio's Animation Timeline & Godot/Unity packs.
"""

from __future__ import annotations

import copy
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

try:
    from studio_runtime import animation_timeline, audio_kit, audio_post, resource_locks
except ImportError:
    import animation_timeline  # type: ignore[no-redef]
    import audio_kit  # type: ignore[no-redef]
    import audio_post  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]

STUDIO_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_WORKFLOWS_DIR = STUDIO_ROOT / "workflows" / "video"

VALID_VIDEO_BACKENDS: tuple[str, ...] = (
    "wan2.2",
    "minimax_h3",
    "ltx_video",
    "custom_workflow",
)

BACKEND_ALIASES: dict[str, str] = {
    "": "wan2.2",
    "wan": "wan2.2",
    "wan2.2": "wan2.2",
    "wan22": "wan2.2",
    "wan_2_2": "wan2.2",
    "h3": "minimax_h3",
    "minimax": "minimax_h3",
    "minimax_h3": "minimax_h3",
    "minimax-h3": "minimax_h3",
    "hailuo_h3": "minimax_h3",
    "ltx": "ltx_video",
    "ltx2": "ltx_video",
    "ltx_video": "ltx_video",
    "ltx-video": "ltx_video",
    "custom": "custom_workflow",
    "custom_workflow": "custom_workflow",
    "custom-workflow": "custom_workflow",
    "workflow_json": "custom_workflow",
}

SAFE_WORKFLOW_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
TOKEN_EXACT_RE = re.compile(r"^\{\{\s*([A-Z0-9_]+)\s*\}\}$")
TOKEN_INLINE_RE = re.compile(r"\{\{\s*([A-Z0-9_]+)\s*\}\}")

SAMPLER_CLASSES = {
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
    "BasicGuider",
    "CFGGuider",
    "DualCFGGuider",
}

TEXT_PROMPT_CLASSES = {
    "CLIPTextEncode",
    "CLIPTextEncodeSDXL",
    "CLIPTextEncodeFlux",
    "CLIPTextEncodeHunyuanDiT",
    "WanVideoTextEncode",
    "T5TextEncode",
    "Text Multiline",
    "PrimitiveStringMultiline",
}

OMNI_CONDITIONING_CLASSES = {
    "MiniMaxH3FirstLastFrameToVideo",
    "MiniMaxH3ImageToVideo",
    "MiniMaxH3ReferenceToVideo",
}

SAVER_CLASSES = {
    "SaveImage",
    "SaveAnimatedWEBP",
    "SaveAnimatedPNG",
    "SaveVideo",
    "SaveWEBM",
    "VHS_VideoCombine",
    "SaveAudio",
    "SaveAudioMP3",
    "SaveAudioOpus",
    "VHS_SaveAudio",
}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def normalize_video_backend(raw: str | None) -> str:
    cleaned = str(raw or "").strip().lower()
    if cleaned in BACKEND_ALIASES:
        return BACKEND_ALIASES[cleaned]
    raise ValueError(
        f"Unsupported video_backend {raw!r}; expected one of {VALID_VIDEO_BACKENDS} "
        f"(aliases: h3, minimax_h3, ltx_video, custom_workflow, wan2.2)."
    )


def custom_workflows_root(output_root: Path | None = None) -> Path:
    base = Path(output_root).resolve() if output_root is not None else (STUDIO_ROOT / "output").resolve()
    return (base / "_video_workflows").resolve()


def validate_workflow_id(raw: str) -> str:
    val = str(raw or "").strip()
    if val.lower().endswith(".json"):
        val = val[:-5]
    if not val or val in (".", "..") or ".." in val or "/" in val or "\\" in val or not SAFE_WORKFLOW_ID_RE.match(val):
        raise ValueError(f"Invalid video workflow ID: {raw!r}")
    return val


def snap_minimax_h3_frames(
    requested_frames: int,
    *,
    target_frames: int = 16,
    fps: float = 12.0,
) -> int:
    """Snap frame count to MiniMax H3's native 24fps `17k + 5` temporal grid (22, 39, 56, 73, 90, 107, 124...)."""
    req = max(5, int(requested_frames or 25))
    if req >= 22 and (req - 5) % 17 == 0:
        return min(158, req)
    # Match real-time clip duration of target sprite sheet at 24fps so synced audio lines up naturally
    anim_dur_s = max(0.75, float(max(4, int(target_frames))) / max(4.0, float(fps)))
    desired_24fps = int(round(anim_dur_s * 24.0))
    effective = req if req not in (17, 21, 25) else max(22, desired_24fps)
    k = max(1, int(round((effective - 5) / 17.0)))
    return min(158, 17 * k + 5)


def snap_ltx_frames(requested_frames: int, *, target_frames: int = 16) -> int:
    """Snap frame count to LTX-Video's `8k + 1` latent grid (9, 17, 25, 33, 41, 49...)."""
    req = max(9, int(requested_frames or 25), int(target_frames or 16))
    k = max(1, int(math.ceil((req - 1) / 8.0)))
    return min(97, 8 * k + 1)


def _round_multiple(val: int, mult: int = 32, minimum: int = 256, maximum: int = 1536) -> int:
    snapped = int(round(max(minimum, min(maximum, int(val))) / float(mult))) * mult
    return max(minimum, min(maximum, snapped))


def _http_get_json(url: str, timeout: float = 6.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _extract_combo_choices(object_info: dict[str, Any], node_class: str, field_name: str) -> list[str]:
    node = object_info.get(node_class)
    if not isinstance(node, dict):
        return []
    inp = node.get("input") or {}
    for section in ("required", "optional"):
        sec = inp.get(section)
        if isinstance(sec, dict) and field_name in sec:
            spec = sec[field_name]
            if isinstance(spec, (list, tuple)) and spec and isinstance(spec[0], list):
                return [str(x) for x in spec[0]]
    return []


def _pick_matching_model(candidates: list[str], patterns: tuple[str, ...], fallback: str) -> tuple[str, bool]:
    lowered = [(c, c.lower()) for c in candidates]
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for orig, low in lowered:
            if rx.search(low):
                return orig, True
    return fallback, False


def probe_comfy_video_capabilities(
    base_url: str = "http://127.0.0.1:8188",
    *,
    object_info_override: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Inspect ComfyUI `/object_info` for MiniMax H3, LTX-Video, Wan 2.2, and audio/video saver support."""
    obj_info: dict[str, Any] = {}
    reachable = False
    if object_info_override is not None:
        obj_info = object_info_override
        reachable = True
    else:
        try:
            obj_info = _http_get_json(f"{str(base_url).rstrip('/')}/object_info", timeout=timeout)
            reachable = isinstance(obj_info, dict) and len(obj_info) > 0
        except Exception:
            obj_info = {}

    node_names = set(obj_info.keys()) if isinstance(obj_info, dict) else set()
    unets = _extract_combo_choices(obj_info, "UNETLoader", "unet_name")
    gguf_unets = _extract_combo_choices(obj_info, "UnetLoaderGGUF", "unet_name")
    ckpts = _extract_combo_choices(obj_info, "CheckpointLoaderSimple", "ckpt_name")
    clips = _extract_combo_choices(obj_info, "CLIPLoader", "clip_name")
    clip_types = _extract_combo_choices(obj_info, "CLIPLoader", "type")
    vaes = _extract_combo_choices(obj_info, "VAELoader", "vae_name")

    all_diff = [*unets, *gguf_unets, *ckpts]
    h3_unet, has_h3_unet = _pick_matching_model(
        all_diff,
        (
            r"minimax.*h3.*fl2va",
            r"minimax.*h3.*i2v",
            r"minimax.*h3.*ref2va",
            r"minimax.*h3",
        ),
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    )
    h3_clip, has_h3_clip = _pick_matching_model(
        clips,
        (
            r"qwen3vl.*minimax.*h3",
            r"qwen3.*minimax.*h3",
            r"minimax.*h3",
            r"qwen3vl",
        ),
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    )
    h3_vid_vae, has_h3_vid_vae = _pick_matching_model(
        vaes,
        (
            r"minimax.*h3.*video.*vae",
            r"minimax.*h3.*image.*vae",
            r"minimax.*h3.*vae",
        ),
        "minimax_h3_video_vae_fp16.safetensors",
    )
    h3_aud_vae, has_h3_aud_vae = _pick_matching_model(
        vaes,
        (
            r"minimax.*h3.*audio.*vae",
            r"minimax.*audio.*vae",
            r"audio.*vae",
        ),
        "minimax_h3_audio_vae_fp32.safetensors",
    )
    ltx_ckpt, has_ltx_ckpt = _pick_matching_model(
        all_diff,
        (r"ltxv", r"ltx[-_]?video", r"ltx[-_]?2"),
        "ltx-video-2b-v0.9.5.safetensors",
    )
    ltx_clip, _ = _pick_matching_model(
        clips,
        (r"t5xxl.*fp8", r"t5xxl", r"umt5_xxl"),
        "t5xxl_fp8_e4m3fn_scaled.safetensors",
    )
    wan_hi, has_wan = _pick_matching_model(
        all_diff,
        (r"wan2\.2_i2v.*high_noise",),
        "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    )

    h3_cond_node = next(
        (
            n
            for n in (
                "MiniMaxH3FirstLastFrameToVideo",
                "MiniMaxH3ImageToVideo",
                "MiniMaxH3ReferenceToVideo",
            )
            if n in node_names
        ),
        None,
    )
    audio_decode_node = next(
        (n for n in ("MiniMaxH3AudioDecode", "VAEDecodeAudio", "LTXVAudioVAEDecode") if n in node_names),
        None,
    )
    audio_save_node = next(
        (n for n in ("SaveAudio", "VHS_SaveAudio", "SaveAudioMP3", "SaveAudioOpus") if n in node_names),
        None,
    )
    video_save_node = next(
        (n for n in ("VHS_VideoCombine", "SaveVideo", "SaveWEBM") if n in node_names),
        None,
    )

    has_minimax_clip_type = ("minimax" in [c.lower() for c in clip_types]) if clip_types else bool(h3_cond_node)

    return {
        "comfy_reachable": reachable,
        "wan2_2_ready": bool(has_wan and "WanImageToVideo" in node_names),
        "minimax_h3_ready": bool(has_h3_unet and (h3_cond_node is not None or has_minimax_clip_type)),
        "minimax_h3_audio_ready": bool((audio_decode_node or h3_cond_node) and (audio_save_node or video_save_node)),
        "ltx_video_ready": bool(has_ltx_ckpt and "LTXVImgToVideo" in node_names),
        "detected_nodes": {
            "h3_conditioning": h3_cond_node,
            "h3_sigma_shift": "MiniMaxH3SigmaShift" if "MiniMaxH3SigmaShift" in node_names else None,
            "audio_decode": audio_decode_node,
            "audio_save": audio_save_node,
            "video_save": video_save_node,
            "gguf_loader": "UnetLoaderGGUF" if "UnetLoaderGGUF" in node_names else None,
        },
        "resolved_models": {
            "minimax_h3_unet": h3_unet,
            "minimax_h3_clip": h3_clip,
            "minimax_h3_video_vae": h3_vid_vae,
            "minimax_h3_audio_vae": h3_aud_vae,
            "has_h3_unet": has_h3_unet,
            "has_h3_clip": has_h3_clip,
            "has_h3_video_vae": has_h3_vid_vae,
            "has_h3_audio_vae": has_h3_aud_vae,
            "ltx_checkpoint": ltx_ckpt,
            "ltx_clip": ltx_clip,
            "wan_high_unet": wan_hi,
        },
    }


# ---------------------------------------------------------------------------
# Custom ComfyUI API Workflow Validation, Registry & Smart Binding
# ---------------------------------------------------------------------------

def validate_comfy_api_graph(raw_graph: Any) -> dict[str, dict[str, Any]]:
    """Validate and normalize a ComfyUI API-format graph (`{node_id: {class_type, inputs}}`)."""
    if not isinstance(raw_graph, dict) or not raw_graph:
        raise ValueError("Workflow JSON must be a non-empty JSON object.")

    # Unwrap `{ "prompt": { ... } }` or `{ "workflow": { ... } }` envelopes if saved by a wrapper
    candidate = raw_graph
    if "prompt" in raw_graph and isinstance(raw_graph["prompt"], dict) and "class_type" not in raw_graph:
        candidate = raw_graph["prompt"]
    elif "api_prompt" in raw_graph and isinstance(raw_graph["api_prompt"], dict):
        candidate = raw_graph["api_prompt"]

    if "nodes" in candidate and isinstance(candidate.get("nodes"), list) and "links" in candidate:
        raise ValueError(
            "Uploaded JSON is a ComfyUI UI-canvas workflow (`nodes`/`links` array) rather than API format. "
            "In ComfyUI, enable Dev Mode Options (or click Workflow -> Export (API)) and upload the API JSON."
        )

    clean: dict[str, dict[str, Any]] = {}
    has_output_saver = False
    for nid, node in candidate.items():
        if str(nid).startswith("_"):
            continue
        if not isinstance(node, dict) or not node.get("class_type"):
            raise ValueError(f"Workflow node {nid!r} is missing 'class_type' (expected ComfyUI Export (API) JSON).")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            raise ValueError(f"Workflow node {nid!r} ({node.get('class_type')}) has invalid 'inputs' object.")
        ctype = str(node["class_type"])
        if ctype in SAVER_CLASSES or "Save" in ctype or "VideoCombine" in ctype or "PreviewImage" in ctype:
            has_output_saver = True
        clean[str(nid)] = copy.deepcopy(node)

    if not clean:
        raise ValueError("Workflow JSON contains no executable ComfyUI API nodes.")
    if not has_output_saver:
        raise ValueError(
            "Workflow JSON has no output saver node (expected SaveImage, VHS_VideoCombine, SaveVideo, or SaveAudio)."
        )
    return clean


def _node_title(node: dict[str, Any]) -> str:
    meta = node.get("_meta")
    if isinstance(meta, dict) and meta.get("title"):
        return str(meta["title"]).strip().lower()
    return ""


def _trace_conditioning_roles(graph: dict[str, dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Trace `positive` and `negative` sampler/guider links upstream so we never swap pos/neg prompt nodes."""
    pos_roots: set[str] = set()
    neg_roots: set[str] = set()

    def _walk_upstream(link_val: Any, bucket: set[str], depth: int = 0) -> None:
        if depth > 8 or not isinstance(link_val, list) or len(link_val) < 1:
            return
        src_id = str(link_val[0])
        if src_id in bucket or src_id not in graph:
            return
        bucket.add(src_id)
        src_inputs = graph[src_id].get("inputs") or {}
        for k in ("conditioning", "conditioning_1", "conditioning_to", "positive", "cond"):
            if k in src_inputs:
                _walk_upstream(src_inputs[k], bucket, depth + 1)

    for node in graph.values():
        ctype = str(node.get("class_type") or "")
        inps = node.get("inputs") or {}
        if ctype in SAMPLER_CLASSES or "Sampler" in ctype or "Guider" in ctype or "ImgToVideo" in ctype:
            if "positive" in inps:
                _walk_upstream(inps["positive"], pos_roots)
            if "cond" in inps and "positive" not in inps:
                _walk_upstream(inps["cond"], pos_roots)
            if "negative" in inps:
                _walk_upstream(inps["negative"], neg_roots)
            if "uncond" in inps:
                _walk_upstream(inps["uncond"], neg_roots)
    return pos_roots, neg_roots


def _apply_token_map(obj: Any, tokens: dict[str, Any], used_tokens: set[str]) -> Any:
    if isinstance(obj, str):
        exact = TOKEN_EXACT_RE.match(obj)
        if exact and exact.group(1) in tokens:
            key = exact.group(1)
            used_tokens.add(key)
            return tokens[key]

        def _repl(m: re.Match[str]) -> str:
            key = m.group(1)
            if key in tokens:
                used_tokens.add(key)
                return str(tokens[key])
            return m.group(0)

        return TOKEN_INLINE_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [_apply_token_map(x, tokens, used_tokens) for x in obj]
    if isinstance(obj, dict):
        return {k: _apply_token_map(v, tokens, used_tokens) for k, v in obj.items()}
    return obj


def inspect_workflow_bindings(
    raw_graph: dict[str, Any],
    bindings_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a ComfyUI API workflow and report which nodes bind to start/end image, prompts, frames & savers."""
    graph = validate_comfy_api_graph(raw_graph)
    ov = dict(bindings_override or {})
    pos_Set, neg_set = _trace_conditioning_roles(graph)

    load_img_nodes: list[tuple[str, str]] = []
    pos_prompt_nodes: list[str] = []
    neg_prompt_nodes: list[str] = []
    sampler_nodes: list[str] = []
    frame_nodes: list[str] = []
    image_savers: list[str] = []
    video_savers: list[str] = []
    audio_savers: list[str] = []

    def _sort_key(nid: str) -> tuple[int, str]:
        return (0, f"{int(nid):08d}") if nid.isdigit() else (1, nid)

    for nid in sorted(graph.keys(), key=_sort_key):
        node = graph[nid]
        ctype = str(node.get("class_type") or "")
        title = _node_title(node)
        inps = node.get("inputs") or {}

        if ctype == "LoadImage" or ("image" in inps and isinstance(inps.get("image"), str) and "LoadImage" in ctype):
            load_img_nodes.append((nid, title))

        if ctype in OMNI_CONDITIONING_CLASSES and isinstance(inps.get("prompt"), str):
            pos_prompt_nodes.append(nid)
        elif ctype in TEXT_PROMPT_CLASSES or ("TextEncode" in ctype and any(isinstance(inps.get(k), str) for k in ("text", "prompt"))):
            if nid in neg_set or "neg" in title:
                neg_prompt_nodes.append(nid)
            elif nid in pos_Set or "pos" in title or not neg_set:
                pos_prompt_nodes.append(nid)

        if any(k in inps for k in ("seed", "noise_seed")):
            sampler_nodes.append(nid)
        if any(k in inps for k in ("length", "num_frames", "frames_number", "video_frames")):
            frame_nodes.append(nid)

        if ctype in ("SaveImage", "SaveAnimatedPNG", "SaveAnimatedWEBP"):
            image_savers.append(nid)
        elif ctype in ("VHS_VideoCombine", "SaveVideo", "SaveWEBM"):
            video_savers.append(nid)
            if "audio" in inps:
                audio_savers.append(nid)
        elif ctype in ("SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "VHS_SaveAudio"):
            audio_savers.append(nid)

    start_node = str(ov["start_image_node"]) if ov.get("start_image_node") else None
    end_node = str(ov["end_image_node"]) if ov.get("end_image_node") else None
    if not start_node and load_img_nodes:
        start_cand = next((nid for nid, t in load_img_nodes if any(w in t for w in ("start", "first", "ref", "input"))), None)
        start_node = start_cand or load_img_nodes[0][0]
    if not end_node and len(load_img_nodes) >= 2:
        rem = [(nid, t) for nid, t in load_img_nodes if nid != start_node]
        end_cand = next((nid for nid, t in rem if any(w in t for w in ("end", "last", "final", "target"))), None)
        end_node = end_cand or rem[0][0]

    pos_node = str(ov["prompt_node"]) if ov.get("prompt_node") else (pos_prompt_nodes[0] if pos_prompt_nodes else None)
    neg_node = str(ov["negative_node"]) if ov.get("negative_node") else (neg_prompt_nodes[0] if neg_prompt_nodes else None)

    raw_dump = json.dumps(graph)
    placeholders = sorted(set(TOKEN_INLINE_RE.findall(raw_dump)))

    return {
        "node_count": len(graph),
        "start_image_node": start_node,
        "end_image_node": end_node,
        "prompt_node": pos_node,
        "negative_node": neg_node,
        "sampler_nodes": sampler_nodes,
        "frame_length_nodes": frame_nodes,
        "image_savers": image_savers,
        "video_savers": video_savers,
        "audio_savers": sorted(set(audio_savers)),
        "outputs_synced_audio": bool(audio_savers),
        "placeholders": placeholders,
    }


def bind_custom_comfy_workflow(
    raw_graph: dict[str, Any],
    *,
    start_uploaded: str,
    end_uploaded: str | None,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int | None = None,
    cfg: float | None = None,
    fps: int = 24,
    output_prefix: str = "studio_custom_vid",
    bindings_override: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Bind Studio runtime inputs onto any ComfyUI API workflow via tokens + smart node auto-detection."""
    validated = validate_comfy_api_graph(raw_graph)
    tokens: dict[str, Any] = {
        "START_IMAGE": start_uploaded,
        "FIRST_FRAME": start_uploaded,
        "END_IMAGE": end_uploaded or start_uploaded,
        "LAST_FRAME": end_uploaded or start_uploaded,
        "PROMPT": prompt_text,
        "POSITIVE_PROMPT": prompt_text,
        "NEGATIVE_PROMPT": negative_text,
        "SEED": int(seed),
        "WIDTH": int(width),
        "HEIGHT": int(height),
        "FRAMES": int(frames),
        "LENGTH": int(frames),
        "FPS": int(fps),
        "OUTPUT_PREFIX": str(output_prefix),
    }
    if steps is not None:
        tokens["STEPS"] = int(steps)
    if cfg is not None:
        tokens["CFG"] = float(cfg)

    used_tokens: set[str] = set()
    graph: dict[str, dict[str, Any]] = _apply_token_map(validated, tokens, used_tokens)
    report = inspect_workflow_bindings(graph, bindings_override=bindings_override)

    # Smart auto-binding for any field not already controlled by an explicit {{TOKEN}}
    if "START_IMAGE" not in used_tokens and "FIRST_FRAME" not in used_tokens and report["start_image_node"]:
        sn = graph.get(str(report["start_image_node"]))
        if sn and isinstance(sn.get("inputs"), dict) and "image" in sn["inputs"]:
            sn["inputs"]["image"] = start_uploaded

    if "END_IMAGE" not in used_tokens and "LAST_FRAME" not in used_tokens and report["end_image_node"]:
        en = graph.get(str(report["end_image_node"]))
        if en and isinstance(en.get("inputs"), dict) and "image" in en["inputs"]:
            en["inputs"]["image"] = end_uploaded or start_uploaded

    if "PROMPT" not in used_tokens and "POSITIVE_PROMPT" not in used_tokens and report["prompt_node"]:
        pn = graph.get(str(report["prompt_node"]))
        if pn and isinstance(pn.get("inputs"), dict):
            pin = pn["inputs"]
            for field in ("prompt", "text", "positive"):
                if isinstance(pin.get(field), str):
                    existing = pin[field]
                    # Preserve MiniMax H3 `<Picture 1>` multimodal reference tags if present in template
                    if "<Picture 1>" in existing and "<Picture 1>" not in prompt_text:
                        pin[field] = f"<Picture 1> {prompt_text}"
                    else:
                        pin[field] = prompt_text
                    break

    if "NEGATIVE_PROMPT" not in used_tokens and report["negative_node"]:
        nn = graph.get(str(report["negative_node"]))
        if nn and isinstance(nn.get("inputs"), dict):
            nin = nn["inputs"]
            for field in ("text", "prompt", "negative"):
                if isinstance(nin.get(field), str):
                    nin[field] = negative_text
                    break

    if "SEED" not in used_tokens:
        for sid in report["sampler_nodes"]:
            snode = graph[sid]["inputs"]
            if isinstance(snode.get("seed"), int):
                snode["seed"] = int(seed)
            if isinstance(snode.get("noise_seed"), int):
                snode["noise_seed"] = int(seed)

    if "FRAMES" not in used_tokens and "LENGTH" not in used_tokens:
        for fid in report["frame_length_nodes"]:
            f_in = graph[fid]["inputs"]
            f_cls = str(graph[fid].get("class_type") or "")
            eff_len = (
                snap_minimax_h3_frames(frames)
                if "MiniMaxH3" in f_cls
                else (snap_ltx_frames(frames) if "LTX" in f_cls else int(frames))
            )
            for key in ("length", "num_frames", "frames_number", "video_frames"):
                if isinstance(f_in.get(key), int):
                    f_in[key] = eff_len

    if steps is not None and "STEPS" not in used_tokens:
        for node in graph.values():
            inps = node.get("inputs") or {}
            if isinstance(inps.get("steps"), int):
                inps["steps"] = int(steps)

    if cfg is not None and "CFG" not in used_tokens:
        for node in graph.values():
            inps = node.get("inputs") or {}
            if isinstance(inps.get("cfg"), (int, float)):
                inps["cfg"] = float(cfg)

    if "WIDTH" not in used_tokens and "HEIGHT" not in used_tokens:
        w32 = _round_multiple(width, 32, 256, 1536)
        h32 = _round_multiple(height, 32, 256, 1536)
        for node in graph.values():
            inps = node.get("inputs") or {}
            if isinstance(inps.get("width"), int) and isinstance(inps.get("height"), int):
                inps["width"] = w32
                inps["height"] = h32

    if "OUTPUT_PREFIX" not in used_tokens:
        for nid in [*report["image_savers"], *report["video_savers"], *report["audio_savers"]]:
            if nid in graph:
                sin = graph[nid]["inputs"]
                if isinstance(sin.get("filename_prefix"), str):
                    suffix = "_audio" if nid in report["audio_savers"] and nid not in report["video_savers"] else ""
                    sin["filename_prefix"] = f"{output_prefix}{suffix}"
                if "save_output" in sin and isinstance(sin["save_output"], bool):
                    sin["save_output"] = True

    report["used_tokens"] = sorted(used_tokens)
    return graph, report


def save_custom_workflow(
    workflow_id: str,
    raw_graph: dict[str, Any],
    *,
    name: str = "",
    description: str = "",
    bindings: dict[str, Any] | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and persist a reusable ComfyUI API video workflow under `output/_video_workflows/<id>.json`."""
    wid = validate_workflow_id(workflow_id)
    clean_graph = validate_comfy_api_graph(raw_graph)
    binding_report = inspect_workflow_bindings(clean_graph, bindings_override=bindings)
    root = custom_workflows_root(output_root)
    root.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": wid,
        "name": str(name or wid).strip()[:80],
        "description": str(description or "").strip()[:300],
        "bindings": dict(bindings or {}),
        "binding_report": binding_report,
        "prompt": clean_graph,
        "updated_at": _now_iso(),
    }
    with resource_locks.resource_lock(f"video_workflow:{wid}"):
        resource_locks.atomic_write_json(root / f"{wid}.json", doc)
    return {k: v for k, v in doc.items() if k != "prompt"}


def load_custom_workflow_doc(workflow_id: str, *, output_root: Path | None = None) -> dict[str, Any]:
    wid = validate_workflow_id(workflow_id)
    user_file = custom_workflows_root(output_root) / f"{wid}.json"
    bundled_file = BUNDLED_WORKFLOWS_DIR / f"{wid}.json"
    target = user_file if user_file.is_file() else bundled_file
    if not target.is_file():
        raise FileNotFoundError(
            f"Video workflow template {wid!r} not found in {custom_workflows_root(output_root)} or {BUNDLED_WORKFLOWS_DIR}"
        )
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict):
        return raw
    clean = validate_comfy_api_graph(raw)
    return {
        "id": wid,
        "name": wid,
        "description": "Bundled ComfyUI API workflow template",
        "bindings": {},
        "binding_report": inspect_workflow_bindings(clean),
        "prompt": clean,
        "bundled": target == bundled_file,
    }


def delete_custom_workflow(workflow_id: str, *, output_root: Path | None = None) -> bool:
    wid = validate_workflow_id(workflow_id)
    user_file = custom_workflows_root(output_root) / f"{wid}.json"
    if not user_file.is_file():
        return False
    with resource_locks.resource_lock(f"video_workflow:{wid}"):
        user_file.unlink(missing_ok=True)
    return True


def list_video_workflows(
    *,
    base_url: str = "http://127.0.0.1:8188",
    output_root: Path | None = None,
    probe_comfy: bool = True,
    object_info_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return built-in video backends, live ComfyUI capability probe, bundled templates, and saved custom workflows."""
    caps = (
        probe_comfy_video_capabilities(base_url, object_info_override=object_info_override)
        if probe_comfy
        else {"comfy_reachable": False, "detected_nodes": {}, "resolved_models": {}}
    )
    presets = [
        {
            "backend": "wan2.2",
            "label": "Wan 2.2 14B (Two-Phase Default)",
            "supports_flf2v": True,
            "supports_synced_audio": False,
            "license_note": "Apache 2.0 (commercial-safe)",
            "ready": bool(caps.get("wan2_2_ready", False)),
        },
        {
            "backend": "minimax_h3",
            "label": "MiniMax H3 (Video + Synced Stereo Audio)",
            "supports_flf2v": True,
            "supports_synced_audio": True,
            "license_note": "MiniMax H3 open-weights license — verify regional/commercial terms",
            "ready": bool(caps.get("minimax_h3_ready", False)),
        },
        {
            "backend": "ltx_video",
            "label": "LTX-Video (Fast Single-Pass Local)",
            "supports_flf2v": False,
            "supports_synced_audio": False,
            "license_note": "Open-weights LTX-Video license",
            "ready": bool(caps.get("ltx_video_ready", False)),
        },
        {
            "backend": "custom_workflow",
            "label": "Custom ComfyUI API Workflow JSON (Bring Your Own)",
            "supports_flf2v": True,
            "supports_synced_audio": True,
            "license_note": "User-supplied ComfyUI workflow",
            "ready": True,
        },
    ]

    templates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for folder, is_bundled in ((custom_workflows_root(output_root), False), (BUNDLED_WORKFLOWS_DIR, True)):
        if not folder.is_dir():
            continue
        for fp in sorted(folder.glob("*.json")):
            wid = fp.stem
            if wid in seen:
                continue
            try:
                doc = load_custom_workflow_doc(wid, output_root=output_root)
                templates.append({
                    "id": wid,
                    "name": doc.get("name") or wid,
                    "description": doc.get("description") or "",
                    "bundled": is_bundled,
                    "binding_report": doc.get("binding_report") or inspect_workflow_bindings(doc["prompt"]),
                    "updated_at": doc.get("updated_at"),
                })
                seen.add(wid)
            except Exception:
                continue

    return {
        "ok": True,
        "backends": presets,
        "custom_workflows": templates,
        "capabilities": caps,
    }


# ---------------------------------------------------------------------------
# Built-In MiniMax H3 (Video + Synced Audio) & LTX-Video Graph Builders
# ---------------------------------------------------------------------------

def build_minimax_h3_workflow(
    start_uploaded: str,
    end_uploaded: str | None,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    output_prefix: str,
    *,
    target_frames: int = 16,
    fps: float = 12.0,
    sync_audio: bool = True,
    capabilities: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    output_root: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build an `/object_info`-adaptive MiniMax H3 I2V/FL2VA + Synchronized Stereo Audio ComfyUI graph."""
    ov = dict(model_overrides or {})
    # Allow user-dropped `minimax_h3_override` custom workflow to take precedence automatically!
    override_id = str(ov.get("workflow_id") or "").strip()
    if not override_id and (custom_workflows_root(output_root) / "minimax_h3_override.json").is_file():
        override_id = "minimax_h3_override"
    if override_id:
        doc = load_custom_workflow_doc(override_id, output_root=output_root)
        h3_len_ov = snap_minimax_h3_frames(frames, target_frames=target_frames, fps=fps)
        g, rep = bind_custom_comfy_workflow(
            doc["prompt"],
            start_uploaded=start_uploaded,
            end_uploaded=end_uploaded,
            prompt_text=prompt_text,
            negative_text=negative_text,
            seed=seed,
            width=width,
            height=height,
            frames=h3_len_ov,
            steps=steps,
            cfg=cfg,
            fps=24,
            output_prefix=output_prefix,
            bindings_override=doc.get("bindings"),
        )
        return g, {"backend": "minimax_h3", "mode": f"template:{override_id}", "length": h3_len_ov, "binding": rep}

    caps = capabilities or {"detected_nodes": {}, "resolved_models": {}}
    det_nodes = caps.get("detected_nodes") or {}
    res_models = caps.get("resolved_models") or {}

    unet_name = str(ov.get("unet_name") or res_models.get("minimax_h3_unet") or "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    clip_name = str(ov.get("clip_name") or res_models.get("minimax_h3_clip") or "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    vid_vae_name = str(ov.get("video_vae_name") or res_models.get("minimax_h3_video_vae") or "minimax_h3_video_vae_fp16.safetensors")
    aud_vae_name = str(ov.get("audio_vae_name") or res_models.get("minimax_h3_audio_vae") or "minimax_h3_audio_vae_fp32.safetensors")

    w32 = _round_multiple(width, 32, 384, 1344)
    h32 = _round_multiple(height, 32, 384, 1344)
    h3_len = snap_minimax_h3_frames(frames, target_frames=target_frames, fps=fps)
    eff_steps = max(4, int(steps or 6))
    eff_cfg = float(cfg if cfg is not None else 1.0)

    cond_class = str(
        ov.get("conditioning_class")
        or det_nodes.get("h3_conditioning")
        or ("MiniMaxH3FirstLastFrameToVideo" if end_uploaded else "MiniMaxH3ImageToVideo")
    )
    use_gguf = unet_name.lower().endswith(".gguf") and bool(det_nodes.get("gguf_loader"))
    unet_loader_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_name}}
        if use_gguf
        else {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}}
    )

    graph: dict[str, dict[str, Any]] = {
        "1": unet_loader_node,
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vid_vae_name},
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": {"image": start_uploaded},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_text or "", "clip": ["2", 0]},
        },
    }

    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt_text,
        "width": w32,
        "height": h32,
        "length": h3_len,
    }
    if cond_class == "MiniMaxH3ReferenceToVideo":
        cond_inputs["prompt"] = f"<Picture 1> {prompt_text}" if "<Picture 1>" not in prompt_text else prompt_text
        cond_inputs["image1"] = ["4", 0]
    else:
        cond_inputs["first_frame"] = ["4", 0]
        if end_uploaded:
            graph["6"] = {"class_type": "LoadImage", "inputs": {"image": end_uploaded}}
            cond_inputs["last_frame"] = ["6", 0]

    graph["7"] = {"class_type": cond_class, "inputs": cond_inputs}

    model_ref: list[Any] = ["1", 0]
    if det_nodes.get("h3_sigma_shift") == "MiniMaxH3SigmaShift":
        graph["8"] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["1", 0], "shift_video": 12.0, "shift_audio": 3.0},
        }
        model_ref = ["8", 0]
    else:
        graph["8"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": ["1", 0], "shift": 12.0},
        }
        model_ref = ["8", 0]

    # Output slot [0] on MiniMaxH3* conditioning is positive conditioning, [1] is latent (joint video/audio or video)
    graph["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": int(seed),
            "steps": eff_steps,
            "cfg": eff_cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": model_ref,
            "positive": ["7", 0],
            "negative": ["5", 0],
            "latent_image": ["7", 1],
        },
    }
    graph["10"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["9", 0], "vae": ["3", 0]},
    }
    graph["11"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": output_prefix, "images": ["10", 0]},
    }

    audio_wired = False
    if sync_audio:
        aud_dec_cls = det_nodes.get("audio_decode")
        aud_save_cls = det_nodes.get("audio_save")
        vid_save_cls = det_nodes.get("video_save")
        # Wire native stereo audio decode + saver when ComfyUI exposes audio VAE decode / saver nodes
        if aud_dec_cls and (aud_save_cls or vid_save_cls):
            graph["12"] = {"class_type": "VAELoader", "inputs": {"vae_name": aud_vae_name}}
            aud_dec_inputs: dict[str, Any] = (
                {"samples": ["9", 0], "audio_vae": ["12", 0]}
                if aud_dec_cls == "LTXVAudioVAEDecode"
                else {"samples": ["9", 0], "vae": ["12", 0]}
            )
            graph["13"] = {"class_type": aud_dec_cls, "inputs": aud_dec_inputs}
            if aud_save_cls in ("SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "VHS_SaveAudio"):
                graph["14"] = {
                    "class_type": aud_save_cls,
                    "inputs": {"audio": ["13", 0], "filename_prefix": f"{output_prefix}_audio"},
                }
                audio_wired = True
            elif vid_save_cls == "VHS_VideoCombine":
                graph["14"] = {
                    "class_type": "VHS_VideoCombine",
                    "inputs": {
                        "images": ["10", 0],
                        "audio": ["13", 0],
                        "frame_rate": 24,
                        "loop_count": 0,
                        "filename_prefix": f"{output_prefix}_mux",
                        "format": "video/h264-mp4",
                        "pix_fmt": "yuv420p",
                        "crf": 18,
                        "save_metadata": True,
                        "pingpong": False,
                        "save_output": True,
                    },
                }
                audio_wired = True

    meta = {
        "backend": "minimax_h3",
        "conditioning_class": cond_class,
        "unet_name": unet_name,
        "clip_name": clip_name,
        "video_vae_name": vid_vae_name,
        "audio_vae_name": aud_vae_name if audio_wired else None,
        "audio_wired": audio_wired,
        "width": w32,
        "height": h32,
        "length": h3_len,
        "source_fps": 24.0,
    }
    return graph, meta


def build_ltx_video_workflow(
    start_uploaded: str,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    output_prefix: str,
    *,
    target_frames: int = 16,
    capabilities: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build a single-pass LTX-Video I2V ComfyUI graph for lightweight local GPUs/SSDs."""
    ov = dict(model_overrides or {})
    res_models = (capabilities or {}).get("resolved_models") or {}
    ckpt_name = str(ov.get("ckpt_name") or ov.get("unet_name") or res_models.get("ltx_checkpoint") or "ltx-video-2b-v0.9.5.safetensors")
    clip_name = str(ov.get("clip_name") or res_models.get("ltx_clip") or "t5xxl_fp8_e4m3fn_scaled.safetensors")
    w32 = _round_multiple(width, 32, 256, 1024)
    h32 = _round_multiple(height, 32, 256, 1024)
    ltx_len = snap_ltx_frames(frames, target_frames=target_frames)
    eff_steps = max(6, int(steps or 20))
    eff_cfg = float(cfg if cfg is not None and cfg > 1.0 else 3.0)

    graph: dict[str, dict[str, Any]] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "ltxv", "device": "default"}},
        "3": {"class_type": "LoadImage", "inputs": {"image": start_uploaded}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_text or "blurry, jitter, morphing", "clip": ["2", 0]}},
        "6": {
            "class_type": "LTXVImgToVideo",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["1", 2],
                "image": ["3", 0],
                "width": w32,
                "height": h32,
                "length": ltx_len,
                "batch_size": 1,
                "strength": 0.95,
            },
        },
        "7": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["6", 0], "negative": ["6", 1], "frame_rate": 24.0},
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": eff_steps,
                "cfg": eff_cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["7", 0],
                "negative": ["7", 1],
                "latent_image": ["6", 2],
            },
        },
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": output_prefix, "images": ["9", 0]}},
    }
    return graph, {
        "backend": "ltx_video",
        "ckpt_name": ckpt_name,
        "clip_name": clip_name,
        "width": w32,
        "height": h32,
        "length": ltx_len,
        "source_fps": 24.0,
    }


def build_pluggable_video_prompt(
    backend: str,
    *,
    base_url: str,
    start_uploaded: str,
    end_uploaded: str | None,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    target_frames: int,
    fps: float,
    steps: int,
    cfg: float,
    output_prefix: str,
    sync_audio: bool = True,
    workflow_id: str = "",
    custom_workflow: dict[str, Any] | None = None,
    workflow_bindings: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    output_root: Path | None = None,
    object_info_override: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build a ready-to-submit ComfyUI prompt dict for `minimax_h3`, `ltx_video`, or `custom_workflow`."""
    norm_backend = normalize_video_backend(backend)
    if norm_backend == "custom_workflow":
        if custom_workflow is not None:
            raw_graph = custom_workflow
            eff_bindings = workflow_bindings
            wf_source = "inline_json"
        elif workflow_id:
            doc = load_custom_workflow_doc(workflow_id, output_root=output_root)
            raw_graph = doc["prompt"]
            eff_bindings = workflow_bindings or doc.get("bindings")
            wf_source = f"saved:{workflow_id}"
        else:
            raise ValueError(
                "video_backend='custom_workflow' requires either `video_workflow_id` (a saved/bundled template) "
                "or an inline `custom_workflow` ComfyUI API JSON object."
            )
        graph, bind_rep = bind_custom_comfy_workflow(
            raw_graph,
            start_uploaded=start_uploaded,
            end_uploaded=end_uploaded,
            prompt_text=prompt_text,
            negative_text=negative_text,
            seed=seed,
            width=width,
            height=height,
            frames=frames,
            steps=steps,
            cfg=cfg,
            fps=int(round(fps or 24)),
            output_prefix=output_prefix,
            bindings_override=eff_bindings,
        )
        return graph, {"backend": "custom_workflow", "workflow_source": wf_source, "binding": bind_rep, "source_fps": 24.0}

    caps = probe_comfy_video_capabilities(base_url, object_info_override=object_info_override)
    if norm_backend == "minimax_h3":
        ov = dict(model_overrides or {})
        has_override_tpl = bool(
            workflow_id
            or ov.get("workflow_id")
            or (custom_workflows_root(output_root) / "minimax_h3_override.json").is_file()
        )
        if workflow_id and not ov.get("workflow_id"):
            ov["workflow_id"] = workflow_id
        if caps.get("comfy_reachable") and not caps.get("minimax_h3_ready") and not has_override_tpl and not ov.get("unet_name"):
            raise RuntimeError(
                "MiniMax H3 selected, but ComfyUI `/object_info` did not report MiniMax H3 weights/nodes. "
                "Place `minimax_h3_fl2va*.safetensors` in `models/diffusion_models/`, `qwen3vl_32b_minimax_h3*` in "
                "`models/text_encoders/`, and `minimax_h3_video_vae*` (+ `minimax_h3_audio_vae*`) in `models/vae/` "
                "(requires ComfyUI 0.45.0+), OR upload your own MiniMax H3 Export (API) JSON as a Custom Workflow."
            )
        return build_minimax_h3_workflow(
            start_uploaded,
            end_uploaded,
            prompt_text,
            negative_text,
            seed,
            width,
            height,
            frames,
            steps,
            cfg,
            output_prefix,
            target_frames=target_frames,
            fps=fps,
            sync_audio=sync_audio,
            capabilities=caps,
            model_overrides=ov,
            output_root=output_root,
        )

    if norm_backend == "ltx_video":
        if caps.get("comfy_reachable") and not caps.get("ltx_video_ready") and not (model_overrides or {}).get("ckpt_name"):
            raise RuntimeError(
                "LTX-Video selected, but no `ltx-video*.safetensors` checkpoint or `LTXVImgToVideo` node was reported by ComfyUI."
            )
        return build_ltx_video_workflow(
            start_uploaded,
            prompt_text,
            negative_text,
            seed,
            width,
            height,
            frames,
            steps,
            cfg,
            output_prefix,
            target_frames=target_frames,
            capabilities=caps,
            model_overrides=model_overrides,
        )

    raise ValueError(f"Backend {norm_backend!r} should be executed by the built-in Wan 2.2 runner.")


# ---------------------------------------------------------------------------
# Universal ComfyUI Frame + Synced Stereo Audio Output Collector & Timeline Sync
# ---------------------------------------------------------------------------

def _comfy_view_bytes(base_url: str, item_info: dict[str, Any]) -> bytes:
    params = urllib.parse.urlencode({
        "filename": item_info["filename"],
        "subfolder": item_info.get("subfolder", ""),
        "type": item_info.get("type", "output"),
    })
    return _http_get_bytes(f"{str(base_url).rstrip('/')}/view?{params}", timeout=180.0)


def decode_video_file_frames_spanning(video_path: Path, max_frames: int | None = None, *, hard_limit: int = 1800) -> list[Image.Image]:
    """Decode full video stream into RGB PIL frames without truncating endings."""
    frames: list[Image.Image] = []
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(video_path), "-vframes", str(hard_limit + 1), str(fdir / "f_%04d.png")],
                capture_output=True,
                timeout=120,
                check=False,
            )
            pngs = sorted(fdir.glob("f_*.png"))
            if proc.returncode == 0 and pngs:
                if len(pngs) > hard_limit:
                    raise ValueError(f"Decoded video exceeds {hard_limit}-frame safety ceiling.")
                for p in pngs:
                    with Image.open(p) as im:
                        frames.append(im.convert("RGB"))

    if not frames:
        try:
            import cv2  # noqa: PLC0415

            cap = cv2.VideoCapture(str(video_path))
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    if len(frames) >= hard_limit:
                        raise ValueError(f"Decoded video exceeds {hard_limit}-frame safety ceiling.")
                    frames.append(Image.fromarray(bgr[:, :, ::-1], "RGB"))
            finally:
                cap.release()
        except ImportError:
            pass

    if not frames:
        raise RuntimeError(
            f"Unable to decode video output {video_path.name}: install opencv-python (cv2) or ffmpeg."
        )

    if max_frames is not None and max_frames > 0 and len(frames) > max_frames:
        last_idx = len(frames) - 1
        idxs = [0] if max_frames == 1 else [int(round(i * last_idx / float(max_frames - 1))) for i in range(max_frames)]
        return [frames[i] for i in idxs]
    return frames


def convert_or_demux_audio_to_pcm_wav(src_media_path: Path, dst_wav_path: Path) -> dict[str, Any] | None:
    """Convert a standalone `.wav`/`.flac`/`.ogg`/`.mp3` or demux an `.mp4`/`.webm` audio stream to 16-bit PCM WAV.

    IMPORTANT: Preserves exact leading offset (does NOT strip frame-0 silence) so video-synced impacts/footsteps
    remain frame-accurate against the animation spritesheet!
    """
    ext = src_media_path.suffix.lower()
    raw_arr: np.ndarray | None = None
    sr: int = 44100

    if ext == ".wav":
        try:
            raw_arr, sr = audio_post.read_wav(src_media_path)
        except Exception:
            raw_arr = None

    if raw_arr is None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            with tempfile.TemporaryDirectory() as td:
                tmp_wav = Path(td) / "demuxed.wav"
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-loglevel",
                        "error",
                        "-i",
                        str(src_media_path),
                        "-vn",
                        "-acodec",
                        "pcm_s16le",
                        str(tmp_wav),
                    ],
                    capture_output=True,
                    timeout=90,
                    check=False,
                )
                if proc.returncode == 0 and tmp_wav.is_file() and tmp_wav.stat().st_size > 44:
                    raw_arr, sr = audio_post.read_wav(tmp_wav)

    if raw_arr is None and ext in (".flac", ".ogg", ".wav"):
        try:
            import soundfile as sf  # type: ignore  # noqa: PLC0415

            data_sf, sr_sf = sf.read(str(src_media_path), dtype="float32", always_2d=True)
            raw_arr, sr = np.asarray(data_sf, dtype=np.float32), int(sr_sf)
        except Exception:
            raw_arr = None

    if raw_arr is None or raw_arr.shape[0] == 0:
        return None

    arr = audio_post.ensure_2d_audio(raw_arr)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak <= 1e-6:
        # Completely silent dummy audio track — skip attaching an empty silent track
        return None
    # Peak-ceiling safety limiter at -0.5 dBFS (0.944) without shifting temporal phase or onset
    if peak > 0.944:
        arr = arr * (0.944 / peak)
        peak = 0.944

    audio_post.write_wav(dst_wav_path, arr, sample_rate=int(sr))
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return {
        "wav_path": str(dst_wav_path),
        "sample_rate": int(sr),
        "channels": int(arr.shape[1]),
        "samples": int(arr.shape[0]),
        "duration_s": round(float(arr.shape[0]) / float(max(1, sr)), 3),
        "peak_dbfs": round(audio_post.linear_to_db(peak), 2),
        "rms_dbfs": round(audio_post.linear_to_db(rms), 2),
    }


def collect_comfy_video_and_audio_outputs(
    base_url: str,
    history_entry: dict[str, Any],
    raw_frames_dir: Path,
    *,
    sync_audio: bool = True,
    audio_stage_path: Path | None = None,
    view_fetcher: Any = None,
) -> dict[str, Any]:
    """Download frames (from `images` OR `gifs`/`videos`) AND optional synchronized audio from ComfyUI `/history`."""
    fetch_fn = view_fetcher or (lambda info: _comfy_view_bytes(base_url, info))
    outputs = history_entry.get("outputs") or {}

    image_items: list[dict[str, Any]] = []
    video_items: list[dict[str, Any]] = []
    audio_items: list[dict[str, Any]] = []

    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for im_info in node_out.get("images") or []:
            if isinstance(im_info, dict) and im_info.get("filename"):
                fn_low = str(im_info["filename"]).lower()
                if fn_low.endswith((".mp4", ".webm", ".mov", ".mkv")):
                    video_items.append(im_info)
                else:
                    image_items.append(im_info)
        for key in ("gifs", "videos", "video"):
            for vid_info in node_out.get(key) or []:
                if isinstance(vid_info, dict) and vid_info.get("filename"):
                    video_items.append(vid_info)
        for aud_info in node_out.get("audio") or []:
            if isinstance(aud_info, dict) and aud_info.get("filename"):
                audio_items.append(aud_info)

    raw_frames_dir.mkdir(parents=True, exist_ok=True)
    saved_frames: list[Path] = []
    downloaded_video_for_audio: Path | None = None

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        if image_items:
            for idx, finfo in enumerate(image_items):
                raw_bytes = fetch_fn(finfo)
                fp = raw_frames_dir / f"f_{idx:04d}.png"
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGBA").save(fp, "PNG")
                saved_frames.append(fp)
        elif video_items:
            vinfo = video_items[0]
            ext = Path(str(vinfo["filename"])).suffix or ".mp4"
            vpath = tdir / f"comfy_vid{ext}"
            vpath.write_bytes(fetch_fn(vinfo))
            downloaded_video_for_audio = vpath
            decoded = decode_video_file_frames_spanning(vpath, max_frames=None)
            for idx, fr in enumerate(decoded):
                fp = raw_frames_dir / f"f_{idx:04d}.png"
                fr.save(fp, "PNG")
                saved_frames.append(fp)
        else:
            raise RuntimeError(
                "ComfyUI workflow completed without returning any `images`, `gifs`, or `videos` outputs."
            )

        audio_meta: dict[str, Any] | None = None
        if sync_audio and audio_stage_path is not None:
            if audio_items:
                ainfo = audio_items[0]
                aext = Path(str(ainfo["filename"])).suffix or ".wav"
                apath = tdir / f"comfy_aud{aext}"
                apath.write_bytes(fetch_fn(ainfo))
                audio_meta = convert_or_demux_audio_to_pcm_wav(apath, audio_stage_path)
            if audio_meta is None and video_items:
                if downloaded_video_for_audio is None:
                    vinfo = video_items[0]
                    ext = Path(str(vinfo["filename"])).suffix or ".mp4"
                    downloaded_video_for_audio = tdir / f"comfy_vid{ext}"
                    downloaded_video_for_audio.write_bytes(fetch_fn(vinfo))
                audio_meta = convert_or_demux_audio_to_pcm_wav(downloaded_video_for_audio, audio_stage_path)

    return {
        "raw_files": saved_frames,
        "frames_count": len(saved_frames),
        "frame_source": "images" if image_items else "video_stream",
        "audio": audio_meta,
    }


def attach_synced_audio_to_animation(
    *,
    src_wav_path: Path,
    audio_meta: dict[str, Any],
    job_out_dir: Path,
    anim_name: str,
    prompt_text: str,
    fps: float,
    loop: bool,
    frame_count: int,
    backend_name: str,
    project_id: str = "",
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Persist synced `.wav`, register an approved Audio Kit, and bind `frame_index=0` on `<anim>_timeline.json`."""
    job_out_dir = Path(job_out_dir).resolve()
    out_base = Path(output_root).resolve() if output_root is not None else (STUDIO_ROOT / "output").resolve()
    jobs_root = (out_base / "jobs").resolve()
    audio_kits_root = (out_base / "audio_kits").resolve()
    audio_kits_root.mkdir(parents=True, exist_ok=True)

    synced_wav_name = f"{anim_name}_synced_audio.wav"
    dst_job_wav = job_out_dir / synced_wav_name
    shutil.copy2(src_wav_path, dst_job_wav)

    # Register a first-class Audio Kit so Studio Timeline UI + Godot 4 / Unity timeline pack exporters work seamlessly
    kit = audio_kit.create_audio_kit(
        audio_kits_root,
        name=f"{anim_name} ({backend_name} Synced Audio)",
        prompt=prompt_text or anim_name,
        category="sfx",
        engine="procedural_synth",
        duration_s=max(0.2, float(audio_meta.get("duration_s") or 1.5)),
        variants=1,
        loop=bool(loop),
        project_id=project_id,
        generate_gpu=False,
    )
    kdir = audio_kit.safe_audio_dir(audio_kits_root, kit["id"])
    take_id = "synced_01"
    take_wav = kdir / "takes" / f"{take_id}.wav"
    take_ogg = kdir / "takes" / f"{take_id}.ogg"
    shutil.copy2(src_wav_path, take_wav)
    ogg_res = audio_post.encode_ogg(take_wav, take_ogg)

    lic_tier = (
        "minimax_h3_weights"
        if backend_name == "minimax_h3"
        else "user_workflow_audio"
    )
    lic_note = (
        "Generated natively by MiniMax H3 video+audio workflow — verify MiniMax H3 regional/commercial terms"
        if backend_name == "minimax_h3"
        else f"Generated by ComfyUI workflow ({backend_name})"
    )
    kit["engine_detail"] = backend_name
    kit["license_tier"] = lic_tier
    kit["license_note"] = lic_note
    kit["status"] = "completed"
    kit["takes"] = [
        {
            "take_id": take_id,
            "cue_id": kit["cues"][0]["cue_id"],
            "cue_name": kit["cues"][0]["name"],
            "variant": 1,
            "wav_rel": f"takes/{take_id}.wav",
            "ogg_rel": f"takes/{take_id}.ogg" if ogg_res.get("ok") else None,
            "sample_rate": int(audio_meta.get("sample_rate") or 44100),
            "channels": int(audio_meta.get("channels") or 2),
            "duration_s": float(audio_meta.get("duration_s") or 1.0),
            "peak_dbfs": float(audio_meta.get("peak_dbfs") or -1.0),
            "rms_dbfs": float(audio_meta.get("rms_dbfs") or -14.0),
            "license_tier": lic_tier,
            "review_state": "approved",
            "source": f"synced_video:{backend_name}",
        }
    ]
    audio_kit.save_audio_kit_raw(audio_kits_root, kit)

    # Update `<anim_name>_animation.json` metadata with `syncedAudio` & `syncedAudioKitId`
    anim_json_path = job_out_dir / f"{anim_name}_animation.json"
    if anim_json_path.is_file():
        try:
            anim_doc = json.loads(anim_json_path.read_text(encoding="utf-8"))
            if isinstance(anim_doc, dict):
                anim_doc["syncedAudio"] = synced_wav_name
                anim_doc["syncedAudioKitId"] = kit["id"]
                anim_doc["syncedAudioTakeId"] = take_id
                anim_doc["syncedAudioDurationS"] = float(audio_meta.get("duration_s") or 0.0)
                resource_locks.atomic_write_json(anim_json_path, anim_doc)
        except Exception:
            pass

    # Write `<anim_name>_timeline.json` binding frame 0 at exact 1.0x pitch (no random pitch drift!)
    cue_entry = {
        "cue_id": f"synced_{backend_name}_f0",
        "frame_index": 0,
        "audio_kit_id": kit["id"],
        "take_id": take_id,
        "label": f"{backend_name} synced audio",
        "volume_db": 0.0,
        "pitch_min": 1.0,
        "pitch_max": 1.0,
    }
    timeline_sidecar = job_out_dir / f"{animation_timeline._safe_slug(anim_name, 'animation')}_timeline.json"
    try:
        rel_job = job_out_dir.relative_to(jobs_root)
        if len(rel_job.parts) == 1:
            roots = {
                "jobs_root": jobs_root,
                "vfx_root": (out_base / "vfx_kits").resolve(),
                "dir_kits_root": (out_base / "directional_characters").resolve(),
                "audio_kits_root": audio_kits_root,
            }
            animation_timeline.save_timeline(
                roots,
                {"target_type": "job_animation", "source_id": rel_job.parts[0], "item_id": anim_name},
                {"fps": float(fps), "loop": bool(loop), "audio_cues": [cue_entry]},
            )
        else:
            raise ValueError("Standalone CLI output folder outside output/jobs/<job_id>")
    except Exception:
        clean_tl = animation_timeline.normalize_timeline(
            {"fps": float(fps), "loop": bool(loop), "audio_cues": [cue_entry]},
            frame_count=max(1, int(frame_count)),
        )
        clean_tl["updated_at"] = _now_iso()
        resource_locks.atomic_write_json(timeline_sidecar, clean_tl)

    return {
        "synced_audio_file": str(dst_job_wav),
        "synced_audio_filename": synced_wav_name,
        "audio_kit_id": kit["id"],
        "take_id": take_id,
        "timeline_path": str(timeline_sidecar),
        "duration_s": float(audio_meta.get("duration_s") or 0.0),
        "sample_rate": int(audio_meta.get("sample_rate") or 44100),
        "channels": int(audio_meta.get("channels") or 2),
    }
