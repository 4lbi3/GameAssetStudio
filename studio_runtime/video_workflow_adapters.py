"""Pluggable Local ComfyUI Video Workflow & MiniMax H3 (Video + Synced Audio) Adapter.

Supports:
- `wan2.2`          : Built-in Two-Phase High->Low Wan 2.2 14B pipeline (default).
- `minimax_h3`      : Official native ComfyUI MiniMax H3 (`MiniMaxH3ImageToVideo` / `MiniMaxH3ReferenceToVideo`)
                      with `/object_info` schema validation and frame-locked stereo audio retiming.
- `ltx_video`       : LTX-Video single-pass lightweight local I2V preset.
- `custom_workflow` : Bring-Your-Own ComfyUI API workflow JSON (`Export (API)`) with zero-edit smart node
                      binding, explicit `{{TOKEN}}` substitution, deterministic visual/audio node pairing,
                      and piecewise pitch-preserving WSOLA audio retiming onto Studio's Animation Timeline.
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
    "wan2.2-5b",
    "minimax_h3",
    "ltx_video",
    "custom_workflow",
)

BACKEND_ALIASES: dict[str, str] = {
    "": "wan2.2",
    "wan": "wan2.2",
    "wan2.2": "wan2.2",
    "wan2.2-5b": "wan2.2-5b",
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
AUTOGROW_INDEX_RE = re.compile(r"^([A-Za-z0-9_]+_)(\d+)$")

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

# Official native ComfyUI MiniMax H3 conditioning classes (`comfy_extras/nodes_minimax_h3.py`)
NATIVE_H3_CONDITIONING_CLASSES = (
    "MiniMaxH3ImageToVideo",
    "MiniMaxH3ReferenceToVideo",
)

OMNI_CONDITIONING_CLASSES = set(NATIVE_H3_CONDITIONING_CLASSES)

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
    if req >= 5 and (req - 5) % 17 == 0:
        return min(362, req)
    anim_dur_s = max(0.75, float(max(4, int(target_frames))) / max(4.0, float(fps)))
    desired_24fps = int(round(anim_dur_s * 24.0))
    effective = req if req not in (17, 21, 25) else max(22, desired_24fps)
    k = max(1, int(round((effective - 5) / 17.0)))
    return min(362, 17 * k + 5)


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


def _pick_matching_model(
    candidates: list[str],
    patterns: tuple[str, ...],
    fallback: str,
    *,
    exclude_patterns: tuple[str, ...] = (),
) -> tuple[str, bool]:
    excl = [re.compile(ep, re.IGNORECASE) for ep in exclude_patterns]
    filtered = [(c, c.lower()) for c in candidates if not any(rx.search(c) for rx in excl)]
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for orig, low in filtered:
            if rx.search(low):
                return orig, True
    return fallback, False


def _node_schema_io(node_spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    inp = node_spec.get("input") or {}
    req = inp.get("required") if isinstance(inp.get("required"), dict) else {}
    opt = inp.get("optional") if isinstance(inp.get("optional"), dict) else {}
    raw_out = node_spec.get("output")
    outputs = [str(x) for x in raw_out] if isinstance(raw_out, (list, tuple)) else []
    return req, opt, outputs


def _expected_socket_type(spec: Any) -> str | None:
    if isinstance(spec, (list, tuple)) and len(spec) >= 1:
        head = spec[0]
        if isinstance(head, str):
            return head.upper()
        if isinstance(head, list):
            return "COMBO"
    return None


def validate_graph_against_comfy_schema(
    graph: dict[str, dict[str, Any]],
    object_info: dict[str, Any],
    *,
    check_combos: bool = True,
) -> list[str]:
    """Validate node classes, required/optional inputs, combo choices, and socket link types against ComfyUI `/object_info`.

    Returns a list of human-readable schema errors (empty list == valid). Raises `ValueError` if callers prefer strict mode.
    """
    errors: list[str] = []
    if not isinstance(object_info, dict) or not object_info:
        return ["ComfyUI /object_info schema is empty or unavailable."]

    for nid, node in graph.items():
        ctype = str(node.get("class_type") or "")
        inps = node.get("inputs") or {}
        if ctype not in object_info:
            errors.append(f"Node {nid!r} uses unregistered ComfyUI class {ctype!r}.")
            continue

        spec = object_info[ctype]
        if not isinstance(spec, dict):
            continue
        req_map, opt_map, _ = _node_schema_io(spec)
        known_keys = {**req_map, **opt_map}

        for req_k in req_map:
            if req_k not in inps or inps[req_k] is None:
                errors.append(f"Node {nid!r} ({ctype}) is missing required input {req_k!r}.")

        for in_k, in_v in inps.items():
            matched_spec = known_keys.get(in_k)
            if matched_spec is None:
                # Support ComfyUI io.Autogrow dynamic prefix inputs (e.g. `ref_image_1` under `ref_images` or `ref_image_`)
                ag_m = AUTOGROW_INDEX_RE.match(in_k)
                if ag_m:
                    prefix_stem = ag_m.group(1).rstrip("_")
                    for cand_k, cand_spec in known_keys.items():
                        if cand_k.startswith(prefix_stem):
                            matched_spec = cand_spec
                            break
                if matched_spec is None and known_keys:
                    errors.append(f"Node {nid!r} ({ctype}) passes unsupported input {in_k!r} (allowed: {sorted(known_keys)}).")
                    continue

            if isinstance(in_v, list) and len(in_v) == 2 and isinstance(in_v[1], int):
                src_nid = str(in_v[0])
                src_slot = int(in_v[1])
                if src_nid not in graph:
                    errors.append(f"Node {nid!r} ({ctype}).{in_k} links to non-existent node {src_nid!r}.")
                    continue
                src_cls = str(graph[src_nid].get("class_type") or "")
                src_spec = object_info.get(src_cls)
                if isinstance(src_spec, dict):
                    _, _, src_outs = _node_schema_io(src_spec)
                    if src_outs:
                        if src_slot < 0 or src_slot >= len(src_outs):
                            errors.append(
                                f"Node {nid!r} ({ctype}).{in_k} links to out-of-range output slot {src_slot} on {src_nid!r} ({src_cls} outputs: {src_outs})."
                            )
                        elif matched_spec is not None:
                            exp_t = _expected_socket_type(matched_spec)
                            got_t = src_outs[src_slot].upper()
                            if exp_t and exp_t not in ("*", "ANY", "COMBO") and got_t not in ("*", "ANY") and exp_t != got_t:
                                errors.append(
                                    f"Socket type mismatch on node {nid!r} ({ctype}).{in_k}: expected {exp_t}, got {got_t} from {src_nid!r} ({src_cls}[{src_slot}])."
                                )
            elif (
                check_combos
                and matched_spec is not None
                and not (isinstance(in_v, str) and TOKEN_INLINE_RE.search(in_v))
                and not (
                    ctype in ("LoadImage", "LoadImageMask", "LoadAudio", "LoadVideo", "VHS_LoadVideo", "VHS_LoadAudioUpload")
                    and in_k in ("image", "audio", "video", "file")
                )
            ):
                if isinstance(matched_spec, (list, tuple)) and matched_spec and isinstance(matched_spec[0], list):
                    allowed_vals = [str(x) for x in matched_spec[0]]
                    if allowed_vals and str(in_v) not in allowed_vals:
                        errors.append(
                            f"Node {nid!r} ({ctype}).{in_k}={in_v!r} is not installed in ComfyUI choices ({allowed_vals[:8]})."
                        )

    return errors


def probe_comfy_video_capabilities(
    base_url: str = "http://127.0.0.1:8188",
    *,
    object_info_override: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Inspect ComfyUI `/object_info` for complete MiniMax H3, LTX-Video, Wan 2.2, and audio/video saver readiness."""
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
    loras = _extract_combo_choices(obj_info, "LoraLoaderModelOnly", "lora_name")
    ksampler_samplers = _extract_combo_choices(obj_info, "KSampler", "sampler_name")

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
        ),
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    )
    # Exclude audio VAEs when matching the video VAE so a lone audio VAE never masquerades as a video VAE
    h3_vid_vae, has_h3_vid_vae = _pick_matching_model(
        vaes,
        (
            r"minimax.*h3.*video.*vae",
            r"minimax.*h3.*image.*vae",
            r"minimax.*h3.*vae",
        ),
        "minimax_h3_video_vae_fp16.safetensors",
        exclude_patterns=(r"audio",),
    )
    h3_aud_vae, has_h3_aud_vae = _pick_matching_model(
        vaes,
        (
            r"minimax.*h3.*audio.*vae",
            r"minimax.*audio.*vae",
        ),
        "minimax_h3_audio_vae_fp32.safetensors",
    )
    h3_turbo_lora, has_h3_turbo_lora = _pick_matching_model(
        loras,
        (
            r"minimax.*h3.*fl2v.*turbo.*8step",
            r"minimax.*h3.*fl2v.*turbo.*4step",
            r"minimax.*h3.*turbo",
        ),
        "",
    )
    ltx_ckpt, has_ltx_ckpt = _pick_matching_model(
        all_diff,
        (r"ltxv", r"ltx[-_]?video", r"ltx[-_]?2"),
        "ltx-video-2b-v0.9.5.safetensors",
    )
    ltx_clip, has_ltx_clip = _pick_matching_model(
        clips,
        (r"t5xxl.*fp8", r"t5xxl", r"umt5_xxl"),
        "t5xxl_fp8_e4m3fn_scaled.safetensors",
    )
    wan_hi, has_wan = _pick_matching_model(
        all_diff,
        (r"wan2\.2_i2v.*high_noise",),
        "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    )

    h3_cond_node = next((n for n in NATIVE_H3_CONDITIONING_CLASSES if n in node_names), None)
    audio_decode_node = next((n for n in ("VAEDecodeAudio", "LTXVAudioVAEDecode") if n in node_names), None)
    audio_save_node = next((n for n in ("SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "VHS_SaveAudio") if n in node_names), None)
    video_save_node = next((n for n in ("VHS_VideoCombine", "SaveVideo", "SaveWEBM") if n in node_names), None)
    has_visual_saver = ("SaveImage" in node_names) or (video_save_node is not None)
    has_vae_decode = "VAEDecode" in node_names
    has_ksampler = "KSampler" in node_names
    has_load_image = "LoadImage" in node_names
    has_clip_text = "CLIPTextEncode" in node_names
    has_minimax_clip_type = "minimax" in [c.lower() for c in clip_types]

    missing_h3_visual: list[str] = []
    if h3_cond_node is None:
        missing_h3_visual.append("MiniMaxH3ImageToVideo node (requires ComfyUI with native comfy_extras/nodes_minimax_h3.py)")
    if not has_h3_unet:
        missing_h3_visual.append("MiniMax H3 diffusion checkpoint (minimax_h3_fl2va*.safetensors in models/diffusion_models)")
    if not has_h3_clip:
        missing_h3_visual.append("MiniMax H3 Qwen3-VL text encoder (qwen3vl_32b_minimax_h3* in models/text_encoders)")
    if not has_minimax_clip_type:
        missing_h3_visual.append("CLIPLoader type='minimax' support")
    if not has_h3_vid_vae:
        missing_h3_visual.append("MiniMax H3 video VAE (minimax_h3_video_vae*.safetensors in models/vae)")
    for req_core, flag in (
        ("VAEDecode", has_vae_decode),
        ("KSampler", has_ksampler),
        ("LoadImage", has_load_image),
        ("CLIPTextEncode", has_clip_text),
        ("SaveImage/SaveVideo", has_visual_saver),
    ):
        if not flag:
            missing_h3_visual.append(f"{req_core} node")

    missing_h3_audio: list[str] = []
    if not has_h3_aud_vae:
        missing_h3_audio.append("MiniMax H3 audio VAE (minimax_h3_audio_vae*.safetensors in models/vae)")
    if audio_decode_node is None:
        missing_h3_audio.append("VAEDecodeAudio node")
    if audio_save_node is None and video_save_node != "VHS_VideoCombine":
        missing_h3_audio.append("SaveAudio (or VHS_VideoCombine) node")

    h3_visual_ready = bool(reachable and len(missing_h3_visual) == 0)
    h3_audio_ready = bool(h3_visual_ready and len(missing_h3_audio) == 0)

    return {
        "comfy_reachable": reachable,
        "object_info": obj_info if reachable else {},
        "wan2_2_ready": bool(reachable and has_wan and "WanImageToVideo" in node_names),
        "minimax_h3_ready": h3_visual_ready,
        "minimax_h3_audio_ready": h3_audio_ready,
        "ltx_video_ready": bool(reachable and has_ltx_ckpt and has_ltx_clip and "LTXVImgToVideo" in node_names),
        "missing_components": {
            "minimax_h3_visual": missing_h3_visual,
            "minimax_h3_audio": missing_h3_audio,
        },
        "detected_nodes": {
            "h3_conditioning": h3_cond_node,
            "h3_sigma_shift": "MiniMaxH3SigmaShift" if "MiniMaxH3SigmaShift" in node_names else None,
            "lora_loader_model_only": "LoraLoaderModelOnly" if "LoraLoaderModelOnly" in node_names else None,
            "h3_preferred_sampler": "res_multistep" if "res_multistep" in ksampler_samplers else "euler",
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
            "minimax_h3_turbo_lora": h3_turbo_lora if has_h3_turbo_lora else None,
            "has_h3_unet": has_h3_unet,
            "has_h3_clip": has_h3_clip,
            "has_h3_video_vae": has_h3_vid_vae,
            "has_h3_audio_vae": has_h3_aud_vae,
            "has_h3_turbo_lora": has_h3_turbo_lora,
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
    pos_set, neg_set = _trace_conditioning_roles(graph)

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
            elif nid in pos_set or "pos" in title or not neg_set:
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

    frame_out_node = (
        str(ov.get("frame_output_node") or ov.get("video_output_node") or "")
        or (video_savers[0] if len(video_savers) == 1 and not image_savers else (image_savers[0] if len(image_savers) == 1 and not video_savers else ""))
    ) or None
    audio_out_node = (
        str(ov.get("audio_output_node") or "")
        or (audio_savers[0] if len(set(audio_savers)) == 1 else "")
    ) or None

    explicit_src_fps: float | None = None
    if ov.get("source_fps") is not None:
        val_fps = float(ov["source_fps"])
        if val_fps <= 0.0 or val_fps > 240.0:
            raise ValueError(f"Invalid workflow source_fps={val_fps}; must be in (0, 240].")
        explicit_src_fps = round(val_fps, 4)

    graph_fps_cands: set[float] = set()
    for node in graph.values():
        inps = node.get("inputs") or {}
        for fk in ("frame_rate", "fps"):
            fv = inps.get(fk)
            if isinstance(fv, (int, float)) and not isinstance(fv, bool) and 0.5 <= float(fv) <= 240.0:
                graph_fps_cands.add(round(float(fv), 4))
    inferred_graph_fps = next(iter(graph_fps_cands)) if len(graph_fps_cands) == 1 else None

    raw_dump = json.dumps(graph)
    placeholders = sorted(set(TOKEN_INLINE_RE.findall(raw_dump)))

    return {
        "node_count": len(graph),
        "start_image_node": start_node,
        "end_image_node": end_node,
        "prompt_node": pos_node,
        "negative_node": neg_node,
        "frame_output_node": frame_out_node,
        "audio_output_node": audio_out_node,
        "source_fps": explicit_src_fps,
        "inferred_graph_fps": inferred_graph_fps,
        "sampler_nodes": sampler_nodes,
        "frame_length_nodes": frame_nodes,
        "image_savers": image_savers,
        "video_savers": video_savers,
        "audio_savers": sorted(set(audio_savers)),
        "outputs_synced_audio": bool(audio_savers),
        "placeholders": placeholders,
    }


def _prune_optional_end_image_node(graph: dict[str, dict[str, Any]], end_node_id: str) -> None:
    """Detach optional `last_frame`/`end_image` links and remove unused `end_image_node` in 1-image I2V mode."""
    target = str(end_node_id)
    if target not in graph:
        return
    still_referenced = False
    optional_end_keys = {"last_frame", "end_image", "image_end", "last_image"}
    for nid, node in graph.items():
        if nid == target:
            continue
        inps = node.get("inputs") or {}
        for k in list(inps.keys()):
            val = inps[k]
            if isinstance(val, list) and len(val) >= 1 and str(val[0]) == target:
                if k in optional_end_keys or str(node.get("class_type") or "") in OMNI_CONDITIONING_CLASSES:
                    inps.pop(k, None)
                else:
                    still_referenced = True
    if not still_referenced:
        graph.pop(target, None)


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
    pre_report = inspect_workflow_bindings(validated, bindings_override=bindings_override)

    # In 1-image I2V mode (`end_uploaded is None`), detach optional `last_frame` & prune dedicated `end_image_node`
    work_graph = copy.deepcopy(validated)
    if end_uploaded is None and pre_report.get("end_image_node"):
        _prune_optional_end_image_node(work_graph, str(pre_report["end_image_node"]))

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
    graph: dict[str, dict[str, Any]] = _apply_token_map(work_graph, tokens, used_tokens)
    report = inspect_workflow_bindings(graph, bindings_override=bindings_override)

    if "START_IMAGE" not in used_tokens and "FIRST_FRAME" not in used_tokens and report["start_image_node"]:
        sn = graph.get(str(report["start_image_node"]))
        if sn and isinstance(sn.get("inputs"), dict) and "image" in sn["inputs"]:
            sn["inputs"]["image"] = start_uploaded

    if end_uploaded is not None and "END_IMAGE" not in used_tokens and "LAST_FRAME" not in used_tokens and report["end_image_node"]:
        en = graph.get(str(report["end_image_node"]))
        if en and isinstance(en.get("inputs"), dict) and "image" in en["inputs"]:
            en["inputs"]["image"] = end_uploaded

    if "PROMPT" not in used_tokens and "POSITIVE_PROMPT" not in used_tokens and report["prompt_node"]:
        pn = graph.get(str(report["prompt_node"]))
        if pn and isinstance(pn.get("inputs"), dict):
            pin = pn["inputs"]
            for field in ("prompt", "text", "positive"):
                if isinstance(pin.get(field), str):
                    existing = pin[field]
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

    w32 = _round_multiple(width, 32, 256, 1536)
    h32 = _round_multiple(height, 32, 256, 1536)
    if "WIDTH" not in used_tokens and "HEIGHT" not in used_tokens:
        for node in graph.values():
            inps = node.get("inputs") or {}
            if isinstance(inps.get("width"), int) and isinstance(inps.get("height"), int):
                inps["width"] = w32
                inps["height"] = h32
    else:
        for node in graph.values():
            inps = node.get("inputs") or {}
            if "MiniMaxH3" in str(node.get("class_type") or ""):
                if isinstance(inps.get("width"), int):
                    inps["width"] = _round_multiple(inps["width"], 32, 32, 2560)
                if isinstance(inps.get("height"), int):
                    inps["height"] = _round_multiple(inps["height"], 32, 32, 2560)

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
    source_fps: float | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and persist a reusable ComfyUI API video workflow under `output/_video_workflows/<id>.json`."""
    wid = validate_workflow_id(workflow_id)
    clean_graph = validate_comfy_api_graph(raw_graph)
    eff_bindings = dict(bindings or {})
    if source_fps is not None:
        sf = float(source_fps)
        if sf <= 0.0 or sf > 240.0:
            raise ValueError(f"Invalid source_fps={source_fps}; expected (0, 240].")
        eff_bindings["source_fps"] = round(sf, 4)
    binding_report = inspect_workflow_bindings(clean_graph, bindings_override=eff_bindings)
    root = custom_workflows_root(output_root)
    root.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": wid,
        "name": str(name or wid).strip()[:80],
        "description": str(description or "").strip()[:300],
        "bindings": eff_bindings,
        "source_fps": eff_bindings.get("source_fps"),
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
        raw_bindings = raw.get("bindings") if isinstance(raw.get("bindings"), dict) else {}
        if not raw.get("binding_report"):
            raw["binding_report"] = inspect_workflow_bindings(raw["prompt"], bindings_override=raw_bindings)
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
        else {"comfy_reachable": False, "detected_nodes": {}, "resolved_models": {}, "missing_components": {}}
    )
    public_caps = {k: v for k, v in caps.items() if k != "object_info"}
    presets = [
        {
            "backend": "wan2.2",
            "label": "Wan 2.2 14B (Two-Phase Default)",
            "supports_flf2v": True,
            "supports_synced_audio": False,
            "license_note": "Wan base model: Apache 2.0. Check the conversions and adapters used for this video.",
            "ready": bool(caps.get("wan2_2_ready", False)),
        },
        {
            "backend": "minimax_h3",
            "label": "MiniMax H3 (Video + Synced Stereo Audio)",
            "supports_flf2v": True,
            "supports_synced_audio": True,
            "license_note": "MiniMax H3 open-weights license — verify regional/commercial terms",
            "ready": bool(caps.get("minimax_h3_ready", False)),
            "audio_ready": bool(caps.get("minimax_h3_audio_ready", False)),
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
                    "binding_report": doc.get("binding_report") or inspect_workflow_bindings(doc["prompt"], bindings_override=doc.get("bindings")),
                    "updated_at": doc.get("updated_at"),
                })
                seen.add(wid)
            except Exception:
                continue

    return {
        "ok": True,
        "backends": presets,
        "custom_workflows": templates,
        "capabilities": public_caps,
    }


# ---------------------------------------------------------------------------
# Built-In MiniMax H3 (Official Native `MiniMaxH3ImageToVideo` + Audio) & LTX-Video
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
    """Build an official native ComfyUI MiniMax H3 (`MiniMaxH3ImageToVideo`) I2V/FL2VA + Stereo Audio graph."""
    ov = dict(model_overrides or {})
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
        return g, {
            "backend": "minimax_h3",
            "mode": f"template:{override_id}",
            "length": h3_len_ov,
            "source_fps": 24.0,
            "binding": rep,
        }

    caps = capabilities or {"detected_nodes": {}, "resolved_models": {}}
    det_nodes = caps.get("detected_nodes") or {}
    res_models = caps.get("resolved_models") or {}

    unet_name = str(ov.get("unet_name") or res_models.get("minimax_h3_unet") or "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    clip_name = str(ov.get("clip_name") or res_models.get("minimax_h3_clip") or "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    vid_vae_name = str(ov.get("video_vae_name") or res_models.get("minimax_h3_video_vae") or "minimax_h3_video_vae_int8_convrot.safetensors")
    aud_vae_name = str(ov.get("audio_vae_name") or res_models.get("minimax_h3_audio_vae") or "minimax_h3_audio_vae_fp32.safetensors")
    turbo_lora_name = str(ov.get("turbo_lora_name") or res_models.get("minimax_h3_turbo_lora") or "").strip()

    w32 = _round_multiple(width, 32, 384, 1344)
    h32 = _round_multiple(height, 32, 384, 1344)
    h3_len = snap_minimax_h3_frames(frames, target_frames=target_frames, fps=fps)
    use_turbo_lora = bool(
        turbo_lora_name
        and det_nodes.get("lora_loader_model_only") == "LoraLoaderModelOnly"
        and int(steps or 8) <= 12
    )
    if use_turbo_lora:
        eff_steps = 4 if "4step" in turbo_lora_name.lower() else max(6, min(10, int(steps or 8)))
    elif caps.get("comfy_reachable") and not turbo_lora_name and int(steps or 0) < 12:
        # Without the 4/8-step Turbo LoRA installed on a live ComfyUI server, base H3 requires ~20 steps
        eff_steps = 20
    else:
        eff_steps = max(4, int(steps or 8))
    eff_cfg = float(cfg if cfg is not None else 1.0)
    sampler_name = str(ov.get("sampler_name") or det_nodes.get("h3_preferred_sampler") or "euler")

    # Official native `MiniMaxH3ImageToVideo` handles BOTH 1-frame I2V and 2-frame FL2VA (`first_frame` + `last_frame`)
    cond_class = str(ov.get("conditioning_class") or det_nodes.get("h3_conditioning") or "MiniMaxH3ImageToVideo")
    use_gguf = unet_name.lower().endswith(".gguf") and bool(det_nodes.get("gguf_loader"))
    unet_loader_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_name}}
        if use_gguf
        else {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}}
    )

    _cam_cues = ("stationary camera", "orthographic", "camera pan", "camera orbit", "cinematic camera")
    eff_prompt_text = (
        prompt_text
        if (bool(ov.get("raw_prompt")) or any(c in prompt_text.lower() for c in _cam_cues))
        else (
            "Locked orthographic 2D game sprite view, stationary camera, keep character in its exact original 2D facing plane "
            f"with zero camera rotation or turn toward viewer: {prompt_text}"
        )
    )
    eff_neg_text = negative_text or ""
    if "turning toward camera" not in eff_neg_text.lower():
        eff_neg_text = (
            f"{eff_neg_text}, 3D camera orbit, turning toward camera, perspective shift"
            if eff_neg_text
            else "3D camera orbit, turning toward camera, perspective shift"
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
            "inputs": {"text": eff_neg_text, "clip": ["2", 0]},
        },
    }

    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": eff_prompt_text,
        "width": w32,
        "height": h32,
        "length": h3_len,
    }
    if cond_class == "MiniMaxH3ReferenceToVideo":
        cond_inputs["prompt"] = f"<Picture 1> {prompt_text}" if "<Picture 1>" not in prompt_text else prompt_text
        cond_inputs["ref_image_size"] = "match"
        cond_inputs["ref_image_1"] = ["4", 0]
    else:
        cond_inputs["first_frame"] = ["4", 0]
        if end_uploaded:
            graph["6"] = {"class_type": "LoadImage", "inputs": {"image": end_uploaded}}
            cond_inputs["last_frame"] = ["6", 0]

    graph["7"] = {"class_type": cond_class, "inputs": cond_inputs}

    model_cursor: list[Any] = ["1", 0]
    if use_turbo_lora:
        graph["15"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_cursor, "lora_name": turbo_lora_name, "strength_model": 1.0},
        }
        model_cursor = ["15", 0]

    if det_nodes.get("h3_sigma_shift") == "MiniMaxH3SigmaShift" or not caps.get("comfy_reachable"):
        graph["8"] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": model_cursor, "shift_video": 12.0, "shift_audio": 3.0},
        }
        model_ref: list[Any] = ["8", 0]
    else:
        model_ref = model_cursor

    graph["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": int(seed),
            "steps": eff_steps,
            "cfg": eff_cfg,
            "sampler_name": sampler_name,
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

    bindings_out: dict[str, Any] = {"frame_output_node": "11"}
    audio_wired = False
    if sync_audio:
        aud_dec_cls = det_nodes.get("audio_decode") or ("VAEDecodeAudio" if not caps.get("comfy_reachable") else None)
        aud_save_cls = det_nodes.get("audio_save") or ("SaveAudio" if not caps.get("comfy_reachable") else None)
        vid_save_cls = det_nodes.get("video_save")
        if aud_dec_cls and (aud_save_cls or vid_save_cls == "VHS_VideoCombine"):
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
                bindings_out["audio_output_node"] = "14"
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
                bindings_out["audio_output_node"] = "14"
                audio_wired = True

    meta = {
        "backend": "minimax_h3",
        "conditioning_class": cond_class,
        "unet_name": unet_name,
        "clip_name": clip_name,
        "video_vae_name": vid_vae_name,
        "audio_vae_name": aud_vae_name if audio_wired else None,
        "turbo_lora_name": turbo_lora_name if use_turbo_lora else None,
        "sampler_name": sampler_name,
        "steps": eff_steps,
        "audio_wired": audio_wired,
        "width": w32,
        "height": h32,
        "length": h3_len,
        "source_fps": 24.0,
        "binding": bindings_out,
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
        "binding": {"frame_output_node": "10"},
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
    source_fps: float | None = None,
    workflow_id: str = "",
    custom_workflow: dict[str, Any] | None = None,
    workflow_bindings: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    output_root: Path | None = None,
    object_info_override: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build and schema-validate a ComfyUI prompt dict for `minimax_h3`, `ltx_video`, or `custom_workflow`."""
    norm_backend = normalize_video_backend(backend)
    if source_fps is not None and (float(source_fps) <= 0.0 or float(source_fps) > 240.0):
        raise ValueError(f"Invalid source_fps={source_fps}; must be between 0 and 240.")
    if norm_backend == "wan2.2-5b":
        from studio_runtime import laptop_models
        from studio_runtime.lite_wan import build_lite_wan_prompt

        if end_uploaded or workflow_id or custom_workflow or workflow_bindings or model_overrides:
            raise ValueError("Wan 2.2 5B accepts a single start image and uses the Studio Lite workflow.")
        work_w, work_h = laptop_models.wan_image_size(width, height)
        frame_count = min(17, max(5, 1 + 4 * ((frames - 1) // 4)))
        native_fps = 24.0
        graph = build_lite_wan_prompt(prompt_text, seed, start_image=start_uploaded, negative=negative_text,
                                      width=work_w, height=work_h, frames=frame_count, steps=20, fps=native_fps,
                                      filename_prefix=output_prefix, save_frames=True,
                                      cuda_decode=laptop_models.wan_cuda_decode())
        return graph, {"backend": norm_backend, "source_fps": native_fps, "binding": {"source_fps": native_fps}}
    caps = probe_comfy_video_capabilities(base_url, object_info_override=object_info_override)
    obj_info = caps.get("object_info") if isinstance(caps.get("object_info"), dict) else {}

    if norm_backend == "custom_workflow":
        doc_src_fps: float | None = None
        if custom_workflow is not None:
            raw_graph = custom_workflow
            eff_bindings = dict(workflow_bindings or {})
            wf_source = "inline_json"
        elif workflow_id:
            doc = load_custom_workflow_doc(workflow_id, output_root=output_root)
            raw_graph = doc["prompt"]
            eff_bindings = {**(doc.get("bindings") or {}), **(workflow_bindings or {})}
            if doc.get("source_fps") is not None:
                doc_src_fps = float(doc["source_fps"])
            wf_source = f"saved:{workflow_id}"
        else:
            raise ValueError(
                "video_backend='custom_workflow' requires either `video_workflow_id` (a saved/bundled template) "
                "or an inline `custom_workflow` ComfyUI API JSON object."
            )
        if source_fps is not None:
            eff_bindings["source_fps"] = float(source_fps)
        elif doc_src_fps is not None and "source_fps" not in eff_bindings:
            eff_bindings["source_fps"] = doc_src_fps

        token_fps = int(round(float(eff_bindings.get("source_fps") or fps or 24)))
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
            fps=token_fps,
            output_prefix=output_prefix,
            bindings_override=eff_bindings,
        )
        if caps.get("comfy_reachable") and obj_info:
            errs = validate_graph_against_comfy_schema(graph, obj_info, check_combos=True)
            if errs:
                raise RuntimeError(
                    f"Custom workflow failed ComfyUI `/object_info` schema validation before submission: {'; '.join(errs[:4])}"
                )
        # Do NOT hardcode 24.0 here: video containers provide their own actual FPS/timestamps on decode,
        # while PNG sequences require explicit `source_fps` (`eff_bindings['source_fps']`).
        explicit_seq_fps = bind_rep.get("source_fps")
        return graph, {
            "backend": "custom_workflow",
            "workflow_source": wf_source,
            "binding": bind_rep,
            "source_fps": float(explicit_seq_fps) if explicit_seq_fps is not None else None,
            "inferred_graph_fps": bind_rep.get("inferred_graph_fps"),
        }

    if norm_backend == "minimax_h3":
        ov = dict(model_overrides or {})
        has_override_tpl = bool(
            workflow_id
            or ov.get("workflow_id")
            or (custom_workflows_root(output_root) / "minimax_h3_override.json").is_file()
        )
        if workflow_id and not ov.get("workflow_id"):
            ov["workflow_id"] = workflow_id

        if caps.get("comfy_reachable") and not has_override_tpl:
            missing_vis = list((caps.get("missing_components") or {}).get("minimax_h3_visual") or [])
            missing_aud = list((caps.get("missing_components") or {}).get("minimax_h3_audio") or [])
            # Allow explicit model filename overrides only when that filename is actually installed in ComfyUI
            if ov.get("unet_name"):
                avail_u = {
                    *_extract_combo_choices(obj_info, "UNETLoader", "unet_name"),
                    *_extract_combo_choices(obj_info, "UnetLoaderGGUF", "unet_name"),
                }
                if not avail_u or str(ov["unet_name"]) in avail_u:
                    missing_vis = [m for m in missing_vis if "diffusion checkpoint" not in m]
            if ov.get("clip_name"):
                avail_c = set(_extract_combo_choices(obj_info, "CLIPLoader", "clip_name"))
                if not avail_c or str(ov["clip_name"]) in avail_c:
                    missing_vis = [m for m in missing_vis if "text encoder" not in m]
            if ov.get("video_vae_name"):
                avail_v = set(_extract_combo_choices(obj_info, "VAELoader", "vae_name"))
                if not avail_v or str(ov["video_vae_name"]) in avail_v:
                    missing_vis = [m for m in missing_vis if "video VAE" not in m]
            if ov.get("audio_vae_name"):
                avail_v = set(_extract_combo_choices(obj_info, "VAELoader", "vae_name"))
                if not avail_v or str(ov["audio_vae_name"]) in avail_v:
                    missing_aud = [m for m in missing_aud if "audio VAE" not in m]

            req_missing = [*missing_vis, *(missing_aud if sync_audio else [])]
            if req_missing:
                raise RuntimeError(
                    "MiniMax H3 setup is incomplete on ComfyUI before submission — missing: "
                    + "; ".join(req_missing)
                    + ". Install the missing models/nodes in ComfyUI (or pass sync_audio=False if running without the audio VAE)."
                )

        graph, meta = build_minimax_h3_workflow(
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
        if caps.get("comfy_reachable") and obj_info:
            errs = validate_graph_against_comfy_schema(graph, obj_info, check_combos=True)
            if errs:
                raise RuntimeError(
                    f"MiniMax H3 workflow failed ComfyUI `/object_info` schema validation: {'; '.join(errs[:4])}"
                )
        return graph, meta

    if norm_backend == "ltx_video":
        if caps.get("comfy_reachable") and not caps.get("ltx_video_ready") and not (model_overrides or {}).get("ckpt_name"):
            raise RuntimeError(
                "LTX-Video selected, but ComfyUI `/object_info` did not report `LTXVImgToVideo`, checkpoint, and text encoder."
            )
        graph, meta = build_ltx_video_workflow(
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
        if caps.get("comfy_reachable") and obj_info:
            errs = validate_graph_against_comfy_schema(graph, obj_info, check_combos=True)
            if errs:
                raise RuntimeError(f"LTX-Video workflow failed ComfyUI schema validation: {'; '.join(errs[:4])}")
        return graph, meta

    raise ValueError(f"Backend {norm_backend!r} should be executed by the built-in Wan 2.2 runner.")


# ---------------------------------------------------------------------------
# Deterministic Output Collector (H3-02) & Shared Frame-to-Audio WSOLA Retimer (H3-01)
# ---------------------------------------------------------------------------

def _comfy_view_bytes(base_url: str, item_info: dict[str, Any]) -> bytes:
    params = urllib.parse.urlencode({
        "filename": item_info["filename"],
        "subfolder": item_info.get("subfolder", ""),
        "type": item_info.get("type", "output"),
    })
    return _http_get_bytes(f"{str(base_url).rstrip('/')}/view?{params}", timeout=180.0)


def _parse_ffprobe_rate(raw_rate: Any) -> float | None:
    s = str(raw_rate or "").strip()
    if not s or s in ("0/0", "N/A"):
        return None
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0.0 and num > 0.0:
                val = num / den
                return val if 0.5 <= val <= 240.0 else None
        except ValueError:
            return None
    try:
        val = float(s)
        return val if 0.5 <= val <= 240.0 else None
    except ValueError:
        return None


def probe_video_stream_timing(video_path: Path, *, hard_limit: int = 1800) -> dict[str, Any]:
    """Read actual container FPS, per-frame presentation timestamps (`pts_time`), and duration from a video file."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate,avg_frame_rate,duration",
                "-show_entries", "frame=best_effort_timestamp_time,pkt_pts_time",
                "-of", "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                info = json.loads(proc.stdout)
                streams = info.get("streams") or []
                st0 = streams[0] if streams and isinstance(streams[0], dict) else {}
                fps_avg = _parse_ffprobe_rate(st0.get("avg_frame_rate"))
                fps_r = _parse_ffprobe_rate(st0.get("r_frame_rate"))
                fps_det = fps_avg or fps_r
                pts_list: list[float] = []
                for fr_obj in (info.get("frames") or [])[:hard_limit]:
                    if not isinstance(fr_obj, dict):
                        continue
                    ts_raw = fr_obj.get("best_effort_timestamp_time")
                    if ts_raw in (None, "", "N/A"):
                        ts_raw = fr_obj.get("pkt_pts_time")
                    if ts_raw not in (None, "", "N/A"):
                        pts_list.append(max(0.0, float(ts_raw)))
                dur_raw = st0.get("duration")
                dur_s = float(dur_raw) if dur_raw not in (None, "", "N/A") and float(dur_raw) > 0.0 else None
                if fps_det is None and len(pts_list) >= 2 and pts_list[-1] > pts_list[0]:
                    fps_det = float(len(pts_list) - 1) / float(pts_list[-1] - pts_list[0])
                if fps_det is not None or pts_list:
                    return {
                        "source_fps": round(float(fps_det), 6) if fps_det else None,
                        "frame_timestamps_s": pts_list if len(pts_list) >= 2 else None,
                        "duration_s": round(float(dur_s), 6) if dur_s else None,
                        "timing_source": "ffprobe",
                    }
            except Exception:
                pass

    try:
        import cv2  # noqa: PLC0415

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return {}
            fps_cv = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps_valid = fps_cv if 0.5 <= fps_cv <= 240.0 else None
            pos_s: list[float] = []
            count = 0
            while count < hard_limit:
                msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                pos_s.append(max(0.0, msec / 1000.0))
                count += 1
            if count == 0:
                return {}
            # Use POS_MSEC timestamps if strictly increasing; otherwise construct exact constant-rate grid from `fps_valid`
            has_real_pts = len(pos_s) >= 2 and all(pos_s[i + 1] > pos_s[i] + 1e-6 for i in range(len(pos_s) - 1))
            if not has_real_pts and fps_valid:
                pos_s = [float(i) / float(fps_valid) for i in range(count)]
                has_real_pts = len(pos_s) >= 2
            if fps_valid is None and has_real_pts and pos_s[-1] > pos_s[0]:
                fps_valid = float(len(pos_s) - 1) / float(pos_s[-1] - pos_s[0])
            dur_est = (
                (pos_s[-1] + (pos_s[-1] - pos_s[0]) / float(max(1, len(pos_s) - 1)))
                if has_real_pts and len(pos_s) >= 2
                else ((float(count) / float(fps_valid)) if fps_valid else None)
            )
            if fps_valid or has_real_pts:
                return {
                    "source_fps": round(float(fps_valid), 6) if fps_valid else None,
                    "frame_timestamps_s": pos_s if has_real_pts else None,
                    "duration_s": round(float(dur_est), 6) if dur_est else None,
                    "timing_source": "opencv_videocapture",
                }
        finally:
            cap.release()
    except ImportError:
        pass
    return {}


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
    """Convert a standalone `.wav`/`.flac`/`.ogg`/`.mp3` or demux an `.mp4`/`.webm` audio stream to 16-bit PCM WAV."""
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
        return None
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
        "duration_s": round(float(arr.shape[0]) / float(max(1, sr)), 4),
        "peak_dbfs": round(audio_post.linear_to_db(peak), 2),
        "rms_dbfs": round(audio_post.linear_to_db(rms), 2),
    }


def _upstream_ancestors(graph: dict[str, dict[str, Any]], start_nid: str, max_depth: int = 8) -> set[str]:
    visited: set[str] = set()

    def _walk(nid: str, depth: int) -> None:
        if depth > max_depth or nid in visited or nid not in graph:
            return
        visited.add(nid)
        inps = graph[nid].get("inputs") or {}
        for v in inps.values():
            if isinstance(v, list) and len(v) >= 1:
                _walk(str(v[0]), depth + 1)

    _walk(str(start_nid), 0)
    return visited


def _is_preview_image_node(nid: str, class_type: str, img_items: list[dict[str, Any]]) -> bool:
    if not img_items:
        return True
    if class_type == "PreviewImage" or "Preview" in class_type:
        return True
    if all(str(it.get("type") or "").lower() == "temp" for it in img_items):
        return True
    if len(img_items) == 1:
        fn = str(img_items[0].get("filename") or "").lower()
        if "preview" in nid.lower() or "preview" in fn or "temp" in fn:
            return True
    return False


def collect_comfy_video_and_audio_outputs(
    base_url: str,
    history_entry: dict[str, Any],
    raw_frames_dir: Path,
    *,
    sync_audio: bool = True,
    audio_stage_path: Path | None = None,
    view_fetcher: Any = None,
    prompt_graph: dict[str, dict[str, Any]] | None = None,
    bindings: dict[str, Any] | None = None,
    source_fps: float | None = None,
    backend_name: str = "",
) -> dict[str, Any]:
    """Deterministically select animation output node + paired soundtrack from ComfyUI `/history` (H3-02).

    - Never concatenates `images` across unrelated nodes.
    - Never lets a `PreviewImage` / single preview PNG override an actual video output or `SaveImage` sequence.
    - Rejects ambiguous multi-video, multi-sequence, or unpairable multi-audio outputs unless explicitly bound.
    """
    fetch_fn = view_fetcher or (lambda info: _comfy_view_bytes(base_url, info))
    outputs = history_entry.get("outputs") or {}
    g_map = prompt_graph or {}
    b_map = bindings or {}

    per_node_videos: dict[str, list[dict[str, Any]]] = {}
    per_node_images: dict[str, list[dict[str, Any]]] = {}
    per_node_is_preview: dict[str, bool] = {}
    per_node_audios: dict[str, list[dict[str, Any]]] = {}

    for raw_nid, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        nid = str(raw_nid)
        ctype = str((g_map.get(nid) or {}).get("class_type") or "")
        vids: list[dict[str, Any]] = []
        imgs: list[dict[str, Any]] = []
        auds: list[dict[str, Any]] = []

        for im_info in node_out.get("images") or []:
            if isinstance(im_info, dict) and im_info.get("filename"):
                fn_low = str(im_info["filename"]).lower()
                if fn_low.endswith((".mp4", ".webm", ".mov", ".mkv")):
                    vids.append(im_info)
                else:
                    imgs.append(im_info)
        for key in ("gifs", "videos", "video"):
            for vid_info in node_out.get(key) or []:
                if isinstance(vid_info, dict) and vid_info.get("filename"):
                    vids.append(vid_info)
        for aud_info in node_out.get("audio") or []:
            if isinstance(aud_info, dict) and aud_info.get("filename"):
                auds.append(aud_info)

        if vids and not all(str(v.get("type") or "").lower() == "temp" and "Preview" in ctype for v in vids):
            per_node_videos[nid] = vids
        if imgs:
            per_node_images[nid] = imgs
            per_node_is_preview[nid] = _is_preview_image_node(nid, ctype, imgs)
        if auds and not all(str(a.get("type") or "").lower() == "temp" and "Preview" in ctype for a in auds):
            per_node_audios[nid] = auds

    explicit_frame_nid = str(b_map.get("frame_output_node") or b_map.get("video_output_node") or "").strip()
    selected_frame_nid = ""
    selected_frame_kind = ""  # "video_stream" | "images"
    companion_mux_video_nid: str | None = None

    if explicit_frame_nid:
        if explicit_frame_nid in per_node_videos:
            selected_frame_nid = explicit_frame_nid
            selected_frame_kind = "video_stream"
        elif explicit_frame_nid in per_node_images:
            selected_frame_nid = explicit_frame_nid
            selected_frame_kind = "images"
        else:
            raise ValueError(
                f"Bound frame_output_node {explicit_frame_nid!r} produced no visual outputs in ComfyUI history "
                f"(available output nodes: {sorted(outputs.keys())})."
            )
    else:
        video_nids = sorted(per_node_videos.keys())
        seq_img_nids = sorted(nid for nid, imgs in per_node_images.items() if not per_node_is_preview.get(nid, False) and len(imgs) >= 2)
        single_img_nids = sorted(nid for nid, imgs in per_node_images.items() if not per_node_is_preview.get(nid, False) and len(imgs) == 1)

        if len(video_nids) > 1:
            raise ValueError(
                f"Ambiguous ComfyUI outputs: multiple video saver nodes returned clips ({video_nids}). "
                f"Set workflow_bindings['frame_output_node'] to choose the target animation output."
            )
        if len(video_nids) == 1 and len(seq_img_nids) >= 1:
            vid_nid = video_nids[0]
            # Disambiguate ONLY if prompt_graph proves SaveImage and VideoCombine share the exact same `images` input link
            same_upstream = False
            if len(seq_img_nids) == 1 and g_map:
                seq_in = ((g_map.get(seq_img_nids[0]) or {}).get("inputs") or {}).get("images")
                vid_in = ((g_map.get(vid_nid) or {}).get("inputs") or {}).get("images")
                if isinstance(seq_in, list) and seq_in == vid_in:
                    same_upstream = True
            if same_upstream:
                selected_frame_nid = seq_img_nids[0]
                selected_frame_kind = "images"
                companion_mux_video_nid = vid_nid
            else:
                raise ValueError(
                    f"Ambiguous ComfyUI outputs: found both SaveImage sequence on node {seq_img_nids[0]!r} and "
                    f"video clip on node {vid_nid!r}. Set workflow_bindings['frame_output_node'] to select one."
                )
        elif len(video_nids) == 1:
            selected_frame_nid = video_nids[0]
            selected_frame_kind = "video_stream"
        elif len(seq_img_nids) > 1:
            raise ValueError(
                f"Ambiguous ComfyUI outputs: multiple SaveImage sequence nodes returned frames ({seq_img_nids}). "
                f"Set workflow_bindings['frame_output_node'] to choose the target animation output."
            )
        elif len(seq_img_nids) == 1:
            selected_frame_nid = seq_img_nids[0]
            selected_frame_kind = "images"
        elif len(single_img_nids) == 1:
            selected_frame_nid = single_img_nids[0]
            selected_frame_kind = "images"
        elif len(single_img_nids) > 1:
            raise ValueError(
                f"Ambiguous ComfyUI outputs across image nodes {single_img_nids}; set workflow_bindings['frame_output_node']."
            )
        else:
            raise RuntimeError(
                "ComfyUI workflow completed without returning any non-preview `images`, `gifs`, or `videos` animation outputs."
            )

    # Resolve paired audio node BEFORE writing files so ambiguous audio fails cleanly up front
    explicit_aud_nid = str(b_map.get("audio_output_node") or "").strip()
    selected_audio_nid: str | None = None
    selected_audio_kind = ""  # "audio_file" | "muxed_video"

    if sync_audio and audio_stage_path is not None:
        if explicit_aud_nid:
            if explicit_aud_nid in per_node_audios:
                selected_audio_nid = explicit_aud_nid
                selected_audio_kind = "audio_file"
            elif explicit_aud_nid in per_node_videos:
                selected_audio_nid = explicit_aud_nid
                selected_audio_kind = "muxed_video"
            else:
                raise ValueError(
                    f"Bound audio_output_node {explicit_aud_nid!r} produced no audio or muxed video output in ComfyUI history."
                )
        else:
            aud_nids = sorted(per_node_audios.keys())
            if len(aud_nids) == 1:
                selected_audio_nid = aud_nids[0]
                selected_audio_kind = "audio_file"
            elif len(aud_nids) > 1:
                # Pair via shared upstream sampler/conditioning ancestor in prompt_graph when unambiguous
                paired: list[str] = []
                if g_map and selected_frame_nid in g_map:
                    vis_anc = _upstream_ancestors(g_map, selected_frame_nid) - {selected_frame_nid}
                    sampler_anc = {a for a in vis_anc if str((g_map.get(a) or {}).get("class_type") or "") in SAMPLER_CLASSES or "Sampler" in str((g_map.get(a) or {}).get("class_type") or "")}
                    for anid in aud_nids:
                        aud_anc = _upstream_ancestors(g_map, anid)
                        if sampler_anc and (aud_anc & sampler_anc):
                            paired.append(anid)
                if len(paired) == 1:
                    selected_audio_nid = paired[0]
                    selected_audio_kind = "audio_file"
                else:
                    raise ValueError(
                        f"Ambiguous ComfyUI audio outputs across nodes {aud_nids}; "
                        f"set workflow_bindings['audio_output_node'] to pair the intended soundtrack."
                    )
            elif selected_frame_kind == "video_stream":
                selected_audio_nid = selected_frame_nid
                selected_audio_kind = "muxed_video"
            elif companion_mux_video_nid is not None:
                selected_audio_nid = companion_mux_video_nid
                selected_audio_kind = "muxed_video"

    raw_frames_dir.mkdir(parents=True, exist_ok=True)
    saved_frames: list[Path] = []
    downloaded_videos: dict[str, Path] = {}
    probed_timing: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        if selected_frame_kind == "images":
            chosen_imgs = per_node_images[selected_frame_nid]
            for idx, finfo in enumerate(chosen_imgs):
                raw_bytes = fetch_fn(finfo)
                fp = raw_frames_dir / f"f_{idx:04d}.png"
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGBA").save(fp, "PNG")
                saved_frames.append(fp)
        else:
            vinfo = per_node_videos[selected_frame_nid][0]
            ext = Path(str(vinfo["filename"])).suffix or ".mp4"
            vpath = tdir / f"vid_{selected_frame_nid}{ext}"
            vpath.write_bytes(fetch_fn(vinfo))
            downloaded_videos[selected_frame_nid] = vpath
            probed_timing = probe_video_stream_timing(vpath)
            decoded = decode_video_file_frames_spanning(vpath, max_frames=None)
            for idx, fr in enumerate(decoded):
                fp = raw_frames_dir / f"f_{idx:04d}.png"
                fr.save(fp, "PNG")
                saved_frames.append(fp)

        audio_meta: dict[str, Any] | None = None
        if sync_audio and audio_stage_path is not None and selected_audio_nid is not None:
            if selected_audio_kind == "audio_file":
                ainfo = per_node_audios[selected_audio_nid][0]
                aext = Path(str(ainfo["filename"])).suffix or ".wav"
                apath = tdir / f"aud_{selected_audio_nid}{aext}"
                apath.write_bytes(fetch_fn(ainfo))
                audio_meta = convert_or_demux_audio_to_pcm_wav(apath, audio_stage_path)
            elif selected_audio_kind == "muxed_video":
                vpath_aud = downloaded_videos.get(selected_audio_nid)
                if vpath_aud is None:
                    vinfo_a = per_node_videos[selected_audio_nid][0]
                    ext_a = Path(str(vinfo_a["filename"])).suffix or ".mp4"
                    vpath_aud = tdir / f"vid_{selected_audio_nid}{ext_a}"
                    vpath_aud.write_bytes(fetch_fn(vinfo_a))
                audio_meta = convert_or_demux_audio_to_pcm_wav(vpath_aud, audio_stage_path)

    explicit_rate = (
        float(source_fps)
        if source_fps is not None
        else (float(b_map["source_fps"]) if b_map.get("source_fps") is not None else None)
    )
    if selected_frame_kind == "video_stream":
        resolved_fps = probed_timing.get("source_fps") or explicit_rate or b_map.get("inferred_graph_fps")
        resolved_pts = probed_timing.get("frame_timestamps_s")
        resolved_src_dur = probed_timing.get("duration_s")
        timing_src = probed_timing.get("timing_source") or ("explicit_source_fps" if explicit_rate else "graph_fps")
    else:
        resolved_pts = None
        resolved_src_dur = None
        if explicit_rate is not None:
            resolved_fps = explicit_rate
            timing_src = "explicit_source_fps"
        elif backend_name in ("minimax_h3", "ltx_video"):
            resolved_fps = 24.0
            timing_src = f"native_{backend_name}_24fps"
        else:
            resolved_fps = None
            timing_src = "unspecified"
            if sync_audio and audio_meta is not None and backend_name == "custom_workflow":
                raise ValueError(
                    "PNG-sequence custom workflow returned synchronized audio without an explicit source frame rate. "
                    "Specify `source_fps` (e.g. `source_fps=30`, `--source-fps 30`, or `workflow_bindings.source_fps`) "
                    "so audio retiming matches the sequence's true rate."
                )

    return {
        "raw_files": saved_frames,
        "frames_count": len(saved_frames),
        "frame_source": selected_frame_kind,
        "selected_frame_node": selected_frame_nid,
        "selected_audio_node": selected_audio_nid,
        "source_fps": float(resolved_fps) if resolved_fps is not None else None,
        "source_frame_timestamps_s": resolved_pts,
        "source_duration_s": float(resolved_src_dur) if resolved_src_dur is not None else None,
        "timing_source": timing_src,
        "audio": audio_meta,
    }


def build_frame_audio_time_map(
    *,
    raw_frame_count: int,
    source_fps: float,
    source_frame_indices: list[int],
    packed_fps: float,
    frame_multipliers: list[float] | None = None,
    source_frame_timestamps_s: list[float] | None = None,
    source_duration_s: float | None = None,
) -> dict[str, Any]:
    """Compute explicit per-frame `[src_start_s, src_end_s] -> [out_start_s, out_end_s]` mapping (H3-01).

    Supports both true per-frame presentation timestamps (`source_frame_timestamps_s`, including VFR clips)
    and constant `source_fps` (e.g. 24, 30, 60 FPS).
    """
    m_out = len(source_frame_indices)
    if m_out <= 0:
        raise ValueError("source_frame_indices must be non-empty")
    n_raw = max(1, int(raw_frame_count), max(source_frame_indices) + 1)
    src_fps = max(1.0, float(source_fps or 24.0))
    out_fps = max(1.0, float(packed_fps or 12.0))

    # Build per-raw-frame `[f_start_s, f_end_s]` table from true container PTS when present, else `r / src_fps`
    use_pts = (
        isinstance(source_frame_timestamps_s, list)
        and len(source_frame_timestamps_s) >= n_raw
        and all(source_frame_timestamps_s[i + 1] >= source_frame_timestamps_s[i] for i in range(n_raw - 1))
    )
    if use_pts:
        pts = [max(0.0, float(source_frame_timestamps_s[i])) for i in range(n_raw)]
        last_dt = (pts[-1] - pts[-2]) if (n_raw >= 2 and pts[-1] > pts[-2] + 1e-6) else 0.0
        if last_dt <= 0.0:
            diffs = [pts[i + 1] - pts[i] for i in range(n_raw - 1) if pts[i + 1] > pts[i] + 1e-6]
            last_dt = float(np.median(diffs)) if diffs else (1.0 / src_fps)
        if source_duration_s is not None and float(source_duration_s) > pts[-1] + 1e-5:
            src_total_s = float(source_duration_s)
        else:
            src_total_s = pts[-1] + last_dt
        raw_starts = pts
        raw_ends = [pts[i + 1] if i + 1 < n_raw else src_total_s for i in range(n_raw)]
        if src_total_s > pts[0] and n_raw >= 1:
            src_fps = round(float(n_raw) / float(src_total_s), 6)
    else:
        src_total_s = float(n_raw) / src_fps
        raw_starts = [float(i) / src_fps for i in range(n_raw)]
        raw_ends = [float(i + 1) / src_fps for i in range(n_raw)]

    raw_centers = [0.5 * (raw_starts[i] + raw_ends[i]) for i in range(n_raw)]

    mults = [
        max(0.05, float(frame_multipliers[i])) if (frame_multipliers and i < len(frame_multipliers)) else 1.0
        for i in range(m_out)
    ]

    src_windows: list[tuple[float, float]] = [(0.0, src_total_s)] * m_out
    is_monotonic = all(source_frame_indices[i] <= source_frame_indices[i + 1] for i in range(m_out - 1))

    idx = 0
    while idx < m_out:
        end_run = idx
        while end_run + 1 < m_out and source_frame_indices[end_run + 1] >= source_frame_indices[end_run]:
            end_run += 1

        if end_run > idx or idx == 0:
            run_len = end_run - idx + 1
            r_first = max(0, min(n_raw - 1, int(source_frame_indices[idx])))
            r_last = max(r_first, min(n_raw - 1, int(source_frame_indices[end_run])))
            bounds = [0.0] * (run_len + 1)
            bounds[0] = raw_starts[r_first]
            bounds[run_len] = raw_ends[r_last]
            for k in range(1, run_len):
                rk_prev = max(0, min(n_raw - 1, int(source_frame_indices[idx + k - 1])))
                rk_cur = max(0, min(n_raw - 1, int(source_frame_indices[idx + k])))
                if rk_cur > rk_prev:
                    bounds[k] = 0.5 * (raw_ends[rk_prev] + raw_starts[rk_cur])
                else:
                    bounds[k] = raw_centers[rk_cur]
            for k in range(1, run_len + 1):
                if bounds[k] < bounds[k - 1]:
                    bounds[k] = bounds[k - 1]
            for k in range(run_len):
                s0, s1 = bounds[k], bounds[k + 1]
                if s1 - s0 < 1e-4:
                    rc = max(0, min(n_raw - 1, int(source_frame_indices[idx + k])))
                    s0, s1 = raw_starts[rc], raw_ends[rc]
                src_windows[idx + k] = (s0, s1)
            idx = end_run + 1
        else:
            r_cur = max(0, min(n_raw - 1, int(source_frame_indices[idx])))
            r_prev = max(0, min(n_raw - 1, int(source_frame_indices[idx - 1])))
            center_s = raw_centers[r_cur]
            half_w = max(0.5 * (raw_ends[r_cur] - raw_starts[r_cur]), 0.5 * abs(raw_centers[r_prev] - center_s))
            s0 = max(0.0, center_s - half_w)
            s1 = min(src_total_s, center_s + half_w)
            src_windows[idx] = (s0, s1)
            idx += 1

    intervals: list[dict[str, Any]] = []
    t_cursor = 0.0
    for i in range(m_out):
        dt = mults[i] / out_fps
        s0, s1 = src_windows[i]
        intervals.append({
            "out_frame": i,
            "raw_frame": int(source_frame_indices[i]),
            "duration_mult": round(mults[i], 6),
            "src_start_s": round(s0, 6),
            "src_end_s": round(s1, 6),
            "out_start_s": round(t_cursor, 6),
            "out_end_s": round(t_cursor + dt, 6),
        })
        t_cursor += dt

    return {
        "raw_frame_count": n_raw,
        "source_fps": src_fps,
        "source_duration_s": round(src_total_s, 6),
        "packed_frame_count": m_out,
        "packed_fps": out_fps,
        "packed_duration_s": round(t_cursor, 6),
        "is_monotonic": is_monotonic,
        "mode": "piecewise_wsola_monotonic" if is_monotonic else "piecewise_wsola_nonmonotonic_remap",
        "intervals": intervals,
    }


def map_source_time_to_output_time(time_map: dict[str, Any], src_time_s: float) -> list[float]:
    """Map a source timestamp `src_time_s` to all corresponding output timestamps (1 for monotonic, 1..2 for ping-pong)."""
    hits: list[float] = []
    t = float(src_time_s)
    intervals = time_map.get("intervals") or []
    for idx, iv in enumerate(intervals):
        s0 = float(iv["src_start_s"])
        s1 = float(iv["src_end_s"])
        include_end = idx == len(intervals) - 1
        if (s0 - 1e-7 <= t < s1 + (1e-7 if include_end else 0.0)):
            frac = 0.0 if s1 <= s0 + 1e-9 else max(0.0, min(1.0, (t - s0) / (s1 - s0)))
            o0 = float(iv["out_start_s"])
            o1 = float(iv["out_end_s"])
            hits.append(o0 + frac * (o1 - o0))
    return hits


def _eval_output_to_source_time(intervals: list[dict[str, Any]], t_out: float) -> tuple[float, int]:
    """Return `(src_time_s, interval_index)` for an output timestamp `t_out`."""
    for idx, iv in enumerate(intervals):
        o0 = float(iv["out_start_s"])
        o1 = float(iv["out_end_s"])
        if t_out < o1 or idx == len(intervals) - 1:
            span_o = max(1e-9, o1 - o0)
            frac = max(0.0, min(1.0, (t_out - o0) / span_o))
            s0 = float(iv["src_start_s"])
            s1 = float(iv["src_end_s"])
            return s0 + frac * (s1 - s0), idx
    last = intervals[-1]
    return float(last["src_end_s"]), len(intervals) - 1


def retime_audio_to_animation_map(
    audio: np.ndarray,
    sample_rate: int,
    time_map: dict[str, Any],
) -> np.ndarray:
    """Retime stereo/mono audio to `time_map` with exact sample count, transient lock, and WSOLA pitch preservation."""
    arr = audio_post.ensure_2d_audio(audio)
    sr = max(8000, int(sample_rate))
    n_in, channels = arr.shape
    out_dur_s = float(time_map["packed_duration_s"])
    n_out = max(1, int(round(out_dur_s * sr)))
    intervals = list(time_map.get("intervals") or [])
    if not intervals or n_in == 0:
        return np.zeros((n_out, max(1, channels)), dtype=np.float32)

    # Fast-path identity check: 1 single forward interval spanning [0, out_dur_s] at 1.0x speed
    if (
        len(intervals) == 1
        or (
            bool(time_map.get("is_monotonic"))
            and abs(float(intervals[0]["src_start_s"])) < 1e-6
            and abs(float(intervals[-1]["src_end_s"]) - out_dur_s) < 1e-4
            and all(
                abs((float(iv["src_end_s"]) - float(iv["src_start_s"])) - (float(iv["out_end_s"]) - float(iv["out_start_s"]))) < 1e-4
                for iv in intervals
            )
        )
    ):
        if n_in >= n_out:
            return arr[:n_out].copy()
        padded = np.zeros((n_out, channels), dtype=np.float32)
        padded[:n_in] = arr
        return padded

    # Pad source buffer to cover full declared `source_duration_s` + WSOLA lookahead safely
    src_needed = max(n_in, int(round(float(time_map["source_duration_s"]) * sr)))
    win_len = max(64, int(round(0.020 * sr)))  # 20 ms Hann window
    if win_len % 2 == 1:
        win_len += 1
    hop_out = win_len // 2  # 10 ms synthesis hop (COLA 50% Hann overlap -> exact unity gain!)
    max_seek = max(4, int(round(0.005 * sr)))  # +/- 5 ms phase lock (<= 1/16th of a 12fps frame!)

    pad_tail = win_len + max_seek + 16
    src_buf = np.zeros((src_needed + pad_tail, channels), dtype=np.float32)
    src_buf[:n_in] = arr
    mono_src = np.mean(src_buf, axis=1)

    # STEP 1: Transient-exempt WSOLA for steady-state tonal/ambient content + exact direct placement for sharp transients!
    # Detect sharp impulses/onsets on `mono_src` so clicks/impacts NEVER smear across 20ms WSOLA grains:
    env_win = max(8, int(round(0.003 * sr)))
    sq = np.square(mono_src)
    short_e = np.convolve(sq, np.ones(env_win, dtype=np.float32) / float(env_win), mode="same")
    long_win = max(env_win * 8, int(round(0.032 * sr)))
    long_e = np.convolve(sq, np.ones(long_win, dtype=np.float32) / float(long_win), mode="same")
    is_transient_src = (short_e > 1e-5) & (short_e > 3.2 * (long_e + 1e-7))

    hann = np.hanning(win_len).astype(np.float32)
    out_buf = np.zeros((n_out + win_len, channels), dtype=np.float32)
    norm_buf = np.zeros(n_out + win_len, dtype=np.float32)

    prev_src_end: int | None = None
    prev_iv_idx: int = -1

    pos_out = 0
    while pos_out < n_out:
        center_out_s = (float(pos_out) + 0.5 * float(win_len)) / float(sr)
        target_src_s, iv_idx = _eval_output_to_source_time(intervals, min(out_dur_s, center_out_s))
        nom_src = max(0, min(src_needed - 1, int(round(target_src_s * sr - 0.5 * win_len))))

        best_src = nom_src
        # Phase-align steady tonal regions via normalized cross-correlation against natural continuation `prev_src_end`
        has_transient = bool(np.any(is_transient_src[nom_src : nom_src + win_len]))
        if (
            not has_transient
            and prev_src_end is not None
            and (iv_idx == prev_iv_idx or bool(time_map.get("is_monotonic")))
            and 0 <= prev_src_end < src_needed
        ):
            ref_seg = mono_src[prev_src_end : prev_src_end + hop_out]
            ref_energy = float(np.dot(ref_seg, ref_seg))
            if ref_energy > 1e-6 and len(ref_seg) == hop_out:
                lo = max(0, nom_src - max_seek)
                hi = min(src_needed, nom_src + max_seek)
                if hi > lo:
                    search_strip = mono_src[lo : hi + hop_out]
                    if len(search_strip) >= hop_out:
                        # Sliding dot-product correlation across +/- 5ms
                        corr = np.correlate(search_strip, ref_seg, mode="valid")
                        csq = np.convolve(np.square(search_strip), np.ones(hop_out, dtype=np.float32), mode="valid")
                        denom = np.sqrt(np.maximum(1e-10, csq * ref_energy))
                        norm_corr = corr / denom
                        best_off = int(np.argmax(norm_corr))
                        if float(norm_corr[best_off]) > 0.25:
                            best_src = lo + best_off

        grain = src_buf[best_src : best_src + win_len]
        out_buf[pos_out : pos_out + win_len] += grain * hann[:, None]
        norm_buf[pos_out : pos_out + win_len] += hann

        prev_src_end = best_src + hop_out
        prev_iv_idx = iv_idx
        pos_out += hop_out

    nz = norm_buf[:n_out] > 1e-6
    retimed = np.zeros((n_out, channels), dtype=np.float32)
    retimed[nz] = out_buf[:n_out][nz] / norm_buf[:n_out][nz, None]

    # STEP 2: Pin sharp source transients (< ~15ms clicks/impacts) directly to their exact mapped output samples
    # so impulse onsets have sub-millisecond accuracy instead of +/-10ms Hann pre-ringing!
    if np.any(is_transient_src[:src_needed]):
        # Find contiguous transient bursts in source
        tr_idx = np.where(is_transient_src[:src_needed])[0]
        splits = np.where(np.diff(tr_idx) > max(4, int(round(0.004 * sr))))[0] + 1
        bursts = np.split(tr_idx, splits)
        fade = max(4, min(32, int(round(0.0015 * sr))))
        for b in bursts:
            if b.size == 0:
                continue
            b0 = max(0, int(b[0]) - fade)
            b1 = min(src_needed, int(b[-1]) + 1 + fade)
            if (b1 - b0) > int(round(0.060 * sr)):
                continue  # long sustained loud passage already handled smoothly by WSOLA
            t_s0 = (float(b[0]) + 0.5) / float(sr)
            mapped_outs = map_source_time_to_output_time(time_map, t_s0)
            src_slice = src_buf[b0:b1]
            lead_off = int(b[0]) - b0
            for t_o in mapped_outs:
                o_anchor = int(round(t_o * sr)) - lead_off
                # Clear +/-12ms WSOLA pre-smear halo around isolated transient if surrounding source was quiet
                pre_halo = max(0, o_anchor - hop_out)
                post_halo = min(n_out, o_anchor + len(src_slice) + hop_out)
                bg_before = float(np.max(np.abs(src_buf[max(0, b0 - hop_out) : b0]))) if b0 > 0 else 0.0
                bg_after = float(np.max(np.abs(src_buf[b1 : min(src_needed, b1 + hop_out)])))
                if bg_before < 1e-3 and bg_after < 1e-3:
                    retimed[pre_halo:post_halo] = 0.0
                d0 = max(0, o_anchor)
                d1 = min(n_out, o_anchor + len(src_slice))
                s_off = d0 - o_anchor
                if d1 > d0:
                    seg_len = d1 - d0
                    w_env = np.ones(seg_len, dtype=np.float32)
                    if seg_len > 2 * fade and (bg_before >= 1e-3 or bg_after >= 1e-3):
                        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        w_env[:fade] = ramp
                        w_env[-fade:] = ramp[::-1]
                    retimed[d0:d1] = retimed[d0:d1] * (1.0 - w_env[:, None]) + src_slice[s_off : s_off + seg_len] * w_env[:, None]

    return np.clip(retimed, -1.0, 1.0).astype(np.float32, copy=False)


def join_chained_segment_audios(
    segments: list[dict[str, Any]],
    dst_wav_path: Path,
    *,
    default_source_fps: float = 24.0,
) -> dict[str, Any] | None:
    """Join per-segment raw audio tracks matching `studio.py`'s `seg_files if seg_i == 0 else seg_files[1:]` join!"""
    any_audio = any(
        s.get("synced_audio_stage") and Path(s["synced_audio_stage"]).is_file()
        for s in segments
    )
    if not any_audio:
        return None

    sr_target: int | None = None
    max_ch = 2
    loaded: list[tuple[np.ndarray | None, int, float]] = []
    for seg in segments:
        src_fps = float(
            seg.get("resolved_source_fps")
            or (seg.get("adapter_meta") or {}).get("source_fps")
            or default_source_fps
        )
        n_seg_raw = len(seg.get("raw_files") or [])
        wav_p = Path(seg["synced_audio_stage"]) if seg.get("synced_audio_stage") else None
        if wav_p and wav_p.is_file():
            arr_s, sr_s = audio_post.read_wav(wav_p)
            arr_2d = audio_post.ensure_2d_audio(arr_s)
            if sr_target is None:
                sr_target = int(sr_s)
            max_ch = max(max_ch, int(arr_2d.shape[1]))
            if int(sr_s) != sr_target and arr_2d.shape[0] > 1:
                # Resample segment to shared sr_target if needed
                new_n = max(1, int(round(arr_2d.shape[0] * (float(sr_target) / float(sr_s)))))
                x_old = np.linspace(0.0, 1.0, arr_2d.shape[0], dtype=np.float32)
                x_new = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
                arr_2d = np.stack([np.interp(x_new, x_old, arr_2d[:, c]) for c in range(arr_2d.shape[1])], axis=1).astype(np.float32)
            loaded.append((arr_2d, n_seg_raw, src_fps))
        else:
            loaded.append((None, n_seg_raw, src_fps))

    eff_sr = sr_target or 44100
    pieces: list[np.ndarray] = []
    for seg_i, (arr_opt, n_seg_raw, src_fps) in enumerate(loaded):
        if n_seg_raw <= 0:
            continue
        drop_first = 1 if (seg_i > 0 and n_seg_raw >= 2) else 0
        kept_frames = n_seg_raw - drop_first
        expected_samples = max(1, int(round((float(n_seg_raw) / src_fps) * eff_sr)))
        start_sample = int(round((float(drop_first) / src_fps) * eff_sr))
        end_sample = start_sample + max(1, int(round((float(kept_frames) / src_fps) * eff_sr)))

        seg_buf = np.zeros((max(expected_samples, end_sample), max_ch), dtype=np.float32)
        if arr_opt is not None and arr_opt.shape[0] > 0:
            norm_ch = np.repeat(arr_opt, max_ch, axis=1) if arr_opt.shape[1] == 1 and max_ch > 1 else arr_opt[:, :max_ch]
            copy_n = min(seg_buf.shape[0], norm_ch.shape[0])
            seg_buf[:copy_n] = norm_ch[:copy_n]
        pieces.append(seg_buf[start_sample:end_sample])

    if not pieces:
        return None
    merged = np.concatenate(pieces, axis=0)
    audio_post.write_wav(dst_wav_path, merged, sample_rate=eff_sr)
    peak = float(np.max(np.abs(merged))) if merged.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(merged)))) if merged.size else 0.0
    return {
        "wav_path": str(dst_wav_path),
        "sample_rate": eff_sr,
        "channels": max_ch,
        "samples": int(merged.shape[0]),
        "duration_s": round(float(merged.shape[0]) / float(eff_sr), 4),
        "source_fps": loaded[0][2] if loaded else default_source_fps,
        "peak_dbfs": round(audio_post.linear_to_db(peak), 2),
        "rms_dbfs": round(audio_post.linear_to_db(rms), 2),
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
    source_fps: float | None = None,
    raw_frame_count: int | None = None,
    source_frame_indices: list[int] | None = None,
    frame_multipliers: list[float] | None = None,
    source_frame_timestamps_s: list[float] | None = None,
    source_duration_s: float | None = None,
) -> dict[str, Any]:
    """Retime source `.wav` onto the packed sprite sheet's exact time axis (H3-01), save Audio Kit & Timeline."""
    job_out_dir = Path(job_out_dir).resolve()
    out_base = Path(output_root).resolve() if output_root is not None else (STUDIO_ROOT / "output").resolve()
    jobs_root = (out_base / "jobs").resolve()
    audio_kits_root = (out_base / "audio_kits").resolve()
    audio_kits_root.mkdir(parents=True, exist_ok=True)

    # Read `<anim_name>_animation.json` so standalone callers automatically inherit exact `sourceFrameIndices`,
    # `rawFramesAvailable`, `fps`, and per-frame `duration` holds!
    anim_json_path = job_out_dir / f"{anim_name}_animation.json"
    anim_doc: dict[str, Any] = {}
    if anim_json_path.is_file():
        try:
            loaded_aj = json.loads(anim_json_path.read_text(encoding="utf-8"))
            if isinstance(loaded_aj, dict):
                anim_doc = loaded_aj
        except Exception:
            anim_doc = {}

    eff_fps = float(anim_doc.get("fps") or fps or 12.0)
    eff_frame_count = int(anim_doc.get("frameCount") or frame_count or 16)
    src_arr, src_sr = audio_post.read_wav(src_wav_path)
    src_dur_actual = float(src_arr.shape[0]) / float(max(1, src_sr))
    if source_fps is None and not source_frame_timestamps_s:
        if backend_name not in ("minimax_h3", "ltx_video"):
            raise ValueError(
                "attach_synced_audio_to_animation requires explicit `source_fps` or `source_frame_timestamps_s` "
                "for custom PNG-sequence workflows."
            )
        eff_src_fps = 24.0
    else:
        eff_src_fps = float(source_fps or 24.0)

    eff_raw_count = (
        int(raw_frame_count)
        if raw_frame_count is not None
        else (
            int(anim_doc["rawFramesAvailable"])
            if anim_doc.get("rawFramesAvailable")
            else max(eff_frame_count, int(round(src_dur_actual * eff_src_fps)))
        )
    )

    if source_frame_indices is not None:
        eff_src_indices = [int(x) for x in source_frame_indices]
    elif isinstance(anim_doc.get("sourceFrameIndices"), list) and len(anim_doc["sourceFrameIndices"]) == eff_frame_count:
        eff_src_indices = [int(x) for x in anim_doc["sourceFrameIndices"]]
    else:
        # Fallback matching `pack_spritesheet.select_evenly`
        kept_n = (eff_raw_count - 1) if (loop and eff_raw_count >= 3 and eff_raw_count > eff_frame_count) else eff_raw_count
        if eff_frame_count <= 1:
            eff_src_indices = [0]
        elif kept_n <= eff_frame_count:
            eff_src_indices = list(range(kept_n))
        else:
            eff_src_indices = [int(round(i * (kept_n - 1) / float(eff_frame_count - 1))) for i in range(eff_frame_count)]

    eff_frame_count = len(eff_src_indices)

    if frame_multipliers is not None:
        eff_mults = [float(x) for x in frame_multipliers]
    else:
        frames_list = anim_doc.get("frames") if isinstance(anim_doc.get("frames"), list) else []
        eff_mults = [
            float(frames_list[i].get("duration", 1.0)) if (i < len(frames_list) and isinstance(frames_list[i], dict)) else 1.0
            for i in range(eff_frame_count)
        ]
        # Also honor any pre-existing `<anim>_timeline.json` frame_durations overrides
        tl_existing_p = job_out_dir / f"{animation_timeline._safe_slug(anim_name, 'animation')}_timeline.json"
        if tl_existing_p.is_file():
            try:
                tl_ex = json.loads(tl_existing_p.read_text(encoding="utf-8"))
                for k_idx, v_mult in (tl_ex.get("frame_durations") or {}).items():
                    ki = int(k_idx)
                    if 0 <= ki < eff_frame_count:
                        eff_mults[ki] = float(v_mult)
            except Exception:
                pass

    time_map = build_frame_audio_time_map(
        raw_frame_count=eff_raw_count,
        source_fps=eff_src_fps,
        source_frame_indices=eff_src_indices,
        packed_fps=eff_fps,
        frame_multipliers=eff_mults,
        source_frame_timestamps_s=source_frame_timestamps_s,
        source_duration_s=source_duration_s,
    )
    retimed_arr = retime_audio_to_animation_map(src_arr, src_sr, time_map)

    synced_wav_name = f"{anim_name}_synced_audio.wav"
    dst_job_wav = job_out_dir / synced_wav_name
    audio_post.write_wav(dst_job_wav, retimed_arr, sample_rate=src_sr)

    retimed_dur_s = round(float(retimed_arr.shape[0]) / float(max(1, src_sr)), 6)
    peak = float(np.max(np.abs(retimed_arr))) if retimed_arr.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(retimed_arr)))) if retimed_arr.size else 0.0

    short_slug = audio_kit.sanitize_slug(anim_name, "anim")[:18]
    compact_kid = f"sync_{short_slug}_{int(time.time() * 1000) % 1000000:06d}"
    n_try = 2
    while (audio_kits_root / compact_kid).exists():
        compact_kid = f"sync_{short_slug}_{int(time.time() * 1000) % 1000000:06d}_{n_try}"
        n_try += 1

    kit = audio_kit.create_audio_kit(
        audio_kits_root,
        kit_id=compact_kid,
        name=f"{anim_name} ({backend_name} Synced Audio)",
        prompt=prompt_text or anim_name,
        category="sfx",
        engine="procedural_synth",
        duration_s=max(0.2, retimed_dur_s),
        variants=1,
        loop=bool(loop),
        project_id=project_id,
        generate_gpu=False,
    )
    kdir = audio_kit.safe_audio_dir(audio_kits_root, kit["id"])
    take_id = "synced_01"
    take_wav = kdir / "takes" / f"{take_id}.wav"
    take_ogg = kdir / "takes" / f"{take_id}.ogg"
    shutil.copy2(dst_job_wav, take_wav)
    ogg_res = audio_post.encode_ogg(take_wav, take_ogg)

    lic_tier = "minimax_h3_weights" if backend_name == "minimax_h3" else "user_workflow_audio"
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
            "sample_rate": int(src_sr),
            "channels": int(retimed_arr.shape[1]),
            "duration_s": round(retimed_dur_s, 4),
            "peak_dbfs": round(audio_post.linear_to_db(peak), 2),
            "rms_dbfs": round(audio_post.linear_to_db(rms), 2),
            "license_tier": lic_tier,
            "review_state": "approved",
            "source": f"synced_video:{backend_name}",
        }
    ]
    audio_kit.save_audio_kit_raw(audio_kits_root, kit)

    if anim_json_path.is_file() and anim_doc:
        anim_doc["syncedAudio"] = synced_wav_name
        anim_doc["syncedAudioKitId"] = kit["id"]
        anim_doc["syncedAudioTakeId"] = take_id
        anim_doc["syncedAudioDurationS"] = round(retimed_dur_s, 6)
        anim_doc["syncedAudioSourceDurationS"] = round(src_dur_actual, 6)
        anim_doc["syncedAudioTimeMap"] = {
            "mode": time_map["mode"],
            "source_fps": time_map["source_fps"],
            "raw_frame_count": time_map["raw_frame_count"],
            "packed_fps": time_map["packed_fps"],
            "packed_duration_s": time_map["packed_duration_s"],
            "is_monotonic": time_map["is_monotonic"],
        }
        resource_locks.atomic_write_json(anim_json_path, anim_doc)

    # Preserve existing frame_durations map on timeline if non-1.0 multipliers were applied!
    tl_durs = {str(i): round(m, 6) for i, m in enumerate(eff_mults) if abs(m - 1.0) > 1e-6}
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
                {"fps": eff_fps, "loop": bool(loop), "frame_durations": tl_durs, "audio_cues": [cue_entry]},
            )
        else:
            raise ValueError("Standalone CLI output folder outside output/jobs/<job_id>")
    except Exception:
        clean_tl = animation_timeline.normalize_timeline(
            {"fps": eff_fps, "loop": bool(loop), "frame_durations": tl_durs, "audio_cues": [cue_entry]},
            frame_count=max(1, eff_frame_count),
        )
        clean_tl["updated_at"] = _now_iso()
        resource_locks.atomic_write_json(timeline_sidecar, clean_tl)

    return {
        "synced_audio_file": str(dst_job_wav),
        "synced_audio_filename": synced_wav_name,
        "audio_kit_id": kit["id"],
        "take_id": take_id,
        "timeline_path": str(timeline_sidecar),
        "duration_s": retimed_dur_s,
        "source_duration_s": round(src_dur_actual, 6),
        "sample_rate": int(src_sr),
        "channels": int(retimed_arr.shape[1]),
        "time_map": time_map,
    }
