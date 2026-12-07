# Game Asset Studio

**Open-source, subscription-free local 2D & 2.5D game asset production suite — sprites, 4/8-dir `Wan 2.2` & `MiniMax H3` (with synced stereo audio) animations, pluggable ComfyUI video workflows, 47-tile autotiles, 2D normal-map lighting, modular bone rigs, game audio, Godot 4 live-sync, and a 126-tool MCP server on a single consumer GPU.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/JaySpiffy)
[![GPU: NVIDIA 12-16GB+ VRAM](https://img.shields.io/badge/GPU-RTX%2030%2F40%2F50%20(12--16GB%2B)-76b900.svg)](#hardware--compatibility)
[![Engines: Godot 4 | Unity | LDtk | Tiled | Aseprite](https://img.shields.io/badge/Exports-Godot%204%20%7C%20Unity%20%7C%20LDtk%20%7C%20Tiled-478cbf.svg)](#engine-exports--godot-4-live-sync)
[![MCP Tools: 126](https://img.shields.io/badge/MCP%20Tools-126%20Stdio-blueviolet.svg)](studio_mcp/README.md)

## What this fork changes

The sprite, animation, audio and engine export tools come from [JaySpiffy/GameAssetStudio](https://github.com/JaySpiffy/GameAssetStudio). The original quickstart uses Docker Compose. This fork adds a native Python launcher for the Studio UI, API and procedural audio, with the option to start a local ComfyUI backend in the same terminal session.

On Windows, run `.\Start-Studio.bat` from PowerShell after setup. The launcher stays in the foreground and stops the services it started when you press Ctrl+C or close PowerShell. Linux and macOS use `./start-studio.sh`. The native workflow has been tested on Linux with a CPU backend. [Native setup and launch instructions](#start-natively-from-a-terminal)

**Native RTX 3060 Laptop profile.** The five verified model files total **6.12 GiB**. Klein 4 stills and reference edits use the publisher’s FP8 denoiser, a CPU Q4_K_M text encoder and the two FP16 TAEF2 files. Workbench upscaling needs only Real-ESRGAN. On Windows, all three workflows passed with the native launcher on an RTX 3060 Laptop GPU with 6 GB VRAM. [Measured results](#rtx-3060-laptop-verification) · [Model catalog and licenses](docs/LAPTOP_MODELS.md)

Lite also uses Klein for directional characters, world kits, modular parts and generative Workbench edits. Optional models add BiRefNet Lite on CPU, a Klein Q4_K_M denoiser, the original FLUX.2 VAE and a Wan 2.2 5B single-reference animation preview. The managed backend verifies the loaded model files against the Lite catalog before queuing inference. [Lite validation and coverage](docs/LITE_REVIEW.md)

**Commercial game assets in the EU.** The selection targets local production and sale of exported files without model royalties, revenue caps, mandatory asset credits or game source disclosure. Studio checks the two Hub publishers’ release metadata before download. Editing imported sprites and procedural audio need no weights. [Commercial asset guidance](#using-exports-in-a-commercial-game)

![Game Asset Studio Create Hub](docs/evidence/slice18_ui_redesign/01_create_hub_hero_and_cards.png)

<table>
  <tr>
    <td align="center"><img src="docs/evidence/slice9b/moss_knight_walk_e.gif" width="160" alt="Moss Knight Walk"/><br/><sub><b>Wan 2.2 Walk Cycle</b></sub></td>
    <td align="center"><img src="docs/evidence/slice9b/moss_knight_attack_e.gif" width="160" alt="Moss Knight Attack"/><br/><sub><b>Lunge Strike Sheet</b></sub></td>
    <td align="center"><img src="docs/evidence/slice9b/iron_boar_walk_e.gif" width="160" alt="Iron Boar Walk"/><br/><sub><b>Quadruped Stride</b></sub></td>
    <td align="center"><img src="docs/evidence/slice9b/storm_owl_idle_e.gif" width="160" alt="Storm Owl Idle"/><br/><sub><b>Flying Creature Loop</b></sub></td>
  </tr>
</table>

<table>
  <tr>
    <td width="50%"><img src="docs/evidence/slice19_studio_ux/01_split_4dir_above_fold.png" alt="4/8-Dir Character Studio"/><br/><sub><b>4/8-Direction Character &amp; Turntable Studio</b></sub></td>
    <td width="50%"><img src="docs/evidence/slice19_studio_ux/04_tabbed_workbench_lighting_and_hotkeys.png" alt="Refine Workbench & 2D Lighting"/><br/><sub><b>Refine Workbench, Pixel Editor &amp; Live 2D Normal Lighting</b></sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/evidence/slice12_13/slice12_modular_rig_and_transitions_proof.png" alt="Modular 2D Skeletal Rig"/><br/><sub><b>Modular 2D Bone Rigs &amp; Equipment Slots</b></sub></td>
    <td width="50%"><img src="docs/evidence/slice7/godot_world_tilemap_1080p.png" alt="Godot 4 World Tilemap"/><br/><sub><b>Seamless World Tiles, 47-Tile Blob Atlases &amp; Godot 4 Export</b></sub></td>
  </tr>
</table>

---

## Why Game Asset Studio?

Most AI game-art scripts stop at generating raw square PNGs. **Game Asset Studio** handles the entire production pipeline locally with **zero API quotas or monthly fees**:

1. **Characters, Pose Kits & 4/8-Dir Turnarounds**
   - Text-to-sprite (`Qwen-Image-2512`), GPU `BiRefNet` transparent RGBA cutouts, halo/matte cleanup, and OKLab palette-locked pixel grids (`EPX` / nearest-neighbor).
   - Reference-locked 11-pose fighting/RPG character kits (`Qwen-Image-Edit-2511`), custom OpenPose skeleton editors, and `2dir`/`4dir`/`8dir` turnarounds.
   - **Modular 2D Rig Studio:** Slice hero sprites or custom equipment PNGs onto hierarchical 2D skeletons (`humanoid_standard`, `quadruped_standard`, `flying_standard`) with action & transition clips.
2. **Sprite Animations, Pluggable Video Workflows & Synced MiniMax H3 Audio**
   - Two-phase High→Low `Wan 2.2 14B` I2V, FLF2V, and multi-keyframe combo chains (`4–48` frames), constant-scale bounding-box registration, spark/prop-preserving non-destructive cutout cleanup (`auto` / `off` / `strict` with `_sheet_uncleaned.png` backups), foot-slide/seam/identity QA, external sprite-sheet ingest, and frame timeline editors.
   - **Pluggable Local Video Backends (`wan2.2` | `minimax_h3` | `ltx_video` | `custom_workflow`):** Run native `MiniMax H3` (`MiniMaxH3ImageToVideo` + 8-step Turbo LoRA + 32 kHz stereo audio WSOLA-retimed onto the packed sprite sheet & Godot 4 timeline), `LTX-Video`, or bring any ComfyUI **Workflow → Export (API)** JSON with automatic container FPS/timestamp probing.
3. **Worlds, 47-Tile Autotiles & Interactive Scene Assembler**
   - Strictly orthographic seamless terrain/water tiles, 47-tile blob / isometric / side-scroller autotile atlases, isolated world props, horizontal-wrap parallax backdrops, collision painting, and playable 2D scene assembly.
4. **UI Kits & Visual HUD Layout Builder**
   - Cohesive 9-slice panels, 5-state buttons, bars, slots, item icons, and a drag-and-drop anchor-responsive HUD layout editor.
5. **Refine Workbench, Pixel Editor & 2D PBR Lighting**
   - Non-destructive 20-step undo/redo history, pixel-art brush/flood/dither tools, `EPX` & AI upscaling/outpainting, SHA-256 guarded AI mask inpainting, and OpenGL `+Y` normal / roughness / emissive map synthesis with real-time multi-light preview.
6. **Audio Studio (`:8192`) — SFX, Emotional Voice & Looping Music**
   - Mutual-exclusion GPU VRAM manager lazy-loading at most one audio model at a time (SFX via `Stable Audio Open Small` / `TangoFlux` / CC0 procedural synth; emotional VO & zero-shot voice cloning via `Qwen3-TTS` & `Chatterbox`; music loops via `ACE-Step 1.5`), synced directly to animation timelines.
7. **AI Agent Native (`126` Stdio MCP Tools + Bundled Skills)**
   - Drive every studio end-to-end from **Claude Code, Cursor, OpenAI Codex, or Google Antigravity** via zero-dependency [`studio_mcp/server.py`](studio_mcp/server.py) and ready-to-use agent skills under [`skills/`](skills/).

---

## Start natively from a terminal

Install Python 3.12 and put FFmpeg (including ffprobe) on your PATH. From the project directory, set up the Studio Python environment once.

The native dependencies are locked for CPython 3.12. The setup script can fetch or check the pinned ComfyUI and ComfyUI-GGUF revisions. [Reproducible setup](docs/REPRODUCIBLE_SETUP.md)

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start-Studio.bat
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./start-studio.sh
```

The launcher opens **http://127.0.0.1:8190/models**. Each laptop entry includes its model page, license source, feature, precision, size and local status. **Check size** resolves a Hub revision and its license metadata. Only **Download** transfers weights. The laptop installer checks SHA-256 before marking a file available. Model weights stay optional.

Choose **Open Studio** at any time to use installed features, sprite import, editing or procedural audio. Reopen **Model library** from the Studio sidebar. Pass `--no-browser` to print the URL when running headless.
The foreground launcher runs the UI/API and procedural Audio Studio together. Keep the terminal open while using them. Press **Ctrl+C** for a normal shutdown. Closing the PowerShell window also ends the services and their child processes. To launch directly from an activated environment, run `python scripts/start_studio.py`.

### Image and video generation with native ComfyUI

For local neural generation, install a native ComfyUI checkout with its Python dependencies and a PyTorch build for your NVIDIA driver. Install ComfyUI-GGUF and its requirements into that same ComfyUI environment for GGUF weights. The revisions used by this project are ComfyUI `cdbb7ff516edcaca402a13e6ce9f28dbed743c0b` and ComfyUI-GGUF `6ea2651e7df66d7585f6ffee804b20e92fb38b8a`. [ComfyUI installation](https://github.com/comfyanonymous/ComfyUI#manual-install-windows-linux) · [ComfyUI-GGUF installation](https://github.com/city96/ComfyUI-GGUF#installation)

Launch the backend in the same terminal session. Substitute your installed paths.

```powershell
.\Start-Studio.bat --comfy-dir "C:\AI\ComfyUI" --comfy-python "C:\AI\ComfyUI\.venv\Scripts\python.exe"
```

To reuse these paths on subsequent launches, set the environment variables `COMFYUI_DIR` and `COMFYUI_PYTHON`. On Linux and macOS the shell launcher accepts the same flags. The launcher starts local ComfyUI on port 8188 with the Studio models, input, output and custom-node directories. In the default laptop profile, select **Klein 4** and **laptop_klein** for 512 × 512 stills. The text encoder and VAE run on CPU. The managed CUDA backend streams the denoiser and releases managed weights between graph nodes. The native audio service uses procedural engines. Add `--comfy-cpu` for CPU operation. An independently managed `COMFYUI_URL` has its own memory policy.

Inspect the laptop catalog offline with `python scripts/download_models.py --preset laptop --dry-run`. To use the original catalog and workflows on other hardware, launch with `--profile upstream`. The upstream starter still targets at least 12 GB VRAM. [Catalog review and GPU verification command](docs/LAPTOP_MODELS.md)

### RTX 3060 Laptop verification

Verified on Windows with `Start-Studio.bat --comfy-dir <path>`, the default `laptop-6gb` profile and the pinned ComfyUI and ComfyUI-GGUF revisions above. The five downloaded files passed SHA-256 verification. The managed backend reported a PyTorch CUDA allocator budget of 4,106 MiB for this run.

| Workflow | Verified output | Peak PyTorch CUDA memory reserved |
| --- | --- | ---: |
| Klein 4 text-to-image, 4 steps | 512 × 512 PNG | 488 MiB |
| Klein 4 single-reference edit, 4 steps | 512 × 512 PNG | 694 MiB |
| Workbench Real-ESRGAN 4× | 128 × 128 → 512 × 512 PNG | 24 MiB |
| Workbench Real-ESRGAN 4×, preview and apply | 512 × 512 → 2048 × 2048 PNG | 218 MiB |

The saved 2048 × 2048 PNG matched the Workbench preview pixel for pixel. ComfyUI reported zero managed model weight bytes on CUDA after each node. The peaks measure memory reserved by PyTorch’s allocator. CUDA and the rest of the system can use additional VRAM. [How to rerun the Klein checks](docs/LAPTOP_MODELS.md#stage-memory-budget)

In a separate Wan 2.2 5B preview test with five 1280 × 704 frames, moving tiled decoding to CUDA reduced the ComfyUI job from **13 min 32 s to 3 min 49 s**. PyTorch reserved up to **2,296 MiB** and the NVIDIA device counter sampled up to **2,467 MiB**. The resulting sprite kept its outline but showed horizontal bands in the generated frames. [Wan measurements and visual limitations](docs/LITE_REVIEW.md#rtx-3060-laptop-measurements)

## Hardware & Compatibility

Game Asset Studio **automatically detects your GPU architecture** at runtime ([`studio_runtime/gpu_caps.py`](studio_runtime/gpu_caps.py)):

| Hardware | Optional Docker configuration | Generation backend |
| --- | --- | --- |
| **NVIDIA RTX 50-Series (16 GB+ VRAM)** *(e.g. RTX 5070 Ti, 5080, 5090)* | `docker-compose.yml` + `--preset blackwell` | Native Blackwell `NVFP4` UNETs + selective `SageAttention 2.2` (`sm_120`). |
| **NVIDIA RTX 30 / 40-Series (16–24 GB VRAM)** *(e.g. RTX 3090, 4060 Ti 16GB, 4070 Ti Super, 4080, 4090)* | `docker-compose.yml` + `--preset starter` | Auto-falls back to `ComfyUI-GGUF` (`Q4_K_M` / `Q6_K`) + `FP8` Wan 2.2 + `SageAttention 2.2` (`sm_86`/`sm_89`). |
| **NVIDIA 12 GB VRAM / 16–32 GB Host RAM** *(e.g. RTX 3060 12GB, 4070)* | `docker-compose.yml` + `docker-compose.lite.yml` + `--preset starter` | Lower container RAM/SHM caps & `--reserve-vram 2.0` for `Q4_K_M` stills, pose kits, worlds, UI, and procedural/timeline tools. |
| **macOS / AMD GPU / Low-VRAM Laptop** | `docker-compose.remote.yml` | Runs `studio-ui`, Refine Workbench, Godot/Unity exporters, and all 126 MCP tools locally on CPU while pointing `COMFYUI_URL` to a RunPod / cloud / LAN ComfyUI server. |

For the optional container deployment, run `docker compose up -d --build` and stop it with `docker compose down`.

## Engine Exports & Godot 4 Live Sync

Every studio exports validated, drop-in engine bundles (`validate_export_pack`):
- **Godot 4.3+ / 4.6:** SpriteFrames `.tres` with exact tick-derived frame durations, MaxRects trimmed `AtlasTexture` margins (`50–65%` smaller VRAM footprint), pre-configured lossless `.png.import` sidecars (including OpenGL `+Y` normal & roughness maps), TileSet autotiles, collision layers, and timeline audio cues.
  - **1-Click Godot 4 Live Sync Plugin:** Copy [`integrations/godot4/addons/game_asset_studio_sync`](integrations/godot4/addons/game_asset_studio_sync) (or download `/api/integrations/godot4_plugin.zip` from the running UI) into your Godot project's `addons/` folder for incremental SHA-256 live syncing.
- **Unity 2D:** Sprite sheets, `.png.meta` slice/pivot definitions, `.anim` clips, and materials.
- **LDtk 1.5.3 / Tiled 1.10 / Aseprite / Generic ZIP:** Ready-to-open level projects, JSON frame tags, and clean RGBA packs.

---

## AI Agent Integration (MCP + Skills)

Point any MCP-compatible coding agent at [`studio_mcp/server.py`](studio_mcp/server.py) (Python 3.10+ stdlib only, zero pip packages required):

```json
{
  "mcpServers": {
    "game-asset-studio": {
      "command": "python",
      "args": ["/path/to/GameAssetStudio/studio_mcp/server.py"],
      "env": {
        "GAME_ASSET_STUDIO_URL": "http://127.0.0.1:8190"
      }
    }
  }
}
```
- Full reference of all **126 MCP tools**: [`studio_mcp/README.md`](studio_mcp/README.md)
- Reusable art-direction, studio workflow, and Godot 4 polish skills: [`skills/`](skills/)

---

## CLI Usage & Tests

```bash
# Generate an isolated RGBA sprite from the CLI (quant auto-detects NVFP4 vs GGUF Q4/Q6):
python scripts/studio.py generate \
  --profile profiles/sideview_2d_sprite.json \
  --prompt "Compact playable 2D action-platformer knight character sprite in side profile facing right" \
  --seed 603 \
  --out ./output/cli_demo \
  --name knight_idle

# Run the unit + HTTP/MCP integration test suite (69 test modules):
pytest -v
```

---

## Using exports in a commercial game

| What you ship | What the review supports |
| --- | --- |
| Your own sprites, edited or packed with the Workbench | You can sell a game containing the exported images. Editing and packing add no Studio royalty, credit requirement or source-release obligation to the images. Imported art retains its original terms. |
| WAV files from Procedural Synth, Procedural VO or Procedural Loop BGM | These built-in engines synthesize audio locally without a learned model or sample library. The project identifies them as CC0. Their original synthesized sounds can be shipped in a paid game without a Studio royalty or attribution. Rights to supplied dialogue and any mixed-in recordings still apply. [Audio engines](studio_audio/server.py) · [Synthesis implementation](studio_runtime/audio_post.py) |
| Neural images or animations | Black Forest Labs publishes the original Klein 4B denoiser and its original FLUX.2 autoencoder under Apache-2.0. The revision-pinned TAEF2 codec uses MIT. Those components add no identified commercial restriction on ordinary images. The laptop installer checks the FP8 denoiser and Q4_K_M encoder release metadata before accepting those files. Additional adapters require separate review. [Publisher’s terms for the original components](https://github.com/black-forest-labs/flux2) · [TAEF2 license](https://github.com/madebyollin/taesd/blob/fdbae2df989db95761f482efb8977e1182fb68d2/LICENSE) |
| Neural sound, voices or music | TangoFlux’s published terms restrict commercial production. Stable Audio Open Small has conditional commercial terms, including a revenue threshold. Both fall outside the unconditional selection. Other neural audio chains need individual review, including permission for any reference voice. [TangoFlux terms](https://github.com/declare-lab/TangoFlux#license) · [Stable Audio Open Small model card](https://huggingface.co/stabilityai/stable-audio-open-small) |

Running GPL or LGPL software locally generally adds no license condition to an ordinary exported PNG or WAV. GPLv3 section 2 explains when an output is itself a covered work. Bundling Studio code, model files or game plugins is a separate distribution decision. For assets, check the rights to each reference, sample, voice or other third-party material that the export incorporates. [GPLv3 section 2 in ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/cdbb7ff516edcaca402a13e6ce9f28dbed743c0b/LICENSE#L156-L162) · [Software dependency inventory](docs/DEPENDENCY_LICENSES.md)

## Model & Audio Licenses

Game Asset Studio's codebase is **MIT licensed** ([`LICENSE`](LICENSE)). The table summarizes upstream model-family labels. Individual checkpoints, conversions and supporting files can have separate terms. The laptop selection and dependency review record the evidence for the specific components examined.

| Domain | Models | Upstream License |
| --- | --- | --- |
| **Stills & Pose/Style Edits** | `Qwen-Image-2512` (GGUF / NVFP4), `Qwen-Image-Edit-2511`, `LightX2V` LoRAs, `FLUX.2 [klein] 4B` | **Apache 2.0** |
| **Image codecs** | TAEF2 encoder and decoder (MIT), full FLUX.2 VAE from the `flux2-dev` repack (license unverified) | **Mixed** |
| **MiniMax H3** | Video, audio VAE, prompt encoder and Turbo adapter | **Community terms. EU use requires a separate review.** |
| **Background Matting** | `BiRefNet-general-epoch_244.onnx` | **MIT** |
| **Sprite & VFX Animation** | `Wan 2.2 I2V/FLF2V 14B` (FP8 / NVFP4), `UMT5-XXL`, `Wan 2.1 VAE` | **Apache 2.0** |
| **Voice & Music (`studio-audio`)** | `Qwen3-TTS 1.7B` (Apache 2.0), `Chatterbox` (MIT), built-in Procedural Synth (CC0), `ACE-Step 1.5` (project MIT, downloaded checkpoint terms pending verification) | **Apache 2.0 / MIT / CC0** |
| **Optional SFX (`studio-audio`)** | `Stable Audio Open Small` (Stability Community License, free `< $1M/yr` rev); `TangoFlux` (non-commercial research — flagged in UI/manifests) | **Community / Research** |

---

## Troubleshooting
- **WSL2 RAM OOM (`exit 137`):** Use `docker-compose.lite.yml` on 16–32 GB RAM machines, or ensure host Python has `onnxruntime` installed when invoking `scripts/studio.py` directly on Windows.
- **Interactive GPU Conflicts (`409 Conflict`):** Live Workbench AI inpaint/upscale previews return `409` while a batch queue job holds the GPU so cached diffusion weights aren't evicted mid-batch.
- **Freeing VRAM for Game Testing:** Press Ctrl+C in the terminal running Studio, or unload audio models via the Audio Studio toolbar.
