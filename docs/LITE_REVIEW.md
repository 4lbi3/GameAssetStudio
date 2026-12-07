# Game Asset Studio Lite verification

## Runtime policy

Start Lite with the native launcher and `--comfy-dir` for neural image generation. Managed ComfyUI checks each prompt against the node and model catalog and checks the resolved file paths against the verified installation. Studio clients require the local managed backend for Lite prompts. Use `--profile upstream` for independent ComfyUI servers and the upstream model catalog.

The HTTP backend chooses still defaults for the UI and MCP. The native CLI and manifest worker use Klein for stills and reference edits in the Lite profile, including directional views, world kits and modular parts. Workbench uses reference-guided Klein for inpaint, outpaint and detail previews, and composites inpaint and outpaint results against the source. These operations are distinct from the independent Real-ESRGAN upscaler.

Lite routes reject upstream neural video and audio engines. The Wan 2.2 5B preview accepts a single start image and uses a 1280 × 704 working canvas by default. Studio fits the sprite inside that canvas and packs the generated frames at the requested sprite cell size. The native launcher uses CUDA for tiled Wan decoding and `--wan-vae cpu` selects CPU decoding. End keyframes, chained keyframes and custom video graphs require the upstream profile. Procedural tools and imported assets work without neural weights.

## Optional image and animation models

Install only the weights for the feature you need. `scripts/download_models.py` accepts repeated `--laptop-file` options. The same files are available individually in Model Library.

| Feature | Model IDs | Selection |
| --- | --- | --- |
| Klein Q4_K_M | `klein_gguf` | Add `--klein-weights gguf` when launching Studio. |
| Original FLUX.2 VAE | `flux_full_vae` | Add `--klein-vae full` when launching Studio. |
| BiRefNet Lite | `birefnet_lite` | The laptop sprite profile uses it on CPU when installed. |
| Wan 2.2 TI2V 5B | `wan_lite_gguf`, `wan_lite_vae`, `wan_lite_encoder` | Select the Wan 2.2 5B preview under Animate. |

The Lite downloader verifies byte count and SHA-256 for each optional file at its reviewed immutable revision. The catalog records the upstream terms and conversion source. [Catalog definitions](../studio_runtime/laptop_models.py)

## RTX 3060 Laptop measurements

Windows, RTX 3060 Laptop with 6 GiB VRAM, native launcher and managed ComfyUI. The A/B was a single 512 × 512, four-step text-to-image job per denoiser with the same prompt, seed 42, Qwen3 encoder and TAEF2. Times are ComfyUI job times from one run. The NVIDIA sample is device-wide. The Windows shared counters are reported by adapter LUID.

| Denoiser | File size | Job time | PyTorch CUDA peak reserved | NVIDIA device peak observed |
| --- | ---: | ---: | ---: | ---: |
| Publisher FP8 | 3.79 GiB | 87.0 s | 488 MiB | 629 MiB |
| Unsloth Q4_K_M | 2.43 GiB | 104.3 s | 1,018 MiB | 1,159 MiB |

FP8 remains the default. The Q4_K_M file saves disk space and is available for comparison. The Windows Performance Data Helper (PDH) samples include other processes using the GPU. Use `scripts/verify_laptop_gpu.py` to reproduce the managed allocator checks and independent samples. Set `STUDIO_KLEIN_VARIANT=gguf` in the verification shell for the Q4 run. [Verifier](../scripts/verify_laptop_gpu.py)

On the 512 × 512 potion-fixture codec round trip, image-wide RGB mean absolute error was 3.32 for TAEF2 and 1.48 for the original VAE (8-bit channel values). Within the known sprite silhouette the errors were 4.24 and 2.62. This test compares the codecs on one fixture. BiRefNet Lite was also exercised on CPU with two generated sprites in the Godot export check. Black flood can remove near-matte pixels connected to the canvas edge, so use BiRefNet Lite or inspect the alpha manually for dark silhouettes.

ComfyUI releases managed GPU weights after each node. The memory endpoint reports time spent executing and releasing each node. In the five-frame Wan Euler diagnostic, release calls totaled 0.08 seconds. That timing excludes weight transfers during execution. Lite CPU cutout skips additional GPU unload requests since the ONNX session uses the CPU.

Wan 2.2 5B ran with GPU denoising, CPU decoding, 20 diffusion steps, a single potion reference and seed 42. The PNG sequences passed through the Lite memory policy, with zero managed GPU weight bytes at each node boundary.

| Working canvas | Frames | Measured time | PyTorch CUDA peak reserved | NVIDIA device peak observed | Visual result |
| --- | ---: | ---: | ---: | ---: | --- |
| 256 × 256 | 5 | 223.5 s job | 378 MiB | 563 MiB | Silhouette lost after the first frame. Euler also exhibited the corruption. |
| 256 × 256 | 17 | 462.6 s wall | 466 MiB | 651 MiB | Longer sampling retained the same color and shape corruption. |
| 1280 × 704 | 5 | 674.9 s wall | 762 MiB | 947 MiB | Silhouette persisted across frames. The diagnostic reference was center-cropped and visible motion was slight. |

On the 1280 × 704 diagnostic, CPU VAE decoding took 472 seconds. The highest Windows shared-memory counter sampled across the reported adapters was 1,111 MiB, with a baseline of 939 MiB on that LUID. Windows shares this counter across processes and the sampler reports LUIDs without correlating them with the NVIDIA device. The native canvas follows the ComfyUI template. [Wan workflow builder](../studio_runtime/lite_wan.py) · [ComfyUI template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_5B_ti2v.json)

The subsequent native CLI A/B used the same fitted sprite, prompt, seed, 20 steps and five 1280 × 704 frames. Switching tiled decoding from CPU FP32 to CUDA BF16 lowered ComfyUI job time from 812 to 229 seconds and the decoder stage from 568.2 to 9.9 seconds. The CUDA run reserved up to 2,296 MiB in PyTorch and sampled up to 2,467 MiB in the NVIDIA device counter. Each stage released all managed CUDA model weights. Text-encoder load and the two CPU conditioning passes took 130 seconds combined in the CUDA run.

The raw CPU and CUDA images both showed horizontal bands after the first frame, before cutout and packing. Full-frame RGB mean absolute error between the two runs ranged from 0.034 to 0.045 across the five frames (8-bit channel values). In a second CUDA run, both tiled decoders received the same sampler output. The bands persisted with both 256 px and 384 px tiles. The larger tiles reduced the decode from 8.9 to 6.5 seconds and increased peak PyTorch reserved memory from 2,296 to 3,096 MiB. The Lite default uses 256 px tiles.

With the same reference, prompt and seed, the 17-frame 1280 × 704 CUDA job took 321.7 seconds. Tiled decoding took 35.4 seconds, at the same 2,296 MiB PyTorch peak. The NVIDIA counter sampled up to 2,564 MiB. Studio packed 17 unique frames. The bottle visibly rose, crossed the top of the source canvas on frame three and remained clipped through the last frame. This run verifies the default maximum source frame count and leaves motion fidelity open.

Wan's published TI2V 5B workflow targets 1280 × 704 or 704 × 1280 at 24 fps. Its VAE uses 16× spatial and 4× temporal compression. The transformer then groups each 2 × 2 area of the latent into one spatial token. A 256 × 256 test therefore gives 8 × 8 spatial tokens per latent step, versus 40 × 22 at 1280 × 704. The official template uses 121 frames. A five-frame test spans about 0.21 seconds and has just two temporal latent positions. ComfyUI locks the first to the start image, leaving one position for new motion. [Wan reference workflow](https://github.com/Wan-Video/Wan2.2#run-text-image-to-video-generation) · [Official model configuration](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_ti2v_5B.py) · [ComfyUI conditioning node](https://github.com/Comfy-Org/ComfyUI/blob/cdbb7ff516edcaca402a13e6ce9f28dbed743c0b/comfy_extras/nodes_wan.py#L1419)

Independent benchmarks also identify the full Wan 5B VAE as costly. Unsloth compared tiled and untiled decoding of identical latents and measured reconstruction differences along with higher memory use for untiled decoding. The Lite test uses a quantized denoiser and text encoder. ComfyUI's reference workflow uses an FP16 denoiser and an FP8 text encoder. A clean quality attribution would require changing each of those variables independently. [MotionStream, appendix A](https://openreview.net/pdf/2df742fff3154db1c73f3fab593813518998ecca.pdf#page=19) · [Unsloth decoder comparison](https://github.com/unslothai/unsloth/pull/12603) · [ComfyUI Wan documentation](https://docs.comfy.org/tutorials/video/wan/wan2_2#wan2-2-ti2v-5b-hybrid-version-workflow-example)

The live MCP still request selected Klein without an explicit profile or tier and saved a 512 × 512 RGBA sprite through BiRefNet Lite on CPU. The live Workbench inpaint changed 696 pixels inside the mask and preserved every RGBA pixel outside it. A raw prompt requesting an upstream checkpoint received a policy error from managed ComfyUI. The final normal-launcher smoke test also passed a 96 × 96 to 384 × 384 Real-ESRGAN Workbench job on CUDA. Lite inpaint, outpaint and detail previews limit the Klein working image to 512 px on the longest edge before compositing or scaling to the requested output size.

## Audio and Godot checks

Qwen3-TTS 0.6B generated a 2.64-second, 24 kHz mono voice line on CPU. The ACE-Step 1.5 Q4 CPU worker generated and exported a 2-second, 48 kHz stereo cue, retaining model and runtime provenance. Both engines are optional. [Pinned audio setup and test conditions](LAPTOP_NEURAL_AUDIO.md)

Godot 4.7.2 imported and instantiated two generated Klein sprites, including transparency and bottom-center origin, in both the project and exported PCK. The five-frame Wan sprite sheets at both tested resolutions loaded and played in Godot and in their exported PCKs. At 1280 × 704 this also passed with frames from the CUDA decoder and BiRefNet Lite on CPU. The pack validator passed 38 checks per animation. The 256 × 256 clip scored 32/100 in visual QA. Wan remains a preview pending motion quality tests on representative game sprites.

## Installation and CI

The native Python 3.12 environment and test dependencies have lock files. The ComfyUI helper fetches and checks the documented revisions. The GitHub Actions test selection passed locally on Windows and Ubuntu with 98 tests each. The broader offline regression run recorded 438 passes, 23 skips and five failures reproduced on the starting revision `9832dc5`, in the upstream Wan/Qwen batching, character-kit and Docker checks. [Reproducible setup](REPRODUCIBLE_SETUP.md) · [Native CI](../.github/workflows/native-ci.yml)
