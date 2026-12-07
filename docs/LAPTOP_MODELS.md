# RTX 3060 Laptop model selection

The target machine has 6 GB of VRAM. **There is no validated image or video generation preset for this GPU in the fork yet.** The library opens without any weights. Importing sprites, editing them in the Workbench and synthesizing procedural audio are available on a base installation.

## Image generation candidate

For text-to-image and reference editing, the proposed pipeline uses a four-step FLUX.2 Klein 4B denoiser and a Qwen3-4B text encoder, both in 4-bit GGUF, with a tiny autoencoder. Black Forest Labs publishes the 4B denoiser under Apache-2.0 and estimates about 8 GB VRAM for its standard implementation. The 9B variant has different license terms. Black Forest Labs explicitly licenses its original autoencoder under Apache-2.0, including the file hosted in the FLUX.2-dev repository. The catalog links a third-party repack whose provenance still needs verification. [Publisher comparison and licenses](https://github.com/black-forest-labs/flux2#flux2-klein) · [Publisher model configuration](https://github.com/black-forest-labs/flux2/blob/main/src/flux2/util.py)

| Component | Selection | Evidence and availability in Studio |
| --- | --- | --- |
| Denoiser | FLUX.2 Klein 4B, 4-bit GGUF | The distributor lists a GGUF conversion. The exact file, revision, size, license notice and loader compatibility still need verification. The Studio fast workflow currently uses the original 7.22 GiB safetensors file. |
| Text encoder | Qwen3-4B, 4-bit GGUF | A GGUF repository is listed for this pipeline. The selected derivative needs the same file and license checks. The current workflow uses a 7.49 GiB safetensors encoder. |
| Image encoder and decoder | TAEF2, MIT | Two optional, revision-pinned files in the model library. The pair totals 5.16 MiB, down from 320.64 MiB for the current full VAE. This is a smaller approximate codec and can lose fine detail. |

The GGUF distributor documents these model families for stable-diffusion.cpp. The Studio backend uses ComfyUI. Its pinned GGUF extension checks the architecture header, so support for a conversion requires a successful load with that extension. Hugging Face returned HTTP 403 to the verification environment and the test host had no NVIDIA GPU. There is no measured download total or peak VRAM for the complete candidate. [GGUF distributor's component list](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/flux2.md) · [ComfyUI-GGUF loader](https://github.com/city96/ComfyUI-GGUF/blob/6ea2651e7df66d7585f6ffee804b20e92fb38b8a/loader.py)

### Using the smaller codec

In the model library, set **Commercial game assets** to **No model-imposed commercial restriction found**. This filter assesses individual components for local commercial generation and use of ordinary outputs in a paid game. Download both **FLUX.2 tiny image encoder** and **FLUX.2 tiny image decoder** in the library. Then set the VAE for the Studio fast workflow before launching with your local ComfyUI installation.

```powershell
$env:STUDIO_FLUX_VAE = "taef2"
.\Start-Studio.bat --comfy-dir "C:\AI\ComfyUI" --comfy-python "C:\AI\ComfyUI\.venv\Scripts\python.exe"
```

The pair supplies only the image codec. Fast generation still needs the denoiser and text encoder. ComfyUI loads the two files from `models/vae_approx/`. The fork's pinned ComfyUI loaded the actual files on a CPU, encoded a 512 × 512 RGB image to a 128 × 32 × 32 latent and decoded it back to finite 512 × 512 RGB values. ComfyUI reported missing optional scale and shift keys. This verifies the codec path in isolation. [TAEF2 weights and usage](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2) · [License at that revision](https://github.com/madebyollin/taesd/blob/fdbae2df989db95761f482efb8977e1182fb68d2/LICENSE)

| File | Bytes | SHA-256 of tested download |
| --- | ---: | --- |
| taef2_encoder.pth | 2,704,692 | `10a4e1021e89d7551eaf161352da8dbd0b1aa83872ae28b150c1df1ce2f147b6` |
| taef2_decoder.pth | 2,704,756 | `0a44a31e1ae59eb9dbf9359d24942fd3ef5928162c1800d97a28c61d51be0ab5` |

## Other workflows

| Feature | Status for this laptop |
| --- | --- |
| Qwen image generation and editing | The upstream 12 GB starter downloads eight files totalling 36.60 GiB. Its Q4 denoisers occupy 11.96 and 12.39 GiB individually. Its FP8 text encoder occupies 8.74 GiB. |
| Wan and MiniMax H3 video | No low-memory video pipeline has been selected. NVFP4 presets target Blackwell hardware. MiniMax H3 also has separate community terms. |
| Neural audio | Engine-specific dependencies and licenses apply. TangoFlux documents research and academic restrictions. Stable Audio Open Small uses a conditional community license. The optional audio dependency inventory includes an EnCodec release under CC-BY-NC-4.0. |
| Sprite import, Workbench and procedural audio | Available without a model download or CUDA backend. |

Disk sizes describe stored files. Peak VRAM depends on resolution, activations, precision, CPU offloading and the VAE decode stage. To qualify the image candidate, record exact model revisions and licenses, total download bytes, Windows GPU and driver details, backend versions, output resolution, peak GPU memory, system RAM and elapsed time for both a cold text-to-image run and a reference edit. An image generation result on the actual RTX 3060 Laptop is still outstanding. [Software dependency licenses](DEPENDENCY_LICENSES.md) · [TangoFlux model terms](https://github.com/declare-lab/TangoFlux#license)
