# Optional neural audio on laptop-6gb

Procedural sound effects, voices and music work with the base Studio installation. For synthesized dialogue, select **Qwen3-TTS Lite (0.6B CPU)** in Audio Studio after the optional setup below. The Lite engine uses a preset speaker and supports short dialogue cues in English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish and Italian. The publisher's `qwen-tts` runtime disables natural-language voice instructions for this checkpoint. The engine accepts up to 240 characters per cue and rejects synthesis that reaches the approximately ten-second codec budget. [Pinned model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/blob/85e237c12c027371202489a0ec509ded67b5e4b5/README.md) · [Qwen runtime and model table](https://pypi.org/project/qwen-tts/0.1.1/)

## Install Qwen3-TTS Lite on Windows

Run from the Studio checkout with `uv` and Python 3.12. The audio service gets its own environment because Qwen's runtime pins Transformers 4.57.3. The two PyTorch wheels in this installation are CPU-only.

```powershell
uv venv --python 3.12 .venv-audio-lite
$audioPython = (Resolve-Path .\.venv-audio-lite\Scripts\python.exe).Path
uv pip install --python $audioPython --index https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu' 'torchaudio==2.9.1+cpu'
uv pip install --python $audioPython -r requirements.txt 'qwen-tts==0.1.1'
& $audioPython -m studio_audio.qwen_lite --download
.\.venv\Scripts\python.exe scripts\start_studio.py --audio-python $audioPython
```

The download copies 11 files totaling **2.33 GiB** from the publisher's immutable revision `85e237c12c027371202489a0ec509ded67b5e4b5`. It verifies each file's size and SHA-256, including the two safetensors files and the speech tokenizer. Launch and generation use local files. When copying the snapshot from another machine, run `python -m studio_audio.qwen_lite` without `--download` to verify it and record its local installation. The service rehashes the complete snapshot before loading the model. [Manifest and installer](../studio_audio/qwen_lite.py) · [Qwen3-TTS Apache-2.0 license](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE)

In the Voices section of Audio Studio, pick Qwen3-TTS Lite, a speaker preset, a language and a short line. You can save the speaker and language as a reusable Voice Identity. Lite takes and audio export manifests record the exact model revision. Failed Lite requests report an error so a procedural take cannot be mistaken for neural output. A Lite job runs on the CPU without evicting ComfyUI's models.

### Windows CPU check

On an Intel Core i7-11370H with the CUDA-free PyTorch 2.9.1 build, `/generate/tts` used `Ryan` to generate “Welcome, traveler.” with seed 42. The first request took approximately 79 seconds including snapshot verification and model load. It returned a 2.64-second, 24 kHz mono WAV with finite, non-silent samples. Working set was 2,205 MiB when sampled after generation. `/unload` released the model reference. This check measured one short line and did not rate voice quality.

## Install ACE-Step Lite on Windows

**ACE-Step Lite (2B Turbo CPU)** generates music and ambience up to 20 seconds per cue using one take per native process. The model accepts a prompt, BPM, key and optional lyrics. It uses direct diffusion from the prompt and omits the music planner. The optional bundle is **2.39 GiB**. It contains the original 2B Turbo converted to `Q4_K_M`, the Qwen3 text encoder converted to `Q8_0`, and the BF16 VAE. The conversion publisher includes an MIT license. Qwen's original embedding model declares Apache-2.0. [Pinned GGUF files and license](https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/tree/666ac70204440867d8c01ba4b119cc79c95b370a) · [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Model manifest](../studio_audio/ace_lite.py)

Build the optional Windows CPU tool from the reviewed commits using Git, Visual Studio 2026 Build Tools with **Desktop development with C++**, and CMake. The commands were tested with MSVC 19.50.35729.0. They run from the Studio checkout with CMake on `PATH`. [acestep.cpp MIT license](https://github.com/ServeurpersoCom/acestep.cpp/blob/973517be024ff8b6bbd50e0adc9e308ab2ed71b3/LICENSE) · [Pinned GGML checkout](https://github.com/ServeurpersoCom/ggml/tree/ef4555b7aede4467a5de803b103615e0a5f30dd8)

```powershell
$aceSource = Join-Path $env:TEMP 'studio-ace-lite-973517b'
git clone --filter=blob:none --no-checkout https://github.com/ServeurpersoCom/acestep.cpp.git $aceSource
git -C $aceSource checkout --detach 973517be024ff8b6bbd50e0adc9e308ab2ed71b3
git -C $aceSource submodule update --init --recursive
$aceBuild = Join-Path $aceSource 'build-cpu'
cmake -S $aceSource -B $aceBuild -G 'Visual Studio 18 2026' -A x64 -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BLAS=OFF -DGGML_NATIVE=OFF
cmake --build $aceBuild --config Release --target ace-synth --parallel 2
.\.venv\Scripts\python.exe -m studio_audio.ace_lite --download --runtime-dir (Join-Path $aceBuild 'Release')
```

The installer checks the revision printed by `ace-synth`, records the SHA-256 of the executable and its three local GGML libraries, and installs the pinned GGUF snapshot. The service verifies the model and runtime file digests before each request. ACE-Step Lite uses the base Studio audio environment. Install the separate Qwen environment only to enable Qwen dialogue. In Audio Studio, select ACE-Step Lite under Music or Ambience. The generated takes and exported manifest record the conversion revision, runtime revision and executable digest.

### Windows CPU check

The native tool produced a two-second, 48 kHz stereo WAV in 23.30 seconds on the same laptop with four CPU threads. It used the text encoder, eight DiT steps and the VAE without a planner or CUDA backend. The Studio worker then repeated the test through `/generate/music`, postprocessed the take and preserved the runtime SHA-256 `40b02a721753e1b88b6fd3447a8465dad9aed442a8d7cde071c42fb86bb9b52d`. That run took 31.13 seconds including verification and postprocessing. It returned 96,000 stereo frames with a sample peak of 0.6599. This check covered a two-second instrumental take. Longer tracks and perceptual quality remain unmeasured.

## Official ACE-Step 1.5 Python backend

ACE Music's [pinned checkpoint](https://huggingface.co/ACE-Music/Ace-Step1.5/blob/19671f406d603126926c1b7e2adc169acbcade22/README.md) declares MIT and describes commercial use of generated music. The [MIT-licensed runtime](https://github.com/ACE-Music/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/LICENSE) recommends the 2B Turbo DiT, INT8 and full CPU/DiT offload at 6 GB, with the optional music LM disabled. [Publisher GPU compatibility guide](https://github.com/ACE-Music/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/docs/en/GPU_COMPATIBILITY.md)

The exact publisher checkpoint contains 16 files totaling **5.90 GiB** across `acestep-v15-turbo`, `Qwen3-Embedding-0.6B` and `vae`, excluding the optional LM. These are the large files in that subset. [Immutable repository metadata](https://huggingface.co/api/models/ACE-Music/Ace-Step1.5/revision/19671f406d603126926c1b7e2adc169acbcade22?blobs=true)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `acestep-v15-turbo/model.safetensors` | 4,787,825,604 | `3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7` |
| `Qwen3-Embedding-0.6B/model.safetensors` | 1,191,586,416 | `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd` |
| `vae/diffusion_pytorch_model.safetensors` | 337,431,388 | `da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0` |
| `acestep-v15-turbo/silence_latent.pt` | 3,841,215 | `a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b` |

The publisher's initialization checks for the 1.7B LM even when generation skips LM inference. If that directory is missing, it attempts to download the complete bundle. Initialization may also replace the checkpoint's Python code with a different version from its own source tree. Studio's existing upstream adapter disables CPU offload and compilation. Those settings and implicit downloads make the current adapter unsuitable for the managed laptop profile. [Publisher checkpoint precheck](https://github.com/ACE-Music/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/model_downloader.py) · [Publisher initialization](https://github.com/ACE-Music/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/core/generation/handler/init_service_downloads.py) · [Studio adapter](../studio_audio/server.py)
