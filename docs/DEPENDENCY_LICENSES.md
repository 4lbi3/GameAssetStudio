# Dependency licenses

Reviewed on 7 December 2026. This inventory records the terms of software installed with Studio. The fork’s licensing goal concerns the assets a developer ships in a paid game. Using a GPL or LGPL tool locally generally leaves ordinary exported images and sounds outside its redistribution obligations. Review the model terms for commercial generation and output use, along with rights in the inputs. [Using exports in a commercial game](../README.md#using-exports-in-a-commercial-game)

## Native Studio on Windows

The base install resolves to 23 direct and transitive Python distributions for CPython 3.12 on Windows x86-64. The table links the exact wheel inspected, including its PyPI SHA-256. We matched every downloaded file against its published digest and read its package metadata and available license notices. The native requirements lock pins these versions. The table records the main declared license. Bundled libraries have their own notices. [Reproducible native setup](REPRODUCIBLE_SETUP.md)

| Python distribution | Declared license or applicable notice | Inspected artifact |
| --- | --- | --- |
| aiohappyeyeballs 2.7.1 | PSF-2.0 | [Wheel](https://files.pythonhosted.org/packages/71/43/1947f06babed6b3f1d7f38b0c767f52df66bfb2bc10b468c4a7de9eceff2/aiohappyeyeballs-2.7.1-py3-none-any.whl#sha256=9243213661e29250eb41368e5daa826fc017156c3b8a11440826b2e3ed376472) |
| aiohttp 3.14.5 | Apache-2.0 AND MIT | [Wheel](https://files.pythonhosted.org/packages/ae/ce/1f08114679d49655b30a6e0a29858375c94b82c1de1a0bd0a20c2fee8b02/aiohttp-3.14.5-cp312-cp312-win_amd64.whl#sha256=2cc38a4f2b516bef1714e690df87a0e043faf1a7693c82d860091684453d5111) |
| aiosignal 1.4.0 | Apache-2.0 | [Wheel](https://files.pythonhosted.org/packages/fb/76/641ae371508676492379f16e2fa48f4e2c11741bd63c48be4b12a6b09cba/aiosignal-1.4.0-py3-none-any.whl#sha256=053243f8b92b990551949e63930a839ff0cf0b0ebbe0597b0f3fb19e1a0fe82e) |
| attrs 26.1.0 | MIT | [Wheel](https://files.pythonhosted.org/packages/64/b4/17d4b0b2a2dc85a6df63d1157e028ed19f90d4cd97c36717afef2bc2f395/attrs-26.1.0-py3-none-any.whl#sha256=c647aa4a12dfbad9333ca4e71fe62ddc36f4e63b2d260a37a8b83d2f043ac309) |
| cffi 2.1.1 | MIT-0 | [Wheel](https://files.pythonhosted.org/packages/d9/79/615cc094e2fb508cade7de88d3b4f6c4ec2bab695c97bce9153dc65aadf5/cffi-2.1.1-cp312-cp312-win_amd64.whl#sha256=f53e442b08449d42821fa4a4fba000095af9f62742a500f978a9f557ec44339a) |
| flatbuffers 25.12.19 | Apache-2.0 classifier | [Wheel](https://files.pythonhosted.org/packages/e8/2d/d2a548598be01649e2d46231d151a6c56d10b964d94043a335ae56ea2d92/flatbuffers-25.12.19-py2.py3-none-any.whl#sha256=7634f50c427838bb021c2d66a3d1168e9d199b0607e6329399f04846d42e20b4) |
| frozenlist 1.8.0 | Apache-2.0 | [Wheel](https://files.pythonhosted.org/packages/b8/af/38e51a553dd66eb064cdf193841f16f077585d4d28394c2fa6235cb41765/frozenlist-1.8.0-cp312-cp312-win_amd64.whl#sha256=34187385b08f866104f0c0617404c8eb08165ab1272e884abc89c112e9c00746) |
| idna 3.21 | BSD-3-Clause | [Wheel](https://files.pythonhosted.org/packages/1a/b2/3b613e8a32f9de30d202ae40031f4946248eb716797a3ecb4fc9d9610ef5/idna-3.21-py3-none-any.whl#sha256=387ab0bbea1ee7a196ea5b24eb007bad0242cc3127fe96713939942bc9e720d7) |
| multidict 7.2.1 | Apache-2.0 | [Wheel](https://files.pythonhosted.org/packages/68/d5/64108a33c21bde81454b5a400d16baa1378a7d01599de64b131c3e3e3114/multidict-7.2.1-cp312-cp312-win_amd64.whl#sha256=781ca5dfc2f1d58e47f52216a0c1c7e1ba91ce8aa235459e20de2d402af77fb3) |
| numpy 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | [Wheel](https://files.pythonhosted.org/packages/d1/71/b1ce51834c21020d189332979d38ba7350eb6cd7ca8c8ec424a663b0ca6f/numpy-2.5.5-cp312-cp312-win_amd64.whl#sha256=919eb420662b0b4ba34889df503f3d5329775b0c1d5f7e5f5af4fba8315b1e30) |
| onnxruntime 1.32.0 | MIT | [Wheel](https://files.pythonhosted.org/packages/a9/3e/27039badc39a1b01628b6b40b1ff1bf4a886e6dfb2f311c483606b7c86f7/onnxruntime-1.32.0-cp312-cp312-win_amd64.whl#sha256=efe7456952c243a05a53d5b8732953625144642c2f3989094277f6217f0c0c40) |
| opencv-python-headless 5.1.0.95 | MIT packaging, Apache-2.0 OpenCV | [Wheel](https://files.pythonhosted.org/packages/26/d1/a52c8d8e1cecf86725930170dfba1c7c1f59674ac8f131e96583aa41433d/opencv_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl#sha256=2fd11ce2e88feb28869ad5762a31546ce0062e7c55c130c425ccd3918a19e4fa) |
| packaging 26.4 | Apache-2.0 OR BSD-2-Clause | [Wheel](https://files.pythonhosted.org/packages/ba/7b/5504f91c9c2733f693d7759e50ede5d27119d4da7e5836c46d3b5ff81d56/packaging-26.4-py3-none-any.whl#sha256=81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2) |
| pillow 13.0.0 | MIT-CMU | [Wheel](https://files.pythonhosted.org/packages/ff/cd/73a79ecdc822076002eb24b5e1e4a530b0bb5310fcb6d239abbec877110b/pillow-13.0.0-cp312-cp312-win_amd64.whl#sha256=ff3fe9eb621fbb9db4c4be33ab946f6bac5f98ab50ca8d3260503653656c961b) |
| propcache 0.5.4 | Apache-2.0 | [Wheel](https://files.pythonhosted.org/packages/58/7b/6e8ef26f6d510a7916064fec68d55fcbfbdf7eb01e377480d66a122152d8/propcache-0.5.4-cp312-cp312-win_amd64.whl#sha256=98914de2c4d7f0f9f4a8c6ea4bf05841f4175796941e3ef7d47eb718f22311fb) |
| protobuf 7.36.2 | BSD-3-Clause | [Wheel](https://files.pythonhosted.org/packages/8a/55/b77bda4e5e5f5971fb51b07663694690e9afdb9402136c16a522bd621cad/protobuf-7.36.2-cp310-abi3-win_amd64.whl#sha256=a300819d441e078a5608c0d3c709796bb548136058fda017ae51d425b44fd353) |
| psutil 7.2.2 | BSD-3-Clause | [Wheel](https://files.pythonhosted.org/packages/b4/90/e2159492b5426be0c1fef7acba807a03511f97c5f86b3caeda6ad92351a7/psutil-7.2.2-cp37-abi3-win_amd64.whl#sha256=eb7e81434c8d223ec4a219b5fc1c47d0417b12be7ea866e24fb5ad6e84b3d988) |
| pycparser 3.12 | BSD-3-Clause | [Wheel](https://files.pythonhosted.org/packages/b6/ae/315bbeee126a769cbde43cf4908acb4b40408d8bf8bbf334dd7368d8dadf/pycparser-3.12-py3-none-any.whl#sha256=a076f3f489b39b43ed13563a1dafe42447445bec2e294154ec5c57fcdda4c85e) |
| pywin32 312 | PSF classifier, component-specific notices | [Wheel](https://files.pythonhosted.org/packages/03/d9/77040d3b43df3f3be32ea289433d660d2727f5ba327bc73be835127d9d60/pywin32-312-cp312-cp312-win_amd64.whl#sha256=b457f6d628a47e8a7346ce22acb7e1a46a4a78b52e1d17e1af56871bd19a93bc) |
| scipy 1.18.1 | BSD-3-Clause (SciPy) | [Wheel](https://files.pythonhosted.org/packages/39/e7/979fd14e75008623df31ba70d6bb144700f68feadcea042021c06a05bf82/scipy-1.18.1-cp312-cp312-win_amd64.whl#sha256=5e4d44984abc0020154ea81b247adeddcc3ac5527b975ff798bd1ba0adc513c2) |
| soundfile 0.14.0 | BSD-3-Clause (Python wrapper) | [Wheel](https://files.pythonhosted.org/packages/ed/97/b39c18ac1df45e755ca22b8b00e872929da5d107998a207a5e4ac831bfda/soundfile-0.14.0-py2.py3-none-win_amd64.whl#sha256=299491d3499460fb1b74bb4bd78b57ffc2d243a5fafa7b6ec1b264875c78453e) |
| typing_extensions 4.16.0 | PSF-2.0 | [Wheel](https://files.pythonhosted.org/packages/49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80/typing_extensions-4.16.0-py3-none-any.whl#sha256=481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8) |
| yarl 1.25.1 | Apache-2.0 | [Wheel](https://files.pythonhosted.org/packages/bb/cc/51a7b4abf4ac593b8e7eb3794b28e5a35ae26eed8bc04787628d215af82f/yarl-1.25.1-cp312-cp312-win_amd64.whl#sha256=7d575b54cb3863ef9bc290ea4b009999d55dc237326131e4853cf33e888fee03) |

### Binary components that affect redistribution

- **SoundFile.** The Windows wheel includes libsndfile under the LGPL. Its `licensing/license_notes.md` also lists libmp3lame under LGPL-2+ and libmpg123 under LGPL-2.1.
- **OpenCV.** The wheel's `cv2/LICENSE-3RD-PARTY.txt` identifies bundled FFmpeg under LGPL-2.1. The separate FFmpeg and ffprobe executables on PATH also need their own review. The Linux test host's `ffmpeg -L` reports GPL-2.0-or-later for Debian FFmpeg 7.1.5. Windows users choose their own build. [FFmpeg licensing](https://ffmpeg.org/legal.html)
- **NumPy and SciPy.** The Windows wheel notices cover OpenBLAS, LAPACK and the GCC runtime with the GCC Runtime Library Exception. Retain the component notices alongside the main BSD terms.
- **pywin32.** The wheel includes BSD-style notices for Win32/COM, an MIT MAPI stub and LGPL-2.1 text for adodbapi. The PSF classifier alone does not describe the wheel.
- **Pillow and ONNX Runtime.** Pillow includes third-party notices in its `LICENSE`. ONNX Runtime ships `onnxruntime/ThirdPartyNotices.txt` alongside its MIT license. The FlatBuffers wheel declares Apache-2.0 in metadata and omits the license text. [FlatBuffers license](https://github.com/google/flatbuffers/blob/master/LICENSE)

The interpreter has a separate PSF license and bundled notices. A Windows installer that redistributes Python, FFmpeg or additional DLLs needs to account for the exact builds it ships. [Python license](https://docs.python.org/3.12/license.html)

## Optional image and video backend

The pinned ComfyUI source is GPLv3. The pinned ComfyUI-GGUF extension uses Apache-2.0. The installed frontend and embedded documentation also carry GPLv3. The frontend package lacks a license declaration in wheel metadata, so its tagged source was checked separately. [ComfyUI license](https://github.com/Comfy-Org/ComfyUI/blob/cdbb7ff516edcaca402a13e6ce9f28dbed743c0b/LICENSE) · [GGUF extension license](https://github.com/city96/ComfyUI-GGUF/blob/6ea2651e7df66d7585f6ffee804b20e92fb38b8a/LICENSE) · [Frontend v1.59.11 license](https://github.com/Comfy-Org/ComfyUI_frontend/blob/v1.59.11/LICENSE)

These 88 distributions were present in the Linux CPU backend used for testing. The entries transcribe package license declarations, supplemented by the bundled comfy-aimdo license and the tagged frontend source. A CUDA installation adds driver and runtime components governed by their own terms. PyTorch and torchvision below refer to the installed CPU builds. [PyTorch release wheels](https://download.pytorch.org/whl/cpu/) · [NVIDIA CUDA license](https://docs.nvidia.com/cuda/eula/index.html)

| Distribution | Declared license or notice |
| --- | --- |
| [aiohappyeyeballs 2.7.1](https://pypi.org/project/aiohappyeyeballs/2.7.1/) | PSF |
| [aiohttp 3.14.5](https://pypi.org/project/aiohttp/3.14.5/) | Apache-2.0 AND MIT |
| [aiosignal 1.4.0](https://pypi.org/project/aiosignal/1.4.0/) | Apache-2.0 |
| [alembic 1.20.1](https://pypi.org/project/alembic/1.20.1/) | MIT |
| [annotated-doc 0.0.7](https://pypi.org/project/annotated-doc/0.0.7/) | MIT |
| [annotated-types 0.8.0](https://pypi.org/project/annotated-types/0.8.0/) | MIT |
| [anyio 4.16.0](https://pypi.org/project/anyio/4.16.0/) | MIT |
| [attrs 26.1.0](https://pypi.org/project/attrs/26.1.0/) | MIT |
| [av 19.0.2](https://pypi.org/project/av/19.0.2/) | BSD-3-Clause |
| [blake3 1.0.12](https://pypi.org/project/blake3/1.0.12/) | CC0-1.0 OR Apache-2.0 |
| [certifi 2026.11.20](https://pypi.org/project/certifi/2026.11.20/) | MPL-2.0 |
| [charset-normalizer 3.5.3](https://pypi.org/project/charset-normalizer/3.5.3/) | MIT |
| [click 8.5.1](https://pypi.org/project/click/8.5.1/) | BSD-3-Clause |
| [comfy-aimdo 0.6.0](https://pypi.org/project/comfy-aimdo/0.6.0/) | GPLv3 (wheel LICENSE) |
| [comfy-angle 0.1.1](https://pypi.org/project/comfy-angle/0.1.1/) | BSD-3-Clause |
| [comfy-kitchen 0.2.42](https://pypi.org/project/comfy-kitchen/0.2.42/) | Apache-2.0 |
| [comfyui-embedded-docs 0.5.17](https://pypi.org/project/comfyui-embedded-docs/0.5.17/) | GPL-3.0 |
| [comfyui-workflow-templates-core 0.3.404](https://pypi.org/project/comfyui-workflow-templates-core/0.3.404/) | MIT |
| [comfyui-workflow-templates-json 0.1.139](https://pypi.org/project/comfyui-workflow-templates-json/0.1.139/) | MIT |
| [comfyui-workflow-templates-media-api 0.3.84](https://pypi.org/project/comfyui-workflow-templates-media-api/0.3.84/) | MIT |
| [comfyui-workflow-templates-media-assets-01 0.1.48](https://pypi.org/project/comfyui-workflow-templates-media-assets-01/0.1.48/) | MIT |
| [comfyui-workflow-templates-media-assets-02 0.1.36](https://pypi.org/project/comfyui-workflow-templates-media-assets-02/0.1.36/) | MIT |
| [comfyui-workflow-templates-media-image 0.3.160](https://pypi.org/project/comfyui-workflow-templates-media-image/0.3.160/) | MIT |
| [comfyui-workflow-templates-media-other 0.3.229](https://pypi.org/project/comfyui-workflow-templates-media-other/0.3.229/) | MIT |
| [comfyui-workflow-templates-media-video 0.3.101](https://pypi.org/project/comfyui-workflow-templates-media-video/0.3.101/) | MIT |
| [comfyui_frontend_package 1.59.11](https://pypi.org/project/comfyui_frontend_package/1.59.11/) | GPLv3 (tagged source) |
| [comfyui_workflow_templates 0.11.114](https://pypi.org/project/comfyui_workflow_templates/0.11.114/) | MIT |
| [einops 0.8.2](https://pypi.org/project/einops/0.8.2/) | MIT |
| [filelock 4.2.4](https://pypi.org/project/filelock/4.2.4/) | MIT |
| [frozenlist 1.8.0](https://pypi.org/project/frozenlist/1.8.0/) | Apache-2.0 |
| [fsspec 2026.9.0](https://pypi.org/project/fsspec/2026.9.0/) | BSD-3-Clause |
| [gguf 0.19.0](https://pypi.org/project/gguf/0.19.0/) | MIT |
| [h11 0.16.0](https://pypi.org/project/h11/0.16.0/) | MIT |
| [hf-xet 1.8.0](https://pypi.org/project/hf-xet/1.8.0/) | Apache-2.0 |
| [httpcore2 2.18.0](https://pypi.org/project/httpcore2/2.18.0/) | BSD-3-Clause |
| [httpx2 2.18.0](https://pypi.org/project/httpx2/2.18.0/) | BSD-3-Clause |
| [huggingface_hub 2.6.0](https://pypi.org/project/huggingface_hub/2.6.0/) | Apache-2.0 |
| [idna 3.21](https://pypi.org/project/idna/3.21/) | BSD-3-Clause |
| [Jinja2 3.1.6](https://pypi.org/project/Jinja2/3.1.6/) | BSD (see notice) |
| [kernels 0.19.1](https://pypi.org/project/kernels/0.19.1/) | Apache-2.0 |
| [kornia 0.9.2](https://pypi.org/project/kornia/0.9.2/) | Apache-2.0 |
| [kornia_rs 0.2.0](https://pypi.org/project/kornia_rs/0.2.0/) | Apache-2.0 |
| [Mako 1.4.3](https://pypi.org/project/Mako/1.4.3/) | MIT |
| [markdown-it-py 4.3.0](https://pypi.org/project/markdown-it-py/4.3.0/) | MIT |
| [MarkupSafe 3.0.3](https://pypi.org/project/MarkupSafe/3.0.3/) | BSD-3-Clause |
| [mdurl 0.1.2](https://pypi.org/project/mdurl/0.1.2/) | MIT |
| [mpmath 1.3.0](https://pypi.org/project/mpmath/1.3.0/) | BSD (see notice) |
| [multidict 7.2.1](https://pypi.org/project/multidict/7.2.1/) | Apache-2.0 |
| [networkx 3.7](https://pypi.org/project/networkx/3.7/) | BSD-3-Clause |
| [numpy 2.5.4](https://pypi.org/project/numpy/2.5.4/) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [packaging 26.4](https://pypi.org/project/packaging/26.4/) | Apache-2.0 OR BSD-2-Clause |
| [pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/) | MIT-CMU |
| [propcache 0.5.4](https://pypi.org/project/propcache/0.5.4/) | Apache-2.0 |
| [protobuf 7.36.2](https://pypi.org/project/protobuf/7.36.2/) | BSD-3-Clause |
| [psutil 7.2.2](https://pypi.org/project/psutil/7.2.2/) | BSD-3-Clause |
| [pydantic 2.14.4](https://pypi.org/project/pydantic/2.14.4/) | MIT |
| [pydantic-settings 2.16.4](https://pypi.org/project/pydantic-settings/2.16.4/) | MIT |
| [pydantic_core 2.50.5](https://pypi.org/project/pydantic_core/2.50.5/) | MIT |
| [Pygments 2.21.0](https://pypi.org/project/Pygments/2.21.0/) | BSD-2-Clause |
| [PyOpenGL 3.1.10](https://pypi.org/project/PyOpenGL/3.1.10/) | BSD (see notice) |
| [python-dotenv 1.2.4](https://pypi.org/project/python-dotenv/1.2.4/) | BSD-3-Clause |
| [PyYAML 6.0.4](https://pypi.org/project/PyYAML/6.0.4/) | MIT |
| [regex 2026.12.6](https://pypi.org/project/regex/2026.12.6/) | Apache-2.0 AND CNRI-Python |
| [requests 2.34.2](https://pypi.org/project/requests/2.34.2/) | Apache-2.0 |
| [rich 15.0.0](https://pypi.org/project/rich/15.0.0/) | MIT |
| [safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/) | Apache-2.0 |
| [scipy 1.18.1](https://pypi.org/project/scipy/1.18.1/) | BSD (see notice) |
| [sentencepiece 0.2.3](https://pypi.org/project/sentencepiece/0.2.3/) | Apache-2.0 |
| [setuptools 78.1.0](https://pypi.org/project/setuptools/78.1.0/) | MIT |
| [shellingham 1.5.4](https://pypi.org/project/shellingham/1.5.4/) | ISC |
| [simpleeval 1.0.8](https://pypi.org/project/simpleeval/1.0.8/) | MIT |
| [spandrel 0.4.2](https://pypi.org/project/spandrel/0.4.2/) | MIT |
| [SQLAlchemy 2.1.10](https://pypi.org/project/SQLAlchemy/2.1.10/) | MIT |
| [sympy 1.14.0](https://pypi.org/project/sympy/1.14.0/) | BSD (see notice) |
| [tokenizers 0.23.3](https://pypi.org/project/tokenizers/0.23.3/) | Apache-2.0 |
| [tomlkit 0.15.3](https://pypi.org/project/tomlkit/0.15.3/) | MIT |
| torch 2.15.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| [torchsde 0.2.6](https://pypi.org/project/torchsde/0.2.6/) | Apache-2.0 |
| torchvision 0.29.2+cpu | BSD |
| [tqdm 4.70.1](https://pypi.org/project/tqdm/4.70.1/) | MPL-2.0 AND MIT |
| [trampoline 0.1.2](https://pypi.org/project/trampoline/0.1.2/) | MIT |
| [transformers 5.26.0](https://pypi.org/project/transformers/5.26.0/) | Apache-2.0 |
| [truststore 0.10.5](https://pypi.org/project/truststore/0.10.5/) | MIT |
| [typer 0.29.3](https://pypi.org/project/typer/0.29.3/) | MIT |
| [typing-inspection 0.4.5](https://pypi.org/project/typing-inspection/0.4.5/) | MIT |
| [typing_extensions 4.16.0](https://pypi.org/project/typing_extensions/4.16.0/) | PSF-2.0 |
| [urllib3 2.8.0](https://pypi.org/project/urllib3/2.8.0/) | MIT |
| [yarl 1.25.1](https://pypi.org/project/yarl/1.25.1/) | Apache-2.0 |

## Optional neural audio dependencies

The upstream audio installation names the following 52 Python projects directly. For pinned requirements the table uses the specified release. For unpinned requirements it records the PyPI release inspected on the review date. These are publisher declarations and archive checks. They do not constitute a resolved CUDA installation. The deployment also clones ACE-Step from a moving branch and installs native audio tools. [Audio deployment recipe](../Dockerfile.audio) · [ACE-Step project license](https://github.com/ace-step/ACE-Step-1.5/blob/main/LICENSE)

**Review EnCodec 0.1.1 for neural audio workflows that use it in commercial production.** Its presence in an optional installation does not impose CC-BY-NC on unrelated game assets or procedural audio. Its PyPI source archive contains a CC-BY-NC-4.0 license. The current upstream repository describes its code as MIT. Use the terms accompanying the artifact when assessing the existing deployment. The audio recipe also names GPL-licensed pykakasi. [EnCodec 0.1.1](https://pypi.org/project/encodec/0.1.1/) · [Upstream EnCodec license statement](https://github.com/facebookresearch/encodec#license)

| Direct dependency and release examined | Declared license or notice |
| --- | --- |
| [accelerate 1.12.0](https://pypi.org/project/accelerate/1.12.0/) | Apache-2.0 |
| [aiohttp 3.14.5](https://pypi.org/project/aiohttp/3.14.5/) | Apache-2.0 AND MIT |
| [alias-free-torch 0.0.6](https://pypi.org/project/alias-free-torch/0.0.6/) | Apache-2.0 (wheel license) |
| [auraloss 0.4.0](https://pypi.org/project/auraloss/0.4.0/) | Apache-2.0 |
| [chatterbox-tts 0.1.7](https://pypi.org/project/chatterbox-tts/0.1.7/) | MIT |
| [conformer 0.3.2](https://pypi.org/project/conformer/0.3.2/) | MIT |
| [datasets 3.6.0](https://pypi.org/project/datasets/3.6.0/) | Apache-2.0 |
| [descript-audio-codec 1.0.0](https://pypi.org/project/descript-audio-codec/1.0.0/) | MIT |
| [diffusers 0.35.2](https://pypi.org/project/diffusers/0.35.2/) | Apache-2.0 |
| [diskcache 5.6.3](https://pypi.org/project/diskcache/5.6.3/) | Apache-2.0 |
| [einops 0.8.2](https://pypi.org/project/einops/0.8.2/) | MIT |
| [einops-exts 0.0.4](https://pypi.org/project/einops-exts/0.0.4/) | MIT |
| [einx 0.4.3](https://pypi.org/project/einx/0.4.3/) | MIT |
| [ema-pytorch 0.8.3](https://pypi.org/project/ema-pytorch/0.8.3/) | MIT |
| [encodec 0.1.1](https://pypi.org/project/encodec/0.1.1/) | CC-BY-NC-4.0 |
| [huggingface-hub 0.36.2](https://pypi.org/project/huggingface-hub/0.36.2/) | Apache-2.0 |
| [hyper-connections 0.4.11](https://pypi.org/project/hyper-connections/0.4.11/) | MIT |
| [k-diffusion 0.1.1.post1](https://pypi.org/project/k-diffusion/0.1.1.post1/) | MIT |
| [librosa 1.0.1](https://pypi.org/project/librosa/1.0.1/) | ISC |
| [local-attention 1.11.2](https://pypi.org/project/local-attention/1.11.2/) | MIT |
| [loguru 0.8.0](https://pypi.org/project/loguru/0.8.0/) | MIT |
| [numpy 2.5.5](https://pypi.org/project/numpy/2.5.5/) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [omegaconf 2.4.0](https://pypi.org/project/omegaconf/2.4.0/) | BSD (see notice) |
| [onnx 1.23.2](https://pypi.org/project/onnx/1.23.2/) | Apache-2.0 |
| [onnxruntime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) | MIT |
| [peft 0.22.0](https://pypi.org/project/peft/0.22.0/) | Apache-2.0 |
| [protobuf 7.36.2](https://pypi.org/project/protobuf/7.36.2/) | BSD-3-Clause |
| [pykakasi 2.3.0](https://pypi.org/project/pykakasi/2.3.0/) | GPL-3.0-or-later |
| [pyloudnorm 0.2.0](https://pypi.org/project/pyloudnorm/0.2.0/) | MIT |
| [PyWavelets 1.10.0](https://pypi.org/project/PyWavelets/1.10.0/) | MIT AND BSD-3-Clause |
| [PyYAML 6.0.4](https://pypi.org/project/PyYAML/6.0.4/) | MIT |
| [qwen-tts 0.1.1](https://pypi.org/project/qwen-tts/0.1.1/) | Apache-2.0 |
| [resemble-perth 1.0.1](https://pypi.org/project/resemble-perth/1.0.1/) | MIT |
| [s3tokenizer 0.3.0](https://pypi.org/project/s3tokenizer/0.3.0/) | Apache-2.0 |
| [safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/) | Apache-2.0 |
| [scipy 1.18.1](https://pypi.org/project/scipy/1.18.1/) | BSD (see notice) |
| [sentencepiece 0.2.3](https://pypi.org/project/sentencepiece/0.2.3/) | Apache-2.0 |
| [soundfile 0.14.0](https://pypi.org/project/soundfile/0.14.0/) | BSD (see notice) |
| [sox 1.5.0](https://pypi.org/project/sox/1.5.0/) | BSD-3-Clause |
| [spacy-pkuseg 1.0.2](https://pypi.org/project/spacy-pkuseg/1.0.2/) | MIT |
| [stable-audio-tools 0.0.20](https://pypi.org/project/stable-audio-tools/0.0.20/) | MIT (source archive license) |
| [tangoflux 0.1.0](https://pypi.org/project/tangoflux/0.1.0/) | Undeclared in package metadata. No license file in the source archive. |
| [toml 0.10.2](https://pypi.org/project/toml/0.10.2/) | MIT |
| [torch 2.15.0](https://pypi.org/project/torch/2.15.0/) | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| [torch-einops-utils 0.2.10](https://pypi.org/project/torch-einops-utils/0.2.10/) | MIT |
| [torchaudio 2.11.1](https://pypi.org/project/torchaudio/2.11.1/) | BSD (see notice) |
| [torchlibrosa 0.1.0](https://pypi.org/project/torchlibrosa/0.1.0/) | MIT |
| [torchvision 0.29.2](https://pypi.org/project/torchvision/0.29.2/) | BSD |
| [tqdm 4.70.1](https://pypi.org/project/tqdm/4.70.1/) | MPL-2.0 AND MIT |
| [transformers 4.57.3](https://pypi.org/project/transformers/4.57.3/) | Apache-2.0 |
| [v-diffusion-pytorch 0.0.2](https://pypi.org/project/v-diffusion-pytorch/0.0.2/) | MIT |
| [vector-quantize-pytorch 1.34.1](https://pypi.org/project/vector-quantize-pytorch/1.34.1/) | MIT |

## Coverage limits

The review covers the artifacts and versions listed above. Remaining work includes the exact Windows NVIDIA driver and CUDA-enabled inference wheels, transitive optional audio packages, native codecs and their build options, third-party notices inside redistributed binaries and frontend bundles, and a license check for each chosen model file at an immutable revision. Development tools and the optional OS/container images are outside the native install inventory. None of those optional neural packages or model weights is needed to launch the base UI, edit imported sprites or use procedural audio. [Laptop model review](LAPTOP_MODELS.md)
