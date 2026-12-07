# Reproducible native setup

## Studio and its CPU checks

Use CPython 3.12. Install FFmpeg and ffprobe on PATH for media features. Run the existing native quickstart from the repository root. [Native quickstart](../README.md#start-natively-from-a-terminal)

`requirements.txt` pins the direct and transitive Studio dependencies. Its Windows markers select the extra launcher packages. The native CPU workflow installs the same lock plus `requirements-test.txt` on Windows and Ubuntu x86-64. The tests cover launcher shutdown, backend revision checks, model-library contracts, project and queue persistence, exports, asset QA, audio routing, and telemetry reporting. They use local fixtures or test servers and run without model weights, GPU, a running Studio or ComfyUI. [Native CPU workflow](../.github/workflows/native-ci.yml)

To reproduce the CI checks, activate the Studio virtual environment and run the install and test commands from the workflow. When updating dependencies, edit the corresponding `.in` file and regenerate the locks from the repository root with uv.

```text
uv pip compile requirements.in --python-version 3.12 --universal --no-build --output-file requirements.txt
uv pip compile requirements-test.in --constraint requirements.txt --python-version 3.12 --universal --no-build --output-file requirements-test.txt
```

Use `--upgrade` to refresh all versions or `--upgrade-package <name>` to refresh a selected package, then rerun the CPU checks. Update the native lock before the test lock so both files agree on shared dependencies.

## Optional ComfyUI backend

Install Git first. Starting from the Studio repository root with the Studio Python environment active, choose a separate location for the backend. The example uses a sibling directory and works in PowerShell and Bash.

```text
python scripts/setup_comfyui.py checkout ../studio-comfyui
python scripts/setup_comfyui.py check ../studio-comfyui
```

The helper fetches the exact Studio-tested Git revisions, placing the GGUF extension inside the backend's `custom_nodes/ComfyUI-GGUF` directory. It verifies both revisions and any changes to tracked source files. A mismatched checkout must be moved aside or you can choose another location. `check` uses local Git metadata and works offline. [ComfyUI revision](https://github.com/Comfy-Org/ComfyUI/commit/cdbb7ff516edcaca402a13e6ce9f28dbed743c0b) · [ComfyUI-GGUF revision](https://github.com/city96/ComfyUI-GGUF/commit/6ea2651e7df66d7585f6ffee804b20e92fb38b8a)

Create a separate environment for the backend and install the PyTorch and torchvision builds for your CPU or GPU driver. The RTX 3060 verification used Windows x86-64, Python 3.12.14, PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130. Use the build for your platform from the PyTorch installation selector, replacing `pip` or `pip3` with the backend Python and `-m pip` as shown below. The backend source pins some of its Python packages. Its remaining dependencies resolve when installed and `check --python` reports the resulting versions. [PyTorch installation selector](https://docs.pytorch.org/get-started/locally/)

### Windows PowerShell

```powershell
python -m venv ../studio-comfyui/.venv
$comfyPython = '../studio-comfyui/.venv/Scripts/python.exe'
# Run the PyTorch install command with & $comfyPython first.
& $comfyPython -m pip install -r ../studio-comfyui/requirements.txt -r ../studio-comfyui/custom_nodes/ComfyUI-GGUF/requirements.txt
& $comfyPython -m pip check
python scripts/setup_comfyui.py check ../studio-comfyui --python $comfyPython
.\Start-Studio.bat --comfy-dir ../studio-comfyui --comfy-python $comfyPython
```

### Linux Bash

```bash
python -m venv ../studio-comfyui/.venv
comfy_python=../studio-comfyui/.venv/bin/python
# Use "$comfy_python" for the PyTorch install command first.
"$comfy_python" -m pip install -r ../studio-comfyui/requirements.txt -r ../studio-comfyui/custom_nodes/ComfyUI-GGUF/requirements.txt
"$comfy_python" -m pip check
python scripts/setup_comfyui.py check ../studio-comfyui --python "$comfy_python"
./start-studio.sh --comfy-dir ../studio-comfyui --comfy-python "$comfy_python"
```

Add `--comfy-cpu` to the launch command when using CPU builds of PyTorch. Import the model weights you need from the Studio model library after launching.
