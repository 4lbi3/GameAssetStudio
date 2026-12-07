"""Run native Studio services for the lifetime of the launching terminal."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def windows_session():
    """Let the kernel release all descendants even on abrupt console closure."""
    import psutil
    import win32api
    import win32job

    # pywin32 accepts an empty string for an unnamed job.
    job = win32job.CreateJobObject(None, "")
    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    # The kernel closes this non-inheritable handle as the process exits.
    # Closing it from a Python finalizer would also kill this supervisor.
    job.Detach()
    for parent in psutil.Process().parents():
        try:
            if parent.name().lower() in {"powershell.exe", "pwsh.exe"}:
                return parent
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return None


def stop_services(children):
    # Workers spawned by each service inherit its POSIX process group. Windows
    # descendants also belong to the supervisor's kill-on-close Job Object.
    for proc in reversed(children):
        if os.name == "nt":
            if proc.poll() is None:
                proc.terminate()
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 5
    for proc in children:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
    if os.name != "nt":
        for proc in children:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for proc in children:
        proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-dir", type=Path, default=os.environ.get("COMFYUI_DIR"),
                        help="Start a local ComfyUI checkout with Studio (default: COMFYUI_DIR)")
    parser.add_argument("--comfy-python", type=Path, default=os.environ.get("COMFYUI_PYTHON"),
                        help="Python executable with ComfyUI dependencies (default: COMFYUI_PYTHON)")
    parser.add_argument("--comfy-cpu", action="store_true", help="Run the managed ComfyUI backend on CPU")
    parser.add_argument("--audio-python", type=Path, default=os.environ.get("STUDIO_AUDIO_PYTHON"),
                        help="Python executable for the optional neural audio runtime")
    parser.add_argument("--klein-weights", choices=("fp8", "gguf"), default="fp8")
    parser.add_argument("--klein-vae", choices=("tiny", "full"), default="tiny")
    parser.add_argument("--wan-vae", choices=("cuda", "cpu"), default="cuda",
                        help="Device for tiled Wan Lite video decoding (default: cuda)")
    parser.add_argument("--no-browser", action="store_true", help="Print the model library URL without opening a browser")
    parser.add_argument("--profile", choices=("laptop-6gb", "upstream"), default="laptop-6gb",
                        help="Native model catalog and GPU memory policy (default: laptop-6gb)")
    args = parser.parse_args()
    if (args.comfy_python or args.comfy_cpu) and not args.comfy_dir:
        parser.error("ComfyUI options require a checkout via --comfy-dir or COMFYUI_DIR")

    env = os.environ.copy()
    env["STUDIO_GPU_PROFILE"] = args.profile
    env["STUDIO_KLEIN_VARIANT"] = args.klein_weights
    env["STUDIO_KLEIN_CODEC"] = args.klein_vae
    env["STUDIO_WAN_VAE"] = "cpu" if args.comfy_cpu else args.wan_vae
    laptop = args.profile == "laptop-6gb"
    studio_port = int(env.get("STUDIO_PORT", "8190"))
    audio_port = int(env.get("AUDIO_PORT", "8192"))
    if studio_port == audio_port or not all(0 < port <= 65535 for port in (studio_port, audio_port)):
        parser.error("Choose distinct STUDIO_PORT and AUDIO_PORT values between 1 and 65535")
    env["STUDIO_BIND_HOST"] = "127.0.0.1"
    env["AUDIO_SERVICE_URL"] = f"http://127.0.0.1:{audio_port}"
    env.setdefault("AUDIO_MODELS_DIR", str(ROOT / "models" / "audio"))
    env.setdefault("COMFYUI_URL", "http://127.0.0.1:8188")
    env["STUDIO_NATIVE"] = "1"
    env["STUDIO_OPEN_MODEL_LIBRARY"] = "0" if args.no_browser else "1"

    env["STUDIO_MANAGED_COMFY"] = "1" if args.comfy_dir else "0"
    services = []
    if args.comfy_dir:
        comfy = args.comfy_dir.resolve()
        if not (comfy / "main.py").is_file():
            parser.error(f"Missing ComfyUI entry point in {comfy}")
        if 8188 in (audio_port, studio_port):
            parser.error("Local ComfyUI requires port 8188")
        env["COMFYUI_URL"] = "http://127.0.0.1:8188"
        interpreter = str(args.comfy_python.absolute()) if args.comfy_python else sys.executable
        memory_flags = ["--cpu"] if args.comfy_cpu else ["--novram" if laptop else "--lowvram"]
        if laptop:
            memory_flags += ["--cpu-vae", "--cache-none", "--disable-smart-memory", "--reserve-vram", "1",
                             "--disable-cuda-malloc", "--disable-async-offload", "--preview-method", "none"]
        services.append(("ComfyUI", comfy, [
            interpreter, "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
            *memory_flags, "--models-directory", str(ROOT / "models"),
            "--input-directory", str(ROOT / "input"), "--output-directory", str(ROOT / "output"),
            "--extra-model-paths-config", str(ROOT / "scripts" / "studio_nodes.yaml"),
        ]))
    audio_python = str(args.audio_python.resolve(strict=True)) if args.audio_python else sys.executable
    services.extend([
        ("Audio Studio", ROOT, [audio_python, "-u", "studio_audio/server.py"]),
        ("Studio UI", ROOT, [sys.executable, "-u", "studio_ui/server.py"]),
    ])

    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    if os.name != "nt":
        signal.signal(signal.SIGHUP, request_stop)
    shell = None
    if os.name == "nt":
        shell = windows_session()

    children = []
    try:
        for name, cwd, command in services:
            if stopping:
                return 0
            service_env = env.copy()
            if laptop:
                if name == "ComfyUI":
                    service_env["STUDIO_MANAGED_LAPTOP"] = "1"
                    service_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), service_env.get("PYTHONPATH"))))
                else:
                    service_env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            children.append(subprocess.Popen(command, cwd=cwd, env=service_env, start_new_session=os.name != "nt"))
        print(f"Model library: http://127.0.0.1:{studio_port}/models | Ctrl+C to stop", flush=True)
        while not stopping and (shell is None or shell.is_running()):
            for (name, _, _), proc in zip(services, children):
                code = proc.poll()
                if code is not None:
                    print(f"{name} exited with status {code}. Stopping Studio.", file=sys.stderr)
                    return code or 1
            time.sleep(0.2)
    finally:
        stop_services(children)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ModuleNotFoundError as exc:
        sys.exit(f"{exc}. Install the native requirements with python -m pip install -r requirements.txt")
    except OSError as exc:
        sys.exit(str(exc))
