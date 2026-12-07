"""Check or fetch the ComfyUI source revisions tested with Studio."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


COMFYUI_REVISION = "cdbb7ff516edcaca402a13e6ce9f28dbed743c0b"
GGUF_REVISION = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"

_VERIFY_PACKAGES = """
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
from packaging.requirements import Requirement

installed = {}
errors = []
for path in sys.argv[1:]:
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.partition('#')[0].strip()
        if not line:
            continue
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        try:
            actual = version(requirement.name)
        except PackageNotFoundError:
            errors.append(f'{requirement.name} is missing')
            continue
        installed[requirement.name] = actual
        if not requirement.specifier.contains(actual, prereleases=True):
            errors.append(f'{requirement} is required, found {actual}')
print(json.dumps({'python': sys.version.split()[0], 'packages': installed, 'errors': errors}, indent=2))
raise SystemExit(bool(errors))
"""


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def verify_checkout(directory, revision):
    if not (directory / ".git").exists():
        raise ValueError(f"{directory} is not a Git checkout")
    actual = git(directory, "rev-parse", "HEAD")
    if actual != revision:
        raise ValueError(
            f"{directory} expected {revision}, found {actual}. Choose a separate directory for the pinned checkout."
        )
    if git(directory, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{directory} has tracked changes against {revision}")


def prepare_checkout(directory, source, revision, fetch):
    if fetch and not (directory.exists() or directory.is_symlink()):
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".studio-comfy-", dir=directory.parent) as temp:
            checkout = Path(temp) / "source"
            git(directory.parent, "init", "--quiet", str(checkout))
            git(checkout, "remote", "add", "origin", source)
            git(checkout, "fetch", "--quiet", "--depth=1", "origin", revision)
            git(checkout, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            verify_checkout(checkout, revision)
            checkout.rename(directory)
    else:
        verify_checkout(directory, revision)
    print(f"{directory.name} {revision}")


def verify_runtime(python, *requirements):
    subprocess.run([str(python), "-c", _VERIFY_PACKAGES, *(str(path) for path in requirements)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("check", "checkout"), help="Verify an existing checkout or fetch missing repositories."
    )
    parser.add_argument("directory", type=Path, help="Root of the separate ComfyUI checkout.")
    parser.add_argument("--python", type=Path, help="Also report and check the installed backend packages in this interpreter.")
    args = parser.parse_args()
    comfy = args.directory.absolute()
    fetch = args.command == "checkout"
    try:
        prepare_checkout(comfy, "https://github.com/Comfy-Org/ComfyUI.git", COMFYUI_REVISION, fetch)
        gguf = comfy / "custom_nodes" / "ComfyUI-GGUF"
        prepare_checkout(gguf, "https://github.com/city96/ComfyUI-GGUF.git", GGUF_REVISION, fetch)
        if args.python:
            verify_runtime(args.python.resolve(strict=True), comfy / "requirements.txt", gguf / "requirements.txt")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ComfyUI setup: {exc}")


if __name__ == "__main__":
    main()
