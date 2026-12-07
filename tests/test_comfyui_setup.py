from pathlib import Path
import subprocess
import sys

import pytest

from scripts.setup_comfyui import verify_runtime


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_comfyui.py"


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def test_checkout_leaves_wrong_existing_revision_alone(tmp_path):
    checkout = tmp_path / "ComfyUI"
    checkout.mkdir()
    git(checkout, "init", "--quiet")
    git(checkout, "-c", "user.name=Studio Test", "-c", "user.email=test@example.com",
        "-c", "commit.gpgsign=false", "commit", "--quiet", "--allow-empty", "-m", "test revision")
    head = git(checkout, "rev-parse", "HEAD")

    result = subprocess.run([sys.executable, str(SCRIPT), "checkout", str(checkout)],
                            capture_output=True, text=True, check=False)

    assert result.returncode == 1
    assert f"found {head}" in result.stderr
    assert git(checkout, "rev-parse", "HEAD") == head


def test_check_requires_comfyui_to_be_its_own_git_checkout(tmp_path):
    git(tmp_path, "init", "--quiet")
    checkout = tmp_path / "ComfyUI"
    checkout.mkdir()

    result = subprocess.run([sys.executable, str(SCRIPT), "check", str(checkout)],
                            capture_output=True, text=True, check=False)

    assert result.returncode == 1
    assert f"{checkout} is not a Git checkout" in result.stderr


def test_backend_runtime_check_fails_for_an_incompatible_installed_version(tmp_path, capfd):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("packaging<1\n", encoding="utf-8")

    with pytest.raises(subprocess.CalledProcessError):
        verify_runtime(Path(sys.executable), requirements)

    assert "packaging<1 is required, found" in capfd.readouterr().out
