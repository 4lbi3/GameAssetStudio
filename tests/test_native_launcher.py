"""Closing the terminal must release service processes and their workers."""
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def test_closing_launcher_session_releases_services_and_workers(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts/start_studio.py", scripts)
    # A worker inherits the Studio service's process group or Windows job.
    listener = """
from pathlib import Path
import socket, time
s = socket.socket()
s.bind(('127.0.0.1', 0))
s.listen()
Path(__file__).with_suffix('.port').write_text(str(s.getsockname()[1]))
while True:
    time.sleep(1)
"""
    ui = tmp_path / "studio_ui"
    audio = tmp_path / "studio_audio"
    ui.mkdir()
    audio.mkdir()
    (audio / "server.py").write_text(listener)
    (ui / "worker.py").write_text(listener)
    (ui / "server.py").write_text(
        "import subprocess, sys\nsubprocess.Popen([sys.executable, 'studio_ui/worker.py'])\n" + listener
    )
    if os.name == "nt":
        shutil.copy(ROOT / "Start-Studio.bat", tmp_path)
        command = ["powershell.exe", "-NoProfile", "-Command", "& .\\Start-Studio.bat"]
    else:
        command = [sys.executable, str(scripts / "start_studio.py")]
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    proc = subprocess.Popen(command, cwd=tmp_path, env=env)
    try:
        deadline = time.monotonic() + 15
        while len(list(tmp_path.glob("*/*.port"))) < 3 and time.monotonic() < deadline:
            assert proc.poll() is None
            time.sleep(0.05)
        ports = [int(p.read_text()) for p in tmp_path.glob("*/*.port")]
        assert len(ports) == 3
        for port in ports:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pass
        if os.name == "nt":
            proc.kill()  # Kill the actual launching PowerShell while the console stays open.
        else:
            proc.send_signal(signal.SIGHUP)
        proc.wait(timeout=10)
        deadline = time.monotonic() + 10
        live = set(ports)
        while live and time.monotonic() < deadline:
            for port in list(live):
                with socket.socket() as sock:
                    sock.settimeout(0.15)
                    if sock.connect_ex(("127.0.0.1", port)) != 0:
                        live.remove(port)
            if live:
                time.sleep(0.1)
        assert not live
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
