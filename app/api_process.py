"""Start the prediction API next to the Streamlit app, for hosts that run one process."""
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def is_up(port: int) -> bool:
    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok
    except requests.RequestException:
        return False


def start_api(port: int = 8000, wait_s: float = 120) -> subprocess.Popen | None:
    """Return the new API process, or None if one is already answering on the port.

    If it is still loading after `wait_s`, the process is returned anyway and the app
    reports that it could not reach the service until it is ready.
    """
    if is_up(port):
        return None
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
    )
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline and proc.poll() is None and not is_up(port):
        time.sleep(1)
    return proc
