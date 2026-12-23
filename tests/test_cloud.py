import socket

from app.api_process import ROOT, is_up, start_api


def test_start_api_runs_once_per_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = start_api(port)
    try:
        assert is_up(port)
        assert start_api(port) is None  # already running
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_apt_packages_match_dockerfile():
    docker = (ROOT / "Dockerfile").read_text()
    for name in (ROOT / "packages.txt").read_text().split():
        assert name in docker
