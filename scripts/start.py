"""Run the whole platform on this computer: API (port 8000) and web page (port 5173).

    python -m scripts.start [--no-browser]
Press Ctrl+C to stop both.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from preprocessing.data_loader import ROOT
from training.training_utils import profile_paths

FRONTEND = ROOT / "frontend"


def port_in_use(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        with socket.socket(family) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
    return False


def wait_for(url: str, process: subprocess.Popen, seconds: int = 120) -> bytes:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("a server stopped during start-up; read the messages above")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                return response.read()
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"no answer from {url} after {seconds} seconds")


def shut_down(processes: list[subprocess.Popen]) -> None:
    """Stop the servers and their children (process groups exist on macOS and Linux only)."""
    running = [p for p in processes if p.poll() is None]
    if os.name == "nt":
        for p in running:
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL)
        return
    # Signal every group before waiting on any, so a slow server cannot delay stopping the others.
    for p in running:
        os.killpg(p.pid, signal.SIGTERM)
    for p in running:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def missing_model_files(profile: str) -> list[str]:
    """Model files the registry lists as available but that are not on this computer."""
    paths = profile_paths(profile)
    if not paths.registry.exists():
        return [str(paths.registry.relative_to(ROOT))]
    registry = json.loads(paths.registry.read_text(encoding="utf-8"))
    wanted = [paths.preprocessor, paths.tokenizer]
    wanted += [paths.artifacts / m["artifact"] for m in registry["models"].values() if m.get("available")]
    return [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in wanted if not p.exists()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--backend-port", type=int, default=8000)
    ap.add_argument("--frontend-port", type=int, default=5173)
    args = ap.parse_args()
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("Node.js is required for the web page: install it from https://nodejs.org")
    for port in (args.backend_port, args.frontend_port):
        if port_in_use(port):
            raise SystemExit(f"Port {port} is already in use. Is SafeURL-AI already running? "
                             "Stop it, or choose another port with --backend-port / --frontend-port.")
    if not (FRONTEND / "node_modules").exists():
        print("Installing web page packages (first run only)…", flush=True)
        subprocess.check_call([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND)
    missing = missing_model_files(os.environ.get("SAFEURL_PROFILE", "development"))
    if missing:
        raise SystemExit("The trained model files are missing from this copy:\n  " + "\n  ".join(missing)
                         + "\nGet the latest version (git pull). If they are still missing, whoever shared the "
                           "project must commit artifacts/ (see docs/DEPLOYMENT_GUIDE.md).")
    web = f"http://localhost:{args.frontend_port}"
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL=os.environ.get("TF_CPP_MIN_LOG_LEVEL", "2"),
               VITE_BACKEND_URL=f"http://127.0.0.1:{args.backend_port}",
               SAFEURL_CORS_ORIGINS=os.environ.get("SAFEURL_CORS_ORIGINS", f"{web},http://127.0.0.1:{args.frontend_port}"))
    processes: list[subprocess.Popen] = []

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGHUP"):  # closing the terminal window must also stop both servers
        signal.signal(signal.SIGHUP, stop)
    try:
        # Each server gets its own process group so that stopping also stops its children.
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
             "--port", str(args.backend_port)], cwd=ROOT, env=env, start_new_session=True))
        health = json.loads(wait_for(f"http://127.0.0.1:{args.backend_port}/health", processes[0]))
        if health["status"] != "ok":
            print("Warning: no trained models are available. See README.md, then run training.finalize.")
        processes.append(subprocess.Popen(
            [npm, "run", "dev", "--", "--port", str(args.frontend_port)], cwd=FRONTEND, env=env,
            start_new_session=True))
        wait_for(web, processes[1])
        print(f"\nSafeURL-AI is running: {web}\nAPI documentation: "
              f"http://127.0.0.1:{args.backend_port}/docs\nPress Ctrl+C to stop.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(web)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        raise SystemExit("A server stopped unexpectedly.")
    except KeyboardInterrupt:
        print("\nStopping SafeURL-AI…")
    except RuntimeError as exc:
        raise SystemExit(f"Could not start: {exc}")
    finally:
        shut_down(processes)


if __name__ == "__main__":
    main()
