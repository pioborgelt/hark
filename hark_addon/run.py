#!/usr/bin/env python3
"""Home Assistant add-on entrypoint.

Translates /data/options.json into wyoming-hark flags, starts the server and, once it
accepts connections, registers it with the Supervisor so Home Assistant offers the
Wyoming integration automatically ("Discovered").
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PORT = 10400
OPTIONS = Path("/data/options.json")
LOCAL_MODELS = Path("/opt/hark-local/models")


def log(msg: str) -> None:
    print(f"[hark-addon] {msg}", flush=True)


def build_argv(opts: dict) -> list[str]:
    phrases = opts.get("phrases") or ["Okay Haus:de", "Hey Jarvis:en"]
    argv = [
        "wyoming-hark",
        "--uri", f"tcp://0.0.0.0:{PORT}",
        "--sensitivity", str(opts.get("sensitivity", "balanced")),
        "--threads", str(opts.get("threads", 2)),
        "--esp-profile", esp_profile(opts),
    ]
    for phrase in phrases:
        if str(phrase).strip():
            argv += ["--phrase", str(phrase).strip()]
    if not opts.get("log_near_misses", True):
        argv.append("--no-near-miss-logs")
    if opts.get("save_debug_clips", False):
        argv += ["--debug-clip-dir", "/data/debug_clips"]
    return argv


def esp_profile(opts: dict) -> str:
    prof = str(opts.get("esp_profile", "h208"))
    return prof if prof in ("h208", "h144") else "h208"


def seed_model_cache(cache_dir: Path) -> None:
    """Development builds ship the v0.5 Pure-ONNX/INT8 release files; they are checked against
    the SHA256 pins at startup like any download."""
    if not LOCAL_MODELS.is_dir():
        return
    target = cache_dir / "hark-v5-release"
    target.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.onnx", "*.bin", "*.npz", "manifest.json"):
        for src in LOCAL_MODELS.glob(pattern):
            dest = target / src.name
            if not dest.exists():
                shutil.copyfile(src, dest)
                log(f"Seeded model cache with bundled {src.name}")


def wait_for_port(proc: subprocess.Popen, timeout: float = 900.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=1):
                return True
        except OSError:
            time.sleep(1)
    return False


def register_discovery() -> None:
    token = os.environ.get("SUPERVISOR_TOKEN")
    if not token:
        log("No SUPERVISOR_TOKEN; skipping discovery (add the Wyoming integration manually)")
        return
    uri = f"tcp://{socket.gethostname()}:{PORT}"
    body = json.dumps({"service": "wyoming", "config": {"uri": uri}}).encode()
    req = urllib.request.Request(
        "http://supervisor/discovery",
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            log(f"Registered Wyoming discovery for {uri} (HTTP {resp.status})")
    except OSError as exc:  # discovery is a convenience; the server keeps running
        log(f"Discovery registration failed ({exc}); add Wyoming manually: host "
            f"{socket.gethostname()}, port {PORT}")


def start_esp_stage1_sync(opts: dict, stop_event: threading.Event) -> threading.Thread | None:
    """Compile the active phrase to HKWPv5 in a short-lived subprocess and sync ESPHome satellites."""
    token = os.environ.get("SUPERVISOR_TOKEN")
    if not token:
        return None
    phrases = [str(p).strip() for p in (opts.get("phrases") or ["Okay Haus:de"]) if str(p).strip()]
    if not phrases:
        return None
    sensitivity = str(opts.get("sensitivity", "balanced"))

    cmd = [
        sys.executable, "-m", "hark.esp_sync",
        "--compile-only",
        "--sensitivity", sensitivity,
        "--esp-profile", esp_profile(opts),
    ]
    for phrase in phrases:
        cmd += ["--phrase", phrase]

    try:
        out = subprocess.check_output(cmd, text=True, timeout=120)
        compiled = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        log(f"Skipping automatic ESP32 Stage-1 phrase sync (compile failed: {exc})")
        return None

    from hark.esp_sync import EspHomePhraseSyncer

    if compiled.get("total_phrases", 1) > 1:
        log(
            f"ESP32 Stage-1 auto-sync uses primary phrase {compiled['phrase']!r} "
            f"({compiled['raw_bytes']} B, threshold={compiled['threshold']:.2f}); "
            "Home Assistant Stage 2 verifies all configured phrases"
        )
    else:
        log(
            f"Compiled {compiled.get('format', 'HKWPv5')} packet for {compiled['phrase']!r} "
            f"({compiled['raw_bytes']} B, threshold={compiled['threshold']:.2f}); "
            "watching ESPHome satellites for automatic sync"
        )

    syncer = EspHomePhraseSyncer(
        phrase=compiled["phrase"],
        packet_base64=compiled["packet_base64"],
        threshold=float(compiled["threshold"]),
        token=token,
        logger=log,
    )
    thread = threading.Thread(
        target=syncer.run_forever,
        args=(stop_event,),
        kwargs={"poll_interval": 45.0, "initial_delay": 2.0},
        name="hark-esp-sync",
        daemon=True,
    )
    thread.start()
    return thread


def main() -> int:
    opts = json.loads(OPTIONS.read_text()) if OPTIONS.is_file() else {}
    cache_dir = Path(os.environ.setdefault("HARK_CACHE_DIR", "/data/models"))
    seed_model_cache(cache_dir)

    proc = subprocess.Popen(build_argv(opts))
    stop_requested = []
    stop_event = threading.Event()

    def forward(signum, _frame):
        stop_requested.append(signum)
        stop_event.set()
        proc.send_signal(signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, forward)

    if wait_for_port(proc):
        register_discovery()
        start_esp_stage1_sync(opts, stop_event)
    rc = proc.wait()
    stop_event.set()
    return exit_code(rc, bool(stop_requested))


def exit_code(returncode: int, stop_requested: bool) -> int:
    """A stop requested by the Supervisor is a clean exit, not a crash shown as "Error"."""
    if stop_requested and returncode in (0, -signal.SIGTERM, -signal.SIGINT):
        return 0
    return returncode if returncode >= 0 else 128 - returncode


if __name__ == "__main__":
    sys.exit(main())
