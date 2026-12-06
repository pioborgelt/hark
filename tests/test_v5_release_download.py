"""v0.5 release assets: SHA256 pins, cache recovery, mirror fallback, add-on wiring (no torch)."""
from __future__ import annotations

import functools
import hashlib
import http.server
import importlib.util
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hark import v5_runtime as v5

ROOT = Path(__file__).resolve().parents[1]
PROFILE_FILES = v5.v5_asset_names("h208")


@pytest.fixture()
def fake_release(tmp_path, monkeypatch):
    """Small stand-in files for every asset, with the pins pointing at them."""
    good = tmp_path / "good"
    bad = tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    pins = {}
    for name in v5.V5_ASSET_SHA256:
        payload = f"good:{name}".encode()
        (good / name).write_bytes(payload)
        (bad / name).write_bytes(b"tampered:" + payload)
        pins[name] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(v5, "V5_ASSET_SHA256", pins)
    monkeypatch.chdir(tmp_path)  # keep the repo's artifacts/ folder out of auto-discovery
    return good, bad


@pytest.fixture()
def mirror():
    """Serve a folder over HTTP; returns (base_url_for(folder), request log)."""
    servers = []
    log: list[str] = []

    def serve(folder: Path) -> str:
        class Handler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *_a):
                log.append(self.path)

        srv = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(Handler, directory=str(folder))
        )
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield serve, log
    for srv in servers:
        srv.shutdown()


def test_empty_cache_downloads_and_verifies_profile(tmp_path, fake_release, mirror, monkeypatch):
    good, _ = fake_release
    serve, log = mirror
    monkeypatch.setenv("HARK_V5_BASE_URL", serve(good))
    out = v5.ensure_v5_release(tmp_path / "cache", esp_profile="h208")
    assert out == tmp_path / "cache" / "hark-v5-release"
    assert sorted(p.name for p in out.iterdir()) == sorted(PROFILE_FILES)
    assert not any("h144" in p for p in log)  # only the requested ESP profile is fetched
    assert v5.verify_v5_release_dir(out) == []


def test_valid_cache_needs_no_download(tmp_path, fake_release, monkeypatch):
    good, _ = fake_release
    cache = tmp_path / "cache" / "hark-v5-release"
    cache.mkdir(parents=True)
    for name in PROFILE_FILES:
        (cache / name).write_bytes((good / name).read_bytes())
    monkeypatch.setattr(v5, "_download_v5_asset", lambda *a: pytest.fail("unexpected download"))
    assert v5.resolve_v5_release_dir(cache_dir=tmp_path / "cache") == cache


def test_tampered_cache_is_deleted_and_fetched_again(tmp_path, fake_release, mirror, monkeypatch):
    good, bad = fake_release
    serve, log = mirror
    cache = tmp_path / "cache" / "hark-v5-release"
    cache.mkdir(parents=True)
    for name in PROFILE_FILES:
        (cache / name).write_bytes((good / name).read_bytes())
    (cache / "hark_v5_stage2_text.onnx").write_bytes(b"tampered")
    monkeypatch.setenv("HARK_V5_BASE_URL", serve(good))
    out = v5.resolve_v5_release_dir(cache_dir=tmp_path / "cache")
    assert log == ["/hark_v5_stage2_text.onnx"]
    assert (out / "hark_v5_stage2_text.onnx").read_bytes() == (good / "hark_v5_stage2_text.onnx").read_bytes()


def test_huggingface_failure_falls_back_to_github(tmp_path, fake_release, mirror, monkeypatch):
    good, bad = fake_release
    serve, _ = mirror
    hf_missing = serve(tmp_path / "cache")  # 404 for everything
    hf_tampered = serve(bad)
    github = serve(good)
    for first in (hf_missing, hf_tampered):
        monkeypatch.setattr(v5, "_v5_asset_urls", lambda n, f=first: [f"{f}/{n}", f"{github}/{n}"])
        out = v5.ensure_v5_release(tmp_path / f"c{len(first)}", esp_profile="h208")
        assert v5.verify_v5_release_dir(out) == []


def test_all_mirrors_bad_leaves_nothing_behind(tmp_path, fake_release, mirror, monkeypatch):
    _, bad = fake_release
    serve, _ = mirror
    monkeypatch.setenv("HARK_V5_BASE_URL", serve(bad))
    with pytest.raises(RuntimeError, match="sha256"):
        v5.ensure_v5_release(tmp_path / "cache")
    leftovers = list((tmp_path / "cache" / "hark-v5-release").iterdir())
    assert leftovers == []


def test_default_urls_pin_release_tag_and_hf_subdir():
    hf, gh = v5._v5_asset_urls("hark_v5_stage2_text.onnx")
    assert hf.startswith(f"https://huggingface.co/{v5.V5_HF_REPO}/resolve/{v5.V5_HF_REVISION}/v0.5/")
    assert gh == "https://github.com/pioborgelt/hark/releases/download/v0.5.0-alpha/hark_v5_stage2_text.onnx"


def test_pins_match_bundled_manifest():
    rel = ROOT / "artifacts" / "hark-v5-release"
    if not (rel / "manifest.json").is_file():
        pytest.skip("release artifacts not present")
    man = json.loads((rel / "manifest.json").read_text())
    pinned = {
        man["stage2"]["audio_int8_onnx"]["file"]: man["stage2"]["audio_int8_onnx"]["sha256"],
        man["stage2"]["text_onnx"]["file"]: man["stage2"]["text_onnx"]["sha256"],
    }
    for prof in man["esp_profiles"].values():
        for key in ("bin", "compiler_onnx", "bg_bank"):
            pinned[prof[key]["file"]] = prof[key]["sha256"]
    for name, sha in pinned.items():
        assert v5.V5_ASSET_SHA256[name] == sha
    assert v5.verify_v5_release_dir(rel) == []


def test_explicit_folder_is_used_as_is_and_must_exist(tmp_path, fake_release):
    _, bad = fake_release
    assert v5.resolve_v5_release_dir(bad) == bad  # custom models are allowed
    with pytest.raises(FileNotFoundError):
        v5.resolve_v5_release_dir(tmp_path / "missing")


def _load_run_py():
    spec = importlib.util.spec_from_file_location("hark_addon_run", ROOT / "hark_addon" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_addon_passes_esp_profile_and_seeds_release_subfolder(tmp_path, monkeypatch):
    run = _load_run_py()
    argv = run.build_argv({"phrases": ["Okay Haus:de"], "esp_profile": "h144"})
    assert argv[argv.index("--esp-profile") + 1] == "h144"
    argv = run.build_argv({"esp_profile": "bogus"})
    assert argv[argv.index("--esp-profile") + 1] == "h208"
    local = tmp_path / "local"
    local.mkdir()
    (local / "hark_v5_stage2_text.onnx").write_bytes(b"x")
    (local / "old.pt").write_bytes(b"x")
    monkeypatch.setattr(run, "LOCAL_MODELS", local)
    run.seed_model_cache(tmp_path / "data")
    assert [p.name for p in (tmp_path / "data" / "hark-v5-release").iterdir()] == ["hark_v5_stage2_text.onnx"]


def test_addon_config_matches_release_version():
    cfg = (ROOT / "hark_addon" / "config.yaml").read_text()
    docker = (ROOT / "hark_addon" / "Dockerfile").read_text()
    assert 'version: "0.5.0-alpha"' in cfg
    assert "esp_profile: list(h208|h144)" in cfg
    assert "@v0.5.0-alpha" in docker
    assert "torch" not in docker and "torch" not in (ROOT / "Dockerfile").read_text()


def test_default_server_path_never_imports_torch():
    code = (
        "import sys\n"
        "import hark.wyoming_server, hark.esp_sync, hark.app\n"
        "from hark.v5_runtime import resolve_v5_release_dir\n"
        "p = hark.wyoming_server.build_arg_parser().parse_args([])\n"
        "assert not p.stage1 and not p.stage2\n"
        "assert 'torch' not in sys.modules\n"
        "print('OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True, cwd=ROOT)
    assert out.strip() == "OK"


def test_same_utterance_never_fires_twice():
    """Regression: a late Stage-1 re-trigger of the words that already fired (same start frame,
    after the 1.2 s cooldown) was reported as a second detection."""
    stream = object.__new__(v5.HarkV5Stream)
    stream.cooldown_frames = 60
    stream.last_emitted_frame = {"w": 1671}
    cand = lambda start, end: v5._V5PendingCandidate(  # noqa: E731
        type("T", (), {"name": "w"})(), end, start, 1.0, -30.0
    )
    assert stream._suppressed(cand(1649, 1736))   # same utterance, cooldown already over
    assert stream._suppressed(cand(1700, 1720))   # inside the cooldown
    assert not stream._suppressed(cand(1740, 1800))  # a new utterance after the detection
