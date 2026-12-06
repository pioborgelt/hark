#!/usr/bin/env python3
"""Export Hark v0.5 (Zero-PyTorch, 100% phoneme-free, 8 languages) assets for the static web demo.

Produces self-contained assets under `demo/models/` and `demo/vendor/`:
- `stage1_v5.bin` (543 KB folded-INT8 `HKEV5I8` Stage-1 encoder, executed natively in JS!)
- `bg_bank_v5.bin` (flat precomputed background calibration bank for zero-shot Z-calibration)
- `query_compiler_v5.onnx` (weight-only per-channel INT8 UTF-8 Stage-1 query compiler, ~2.5 MB)
- `stage2_text_v5.onnx` (weight-only per-channel INT8 Stage-2 cohort text encoder, ~2.5 MB)
- `stage2_audio_v5.onnx` (Dynamic-INT8 Whisper-Base Stage-2 audio verifier, ~25.9 MB)
- `hark_config.json` (CausalLogMelNorm48 + WhisperLogMel80v5 filterbanks, thresholds, 8 languages)
- `vendor/` (`onnxruntime-web` SIMD WASM — ZERO PyTorch, ZERO eSpeak / ZERO piper_phonemize!)
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from hark.phrases import SUPPORTED_LANGUAGES
from hark.v5_runtime import (
    RATE,
    V5_DEFAULT_POST_FRAMES,
    V5_SENSITIVITY_PRESETS,
    V5_WINDOW_SAMPLES,
    _esp48_mel_filterbank_np,
    _hann_periodic_np,
    load_esp_v5_bin,
    resolve_v5_release_dir,
    slaney_mel_filterbank_np,
)

ORT_WEB_VERSION = "1.31.1"


def _compress_int8_weights(in_path: Path, out_path: Path, min_elems: int = 256) -> None:
    """Weight-only per-channel INT8 compression (keeps activations FP32, <0.02 drift, ~3.8x smaller)."""
    model = onnx.load(str(in_path))
    new_inits = []
    deq_nodes = []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.ndim >= 2 and arr.size >= min_elems:
                axes = tuple(range(1, arr.ndim))
                amax = np.maximum(np.abs(arr).max(axis=axes, keepdims=True), 1e-8)
                scale = (amax / 127.0).astype(np.float32)
                q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
                q_name = init.name + "_i8"
                s_name = init.name + "_scale"
                f_name = init.name + "_f32"
                new_inits.append(numpy_helper.from_array(q, name=q_name))
                new_inits.append(numpy_helper.from_array(scale, name=s_name))
                deq_nodes.append(helper.make_node("Cast", inputs=[q_name], outputs=[f_name], to=TensorProto.FLOAT))
                deq_nodes.append(helper.make_node("Mul", inputs=[f_name, s_name], outputs=[init.name]))
                continue
        new_inits.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    merged_nodes = deq_nodes + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(merged_nodes)
    onnx.save(model, str(out_path))


def _b64_f32(arr: np.ndarray) -> dict:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return {
        "shape": list(a.shape),
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def _export_bg_bank_bin(npz_path: Path, out_path: Path) -> None:
    """Pack `h_s8` (T, D) int8 + `fg` (T,) float32 into a flat little-endian binary for JS."""
    z = np.load(npz_path)
    h_s8 = np.ascontiguousarray(z["h_s8"], dtype=np.int8)
    fg = np.ascontiguousarray(z["fg"], dtype="<f4")
    T, D = int(h_s8.shape[0]), int(h_s8.shape[1])
    assert (T * D) % 4 == 0, "Expected T * D to be 4-byte aligned"
    header = struct.pack("<II", T, D)
    out_path.write_bytes(header + h_s8.tobytes() + fg.tobytes())


def export_models_and_config(
    models_dir: Path,
    release_dir: Path | None = None,
    esp_profile: str = "h208",
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale legacy v0.3 / v0.4 model files if present
    for legacy in (
        "stage1.onnx",
        "stage2_encoder.onnx",
        "stage2_scorer.onnx",
        "stage1_v4.onnx",
        "query_compiler_v4.onnx",
        "stage2_v4.onnx",
    ):
        (models_dir / legacy).unlink(missing_ok=True)

    rdir = resolve_v5_release_dir(release_dir, esp_profile=esp_profile)
    esp_bin_path = rdir / f"hark_esp_v5_{esp_profile}_int8.bin"
    esp_comp_path = rdir / f"hark_esp_v5_{esp_profile}_compiler.onnx"
    bg_bank_path = rdir / f"hark_esp_v5_{esp_profile}_bg_bank.npz"
    s2_audio_path = rdir / "hark_v5_stage2_audio_int8.onnx"
    s2_text_path = rdir / "hark_v5_stage2_text.onnx"

    esp_bin = load_esp_v5_bin(esp_bin_path)

    # 1. Stage-1 folded INT8 binary (run directly in pure JS — zero ONNX overhead, bit-exact with ESP32!)
    shutil.copy2(esp_bin_path, models_dir / "stage1_v5.bin")

    # 2. Precomputed background calibration bank for zero-shot Z-calibration in the browser
    _export_bg_bank_bin(bg_bank_path, models_dir / "bg_bank_v5.bin")

    # 3. Query Compiler & Stage-2 Text Encoder (weight-only INT8 compressed -> ~2.5 MB each)
    _compress_int8_weights(esp_comp_path, models_dir / "query_compiler_v5.onnx")
    _compress_int8_weights(s2_text_path, models_dir / "stage2_text_v5.onnx")

    # 4. Stage-2 Audio Verifier (already Dynamic-INT8 ONNX, ~25.9 MB)
    shutil.copy2(s2_audio_path, models_dir / "stage2_audio_v5.onnx")

    # 5. Config & exact frontend filterbanks
    manifest = json.loads((rdir / "manifest.json").read_text()) if (rdir / "manifest.json").exists() else {}
    s1_win = _hann_periodic_np(400)
    s1_fb = _esp48_mel_filterbank_np(512, int(esp_bin["bins"]), RATE)  # (48, 257)
    s2_win = _hann_periodic_np(400)
    s2_mel_fb = slaney_mel_filterbank_np(400, 80, RATE).T.copy()  # (80, 201)

    cfg = {
        "version": "v0.5.0-alpha",
        "engine": "hark-v5-zero-pytorch",
        "rate": RATE,
        "languages": list(SUPPORTED_LANGUAGES),
        "stage1": {
            "bins": int(esp_bin["bins"]),
            "hidden": int(esp_bin["hidden"]),
            "lat_dim": int(esp_bin["lat_dim"]),
            "fg_veto_scale": float(esp_bin["fg_veto_scale"]),
            "null_weight": float(esp_bin["null_weight"]),
            "hold_frames": 4,
            "win_length": 400,
            "hop_length": 320,
            "n_fft": 512,
            "agc_alpha": 0.05,
            "target_rms": 0.10,
            "rms_floor": 1e-4,
            "max_gain": 64.0,
            "window": _b64_f32(s1_win),
            "fb": _b64_f32(s1_fb),
        },
        "stage2": {
            "window_samples": V5_WINDOW_SAMPLES,
            "post_frames": int(manifest.get("default_post_frames", V5_DEFAULT_POST_FRAMES)),
            "cohort_size": int(manifest.get("cohort_size", 8)),
            "local_agc": bool(manifest.get("local_agc", True)),
            "n_mels": 80,
            "n_fft": 400,
            "hop_length": 160,
            "window": _b64_f32(s2_win),
            "mel_fb": _b64_f32(s2_mel_fb),
            "cooldown_seconds": 1.2,
        },
        "sensitivity_presets": V5_SENSITIVITY_PRESETS,
    }
    (models_dir / "hark_config.json").write_text(json.dumps(cfg, ensure_ascii=False))


def export_vendor_assets(vendor_dir: Path, npm_dir: Path | None = None) -> None:
    vendor_dir.mkdir(parents=True, exist_ok=True)
    for legacy in ("piper_phonemize.js", "piper_phonemize.wasm", "piper_phonemize.data"):
        (vendor_dir / legacy).unlink(missing_ok=True)

    ort_files = (
        "ort.wasm.min.mjs",
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
    )
    if npm_dir is None and all((vendor_dir / f).is_file() for f in ort_files):
        print("Reusing existing onnxruntime-web WASM assets in demo/vendor/")
        return

    with tempfile.TemporaryDirectory() as tmp_str:
        if npm_dir is not None and (npm_dir / "node_modules").is_dir():
            nm = npm_dir / "node_modules"
        else:
            tmp_npm = Path(tmp_str) / "npm"
            tmp_npm.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "npm",
                    "--prefix",
                    str(tmp_npm),
                    "install",
                    f"onnxruntime-web@{ORT_WEB_VERSION}",
                    "--no-audit",
                    "--no-fund",
                ],
                check=True,
            )
            nm = tmp_npm / "node_modules"

        ort_dist = nm / "onnxruntime-web" / "dist"
        for fname in ort_files:
            shutil.copy2(ort_dist / fname, vendor_dir / fname)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo"), help="Target web demo directory")
    parser.add_argument("--release-dir", type=Path, default=None, help="Optional local Hark v0.5 release dir")
    parser.add_argument("--esp-profile", choices=["h208", "h144"], default="h208")
    parser.add_argument("--npm-cache-dir", type=Path, default=None, help="Optional directory with node_modules")
    args = parser.parse_args()

    out_root = args.out.resolve()
    models_dir = out_root / "models"
    vendor_dir = out_root / "vendor"

    print(f"Exporting Hark v0.5 (Zero-PyTorch) assets & config to {models_dir} ...")
    export_models_and_config(models_dir, release_dir=args.release_dir, esp_profile=args.esp_profile)
    print(f"Verifying WASM vendor runtime in {vendor_dir} ...")
    export_vendor_assets(vendor_dir, npm_dir=args.npm_cache_dir)

    total = 0
    for p in sorted(models_dir.iterdir()) + sorted(vendor_dir.iterdir()):
        sz = p.stat().st_size
        total += sz
        print(f"  {p.relative_to(out_root)}: {sz / 1e6:.2f} MB")
    print(f"Total demo asset size: {total / 1e6:.2f} MB (0 MB PyTorch, 0 MB eSpeak!)")


if __name__ == "__main__":
    main()
