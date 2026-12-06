#!/usr/bin/env python3
"""Prepare Hark v0.5 ESP32-S3 firmware assets without PyTorch.

Downloads/verifies the Hark v0.5 Stage-1 binary, query compiler, and background
calibration bank via `hark.v5_runtime.resolve_v5_release_dir`, then compiles the
default `okay_haus_h208.hkwp5` packet so ESPHome firmware builds work out of the box.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from hark.v5_runtime import (
    OnnxEspV5Compiler,
    load_esp_v5_bin,
    resolve_v5_release_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/hark-v5-release"),
        help="Destination folder for ESP32 firmware build inputs",
    )
    parser.add_argument("--profile", choices=["h208", "h144"], default="h208")
    parser.add_argument("--default-phrase", default="Okay Haus")
    parser.add_argument("--default-packet-name", default="okay_haus_h208.hkwp5")
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rdir = resolve_v5_release_dir(cache_dir=args.cache_dir, esp_profile=args.profile)
    bin_name = f"hark_esp_v5_{args.profile}_int8.bin"
    comp_name = f"hark_esp_v5_{args.profile}_compiler.onnx"
    bg_name = f"hark_esp_v5_{args.profile}_bg_bank.npz"

    if rdir.resolve() != out_dir:
        for fname in (bin_name, comp_name, bg_name):
            src = rdir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)

    esp_bin = load_esp_v5_bin(out_dir / bin_name)
    compiler = OnnxEspV5Compiler(out_dir / comp_name, esp_bin, bg_bank_npz=out_dir / bg_name)
    blob, meta = compiler.compile(args.default_phrase)
    pkt_path = out_dir / args.default_packet_name
    pkt_path.write_bytes(blob)
    print(
        f"Prepared {bin_name} ({(out_dir / bin_name).stat().st_size} B) and "
        f"{pkt_path.name} ({len(blob)} B, phrase={args.default_phrase!r}, "
        f"L={meta['L']}, cal_offset={meta['cal_offset']:.4f}, cal_scale={meta['cal_scale']:.4f})"
    )


if __name__ == "__main__":
    main()
