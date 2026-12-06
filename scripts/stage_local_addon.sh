#!/usr/bin/env bash
# Build a self-contained Home Assistant add-on repository for testing before a release.
#
#   scripts/stage_local_addon.sh OUT_DIR [MODELS_DIR]
#
# OUT_DIR becomes a Git repository (repository.json + hark_addon/) that bundles a wheel of
# the current working tree and the v0.5 Pure-ONNX release files (default:
# artifacts/hark-v5-release/, created by scripts/export_v5_release.py). The add-on checks them
# against the SHA256 pins in hark/v5_runtime.py at startup. Serve it read-only, e.g.
#   git daemon --base-path="$(dirname OUT_DIR)" --export-all --reuseaddr
# and add git://<host>/<name> as add-on repository in Home Assistant.
set -euo pipefail

out="${1:?usage: $0 OUT_DIR [MODELS_DIR]}"
models="${2:-artifacts/hark-v5-release}"
root="$(cd "$(dirname "$0")/.." && pwd)"

v5_files=(manifest.json hark_v5_stage2_audio_int8.onnx hark_v5_stage2_text.onnx)
for prof in h208 h144; do
    v5_files+=("hark_esp_v5_${prof}_int8.bin" "hark_esp_v5_${prof}_compiler.onnx" "hark_esp_v5_${prof}_bg_bank.npz")
done
for name in "${v5_files[@]}"; do
    [[ -f "$models/$name" ]] || { echo "missing $models/$name (run scripts/export_v5_release.py)" >&2; exit 1; }
done

rm -rf "$out"
mkdir -p "$out/hark_addon/local/wheels" "$out/hark_addon/local/models"
cp "$root/repository.json" "$out/"
cp -r "$root/hark_addon/." "$out/hark_addon/"
# Local staging must build the Dockerfile locally instead of pulling a remote GHCR image!
sed -i '/^image:/d' "$out/hark_addon/config.yaml"
for name in "${v5_files[@]}"; do cp "$models/$name" "$out/hark_addon/local/models/"; done
"$root/.venv/bin/python" -m pip wheel --quiet --no-deps --wheel-dir "$out/hark_addon/local/wheels" "$root"

git -C "$out" init --quiet --initial-branch=main
git -C "$out" add -A
git -C "$out" -c user.name=hark-dev -c user.email=hark-dev@localhost \
    commit --quiet -m "Local Hark add-on build $(date -u +%Y-%m-%dT%H:%MZ)"
echo "Staged add-on repository in $out"
