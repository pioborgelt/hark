# Hark satellite firmware

Looking to flash your device? Use the [web installer](https://pioborgelt.github.io/hark/firmware/) and the [setup guide](../docs/ESP32_SATELLITE.md).

This folder has the ESPHome configs, patch, manifest script, and web installer for [issue #1](https://github.com/pioborgelt/hark/issues/1): on-device Hark v0.5 Stage 1 Split Mode and continuous mic streaming for Voice PE and ReSpeaker Lite so Hark can handle any custom wake word.

| Path | Contents |
| --- | --- |
| `voice-pe/` | Home Assistant Voice PE (`26.11.0` + Hark v0.5 Split Mode & streaming switch). See [voice-pe/README.md](voice-pe/README.md). |
| `respeaker/` | ReSpeaker Lite (formatBCE `2026.11.1` + Hark v0.5 Split Mode & streaming switch) plus `hark-respeaker-test.yaml` with HA simulation buttons. |
| `patch_voice_assistant.py` | Patch for ESPHome's `voice_assistant` component (stale `RUN_END` fix). |
| `site/index.html` | ESP Web Tools installer at [pioborgelt.github.io/hark/firmware](https://pioborgelt.github.io/hark/firmware/). |
| `make_manifest.py` | Builds `manifest.json` for ESP Web Tools and ESPHome `http_request` OTA updates. |

## How it works

Both targets share the same `hark-streaming.yaml` state machine plus the `hark_stage1` on-device ESP32-S3 component (`hark-stage1.yaml`). They add a **Wake word engine location** select (`On device` / `In Home Assistant` / `Hark Split (ESP32 Stage 1)`). Left on `On device`, behavior is unchanged.

In **Hark Split (ESP32 Stage 1)** mode:
- The 543 KB INT8 phoneme-free Hark v0.5 Stage 1 encoder (`HKEV5I8`) runs locally on Core 1 using ESP32-S3 PIE 128-bit SIMD with zero idle Wi-Fi audio streaming (~10–12 ms per 20 ms frame).
- On a candidate hit (`hold_frames: 0` rising-edge trigger), the satellite bursts a 1.6 s PSRAM pre-roll in 4 KB chunks (`~20 ms` flush) plus live microphone audio to Home Assistant for Stage 2 Whisper verification. If Stage 2 rejects within 3 s, it cancels silently with no LED flash, chime, or ducking.
- The Hark Home Assistant add-on automatically compiles your active wake phrase into a ~1.5 KB `HKWPv5` packet (with zero-shot Z-calibration) and syncs it over Wi-Fi via `esphome.*_set_hark_wake_word`. The synced Stage-1 threshold is persisted in NVS.
- HTTP media decoder and Sendspin task stacks run in PSRAM so music playback + Stage-1 triggers keep generous internal SRAM headroom.

In **In Home Assistant** mode:
- Audio streams continuously, while music stays at full volume and the wake sound waits until HA confirms a wake word, then un-ducks after the reply.
- Center button, mute switch, timers, and the local "stop" word work like stock. Built-in wake words ("Okay Nabu", etc.) are ignored.
- Errors back off (`5s, 10s, 20s, 40s, 60s`) instead of looping tightly.
- Diagnostic entities (`Voice phase`, `Streaming status`, `Streaming to Home Assistant`, `Music ducked`, `In conversation`, `Last voice error`, plus `Hark Stage 1 *`) expose the state in HA.

### `voice_assistant` patch

Home Assistant sends pipeline events (`RUN_START` ... `RUN_END`) over one TCP stream without run IDs. If the device cancels a run and HA doesn't process the stop before the next start arrives, HA closes the old run right as the new one begins, so the old `RUN_END` arrives before the new `RUN_START`. Unpatched ESPHome treats that as the end of the new run and drops the mic without telling HA, wedging every following start.

`voice_assistant` adds a `run_started_` guard so a `RUN_END` arriving before `RUN_START` is ignored, plus the PSRAM pre-roll burst and zero-tick fast-start path for Hark Split Mode.

## Building

Pinned to ESPHome `2026.11.0b4`:

```bash
# Download the Hark v0.5 543 KB INT8 Stage 1 binary & compile the default HKWPv5 packet (Zero-PyTorch):
pip install numpy onnxruntime
PYTHONPATH=. python scripts/prepare_esp_v5_assets.py --out-dir artifacts/hark-v5-release

pip install "esphome==2026.11.0b4"

cd firmware/voice-pe
esphome -s hark_fw_version 26.11.0-dev compile home-assistant-voice.hark.yaml

cd ../respeaker/config
esphome -s hark_fw_version 2026.11.1-dev compile hark-respeaker.yaml
```

Pushing a tag like `firmware-hark5` triggers `.github/workflows/firmware.yml`, builds both targets, creates a GitHub prerelease with the binaries, and dispatches `pages.yml` to update the installer and OTA manifests.

## Test status

- **ReSpeaker Lite (XIAO ESP32-S3, XMOS 1.1.0):** tested end-to-end on physical hardware in Hark v0.5 Split Mode (live Assist chain, silent false-trigger rejection, music streaming + ducking, button/mute/stop/timer cases, cold power-cycle, OTA updates, Wi-Fi `HKWPv5` sync).
- **Voice PE (16 MB):** builds cleanly on Hark v0.5 (`49.9%` RAM, `47.0%` Flash, 0 warnings, `CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE=y`); not yet tested on physical hardware. 8 MB Voice PE isn't built yet.
