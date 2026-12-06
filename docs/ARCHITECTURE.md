# How Hark works under the hood

Hark is a zero-shot wake word engine for continuous 16 kHz audio. You type a phrase in any of 8 languages (German, English, Swedish, French, Spanish, Italian, Dutch, Polish), and it starts listening immediately. No recordings, no per-word training, no phoneme dictionary or eSpeak, and as of v0.5, no PyTorch at runtime either.

The core problem with wake words is simple: a model that runs 24/7 on a Raspberry Pi or an ESP32-S3 has to be tiny and look only at past audio, which makes it easy to fool ("he collects a..." sounds a lot like "Alexa" right up until the next syllable). A bigger model that listens to the full clip is much smarter, but too heavy to run nonstop.

So Hark splits the job in two: one tiny guard dog that never sleeps, and one heavier bouncer that only gets off the couch when needed.

## 1. Turning your phrase into a target (once on startup)

Your phrase goes straight in as raw UTF-8 text:

- A lightweight ONNX character encoder compiles your phrase into a compact ~1.5 KB `HKWPv5` query packet (a sequence of INT8-quantized character vectors plus salience weights for which parts of the phrase matter most).
- During enrollment, Hark runs a zero-shot calibration pass over a bundled 10-minute background embedding bank (in <10 ms) to compute per-phrase Z-score calibration (`cal_offset`, `cal_scale`), so every phrase shares the same threshold scale regardless of length or phonetics.
- At the same time, Hark generates 8 look-alike decoy phrases ("foils"), like swapping a consonant, reversing word order, or dropping a letter, and caches their Stage 2 text embeddings once. That way Stage 2 doesn't just ask "did that vaguely sound like Jarvis?", it asks "did that sound more like Jarvis than like Darvis, Garvis, or Jarvis-es?".

## 2. Stage 1: always-on streaming listener (CPU or ESP32-S3)

Stage 1 listens to your microphone nonstop — either in pure NumPy on your server (~1.5 ms per 100 ms block) or directly on an ESP32-S3 voice satellite using PIE 128-bit INT8 SIMD with 0% idle Wi-Fi streaming:

- **Audio frontend:** turns incoming 16 kHz audio into 48-bin log-mel frames at 50 Hz (every 20 ms), with a causal 1-pole automatic gain stage and per-frame normalization so whispers and loud rooms look similar.
- **Encoder:** a tiny causal 1D depthwise-separable conv network (`h208` ~543 KB INT8, or `h144` ~263 KB INT8) that only looks backwards in time and carries ~27 KB of state from frame to frame.
- **Matcher:** runs a streaming Gap-Viterbi decoder with background-contrastive `null` vector subtraction, per-phrase Z-calibration, a foreground-speech gate (to ignore background music and TV chatter), and an 80 ms peak-hold window so triggers land cleanly at the true peak instead of cutting off the last syllable.

Most of the day, Stage 1 sees nothing interesting and Stage 2 stays completely asleep.

## 3. Stage 2: the Pure-ONNX INT8 Whisper-based bouncer

Only when Stage 1 fires a candidate does Stage 2 wake up:

- Hark waits just 80 ms (`post_frames=4`) after Stage 1's peak so it hears the trailing edge of the phrase without adding noticeable lag (in ESP32 Split Mode, Stage 1 fires on the rising edge so the Wi-Fi burst overlaps this window completely).
- It grabs the last 2.0 seconds of audio, applies a 0.32 s local-RMS envelope AGC so quiet or whispered speech stays crisp, and runs the 25.8 MB Dynamic-INT8 ONNX Whisper-base audio verifier (~15–30 ms on CPU) against the pre-encoded target and 8 foils.
- The Stage 1 Z-score and Stage 2 logit are combined and checked against your sensitivity preset (`strict`, `balanced`, or `sensitive`). Very short phrases automatically get a small safety margin.

If Stage 2 rejects a candidate, Hark stays completely silent (no chime, no LED flash, no music ducking) and logs close calls as near misses if enabled.

## Where the code lives

- Zero-PyTorch Pure-ONNX INT8 + Pure-NumPy runtime, Z-calibration, and asset downloader: [hark/v5_runtime.py](../hark/v5_runtime.py)
- Public engine facade and legacy compatibility: [hark/streaming.py](../hark/streaming.py)
- Home Assistant Wyoming Protocol server: [hark/wyoming_server.py](../hark/wyoming_server.py)
- Automatic Wi-Fi `HKWPv5` sync to ESPHome satellites: [hark/esp_sync.py](../hark/esp_sync.py)
- On-device ESP32-S3 PIE SIMD C++ Stage 1 component: [firmware/respeaker/components/hark_stage1/](../firmware/respeaker/components/hark_stage1/)
- Zero-PyTorch browser demo export: [scripts/export_web_demo.py](../scripts/export_web_demo.py)
