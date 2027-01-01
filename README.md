<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/hark-wordmark-white.svg">
    <img alt="Hark" src="docs/brand/hark-wordmark-black.svg" width="300">
  </picture>
</p>

**Zero shot wake word engine for your voice assistants. Type your word, Done!**

I originally built Hark for my own voice assistant, PAI. Its old wake-word engine (sherpa-onnx) is solid in English but basically deaf to "Okay PAI" in German, and every alternative wanted me to either record myself 50 times or burn two hours of Colab per word. Somehow that "quick weekend fix" turned into 230+ training runs, so I figured I might as well open source it.

You can try it right now in your browser: **[Live Demo](https://pioborgelt.github.io/hark/)**

> **Alpha Preview (v0.6.0-alpha).** Supports 8 languages (German, English, Swedish, French, Spanish, Italian, Dutch, Polish) and runs on Linux x86_64 and ARM64 (Raspberry Pi 4/5, N100, mini PCs).

## What's new in v0.6

In v0.5 I joked "count your days porcupine". In v0.6, zero-shot Hark actually beats Picovoice Porcupine v4 on their own benchmarks :)

**+ Beats Porcupine v4:** 98.05% average zero-shot on the 24h Picovoice benchmark vs Porcupine v4's **97.30%** (which trains a dedicated model per phrase).

**+ Huge leap on single words & music:** single-word recall jumped +15 to +21 pp across clean, 3 m reverb, +5 dB and 0 dB music, with 0.000 FA/h on full-range room music + rap/vocals and -98% fewer false triggers when someone just says "okay" (50 -> 1 FA).

**+ Smarter compound rejection:** new vowel-free, compound-contrastive foils stop words like *Elektriker* or *Elektronik* from firing "Elektra" (0/20 false alarms vs 14/20 in v0.5) and *Stoppuhr* from firing "Stopp" (0/12).

**+ 2x faster Stage 2 & drop-in ESP32 compatibility:** Pure-ONNX INT8 Stage 2 runs in 27.7 ms median on 2 CPU threads (down from 56.4 ms) at 30.1 MB total. Stage 1 is identical to v0.5, so existing `firmware-hark5` Voice PE and ReSpeaker Lite satellites work immediately with zero reflashing.

Special thanks to [Florian Huber](https://fhuber.com/en/blog/kuechen-display-hey-elektra/) for the "Elektra" real-world stress test that pushed v0.6's single-word and compound-rejection work.

## Getting started

Pick your setup:

| What you have | How to run Hark |
|---|---|
| Just want to test it | **[Live Demo](https://pioborgelt.github.io/hark/)**  |
| **Home Assistant OS** | [Install the Home Assistant app](#home-assistant-os) (easiest) |
| **Voice PE / ReSpeaker Lite** | [ESP32 satellite guide](docs/ESP32_SATELLITE.md) (web flasher, Split Mode with 0% idle Wi-Fi or continuous streaming) |
| **Docker / HA Container / Linux** | [Run the Docker container](#docker) |
| **Python / Raspberry Pi / Custom** | [Install via pip](#python) |

Hark only handles the wake word. For a full Home Assistant voice setup you still need STT and TTS (e.g. Whisper + Piper). If you get stuck anywhere, check the [FAQ](docs/FAQ.md)!

### Home Assistant OS

1. Settings > Apps > Install app > three-dot menu > **Repositories** > **Add** > `https://github.com/pioborgelt/hark` > **Add**.
2. Search for **Hark Wake Word**, install it, add your phrases on the Configuration tab (click **Add**, type your Wake Word (e.g. Hey Jarvis), press Enter, click the **Options Save** button), then click **Start** on the Info tab.
3. Settings > Devices & services > click **Add** on the discovered **Hark Wake Word** (search Wyoming if Discovered is crowded).
4. Settings > Voice assistants > click your assistant > three-dot menu **inside the edit dialog** > **Add streaming wake word** > scroll down, pick hark and your phrase, click **Update**.

If menu names differ or something is unclear, please [open an issue](https://github.com/pioborgelt/hark/issues/new), I try to keep it as accessible as possible!

### Docker

```bash
mkdir -p hark-data
docker run -d --name wyoming-hark --restart unless-stopped \
  -p 10400:10400 \
  -v "$PWD/hark-data:/data" \
  -e HARK_PHRASES="Hallo Kühlschrank;Hey Jarvis" \
  -e HARK_SENSITIVITY="balanced" \
  ghcr.io/pioborgelt/hark:alpha
```

Downloads ~38 MB of ONNX weights into hark-data on first start (or use `docker compose up -d`). Add it in Home Assistant under Settings > Devices & services > Add integration > **Wyoming Protocol** (host IP, port 10400), then pick it in your assistant.

### Python

```bash
pip install "hark-ww[wyoming,microphone] @ git+https://github.com/pioborgelt/hark.git"

# try it live on your mic
hark listen -p "Okay Haus" -p "Hey Jarvis"

# or run the Wyoming server for Home Assistant
wyoming-hark --uri tcp://0.0.0.0:10400 --phrase "Okay Haus" --phrase "Hey Jarvis"
```

Or from your own code:

```python
from hark.streaming import HarkEngine

engine = HarkEngine(threads=2)
stream = engine.create_stream([
    engine.enroll("Okay Haus"),
    engine.enroll("Hey Jarvis"),
])

for hit in stream.push(audio_float32_16khz):
    print("Triggered:", hit["phrase"])
```

If a phrase is missed from across the room, pass `on_near_miss=print` to `create_stream`. Calls that print nothing never got past Stage 1. You can lower its gate for that phrase with `engine.enroll("Elektra", s1_threshold_override=-0.9)` instead of the default -0.6 in balanced mode. Stage 2 then checks more candidates, which uses more CPU and can also cause more false alarms.

A word on picking phrases: multi-word phrases ("Hey Jarvis", "Hallo Computer", "Smart Mirror") and clear 2–3 syllable single words ("Elektra", "Computer", "Alexa", "Jarvis") both work great in v0.6. Just skip tiny one-syllable words like "Ey" or "Yo", unless you enjoy talking to your toaster by accident.

## Languages

Hark v0.6 was trained on 8 languages: **German, English, Swedish, French, Spanish, Italian, Dutch and Polish**.

You don't have to pick a language anywhere, just type your phrase (and you can mix languages at the same time). Umlauts, accents and made-up names work fine too. Other Latin-alphabet languages might even half-work by accident, though I haven't tested them, and non-Latin scripts aren't supported yet.

## Show us the graphs!

Every Hark number here is zero-shot. I typed the phrase in and streamed 10 to 24 hours of speech, music and noise through it without ever resetting the state.

### Picovoice 24-hour benchmark (10 dB noise)

Six words, 24 hours of real noise at 10 dB SNR each, compared at <= 0.1 false alarms per hour. Hark v0.6 hits **98.05%** (**97.47%** at 80 ms), beating Porcupine v4 (**97.30%**) even though Porcupine trains a separate model for every phrase and Hark only sees the text.

![24h Wake-Word Benchmark at 10 dB Noise](docs/charts/wwb_10db_pareto_v6.png)

![Per-Keyword Hit Rate in 10 dB Noise](docs/charts/wwb_words_10db_v6.png)

### Real-room stuff: single words, music and "just saying okay"

A test set for the things that actually broke in my room: single words in reverb and loud music, German words like *Elektriker* trying to set off "Elektra", people just saying "okay" or "hey", and almost 6 hours of music and rap. Everything runs on the default balanced preset with no per-word tuning.

![Hark v0.6 Everyday-Gate v2](docs/charts/everyday_gate_v6.png)

### Home Assistant wake words (OpenVoiceOS benchmark)

On OpenVoiceOS's streaming benchmark, zero-shot Hark v0.6 hits **95.6%** (`h208`) / **95.1%** (`h144`), beating Open Home Foundation's microWakeWord + Parakeet 110M stack (**73.6%**) even though their models were trained specifically for those three phrases.

![OpenVoiceOS Streaming Benchmark](docs/charts/ovos_ohf_bench_v6.png)

All the tables, per-word numbers, quiet/whisper tests and 8-language Common Voice + Reels numbers are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## How it works

Normal streaming wake word models only look backwards in time so they stay fast. The catch: in a noisy room, "he collects a..." sounds exactly like "Alexa" until you hear the syllable after it.

So Hark splits the job into two models (details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

1. Your phrase goes straight in as plain text. On startup, a small ONNX text encoder turns your phrase into a tiny ~1.5 KB Z-calibrated fingerprint and automatically invents 8 look-alike decoys for it.
2. The first model (~543 KB quantized INT8) runs all the time — either in pure NumPy on your server or directly on an ESP32-S3 satellite in Split Mode. It's tiny enough that it barely moves your CPU meter, while the second model stays asleep.
3. When the first model thinks it heard your phrase, Hark waits just ~0.08 seconds and wakes up the second model (a 26.6 MB INT8 ONNX Whisper-base verifier, ~27.7 ms median on 2 CPU threads) to look at the last 2 seconds of audio and compare your phrase against those 8 look-alikes.

## Alpha heads-up and feedback

This is still an early alpha. Also, I'm an 18-year-old building this in my free time, mostly to learn along the way, so keep your expectations relaxed.

It runs on your Home Assistant server or Pi, like openWakeWord does. If a phrase feels deaf, or it goes off whenever your washing machine beeps, have a look at the logs and [open an issue](https://github.com/pioborgelt/hark/issues/new) with your phrase, the language and your mic setup.

## License

The code is [MIT](LICENSE). The v0.6 model weights ([on Hugging Face](https://huggingface.co/Pioborgelt/hark)) are **Apache-2.0**, trained exclusively on permissive open speech and noise datasets plus open-license synthetic voices. See [NOTICE](NOTICE) for full attribution.
