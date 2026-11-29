# How Hark works under the hood

Hark is a zero-shot wake word engine for continuous 16 kHz audio. You type a phrase in any of 8 languages (German, English, Swedish, French, Spanish, Italian, Dutch, Polish), and it starts listening immediately. No recordings, no per-word training, and as of v0.4, no phoneme dictionary or eSpeak either.

The core problem with wake words is simple: a model that runs 24/7 on a Raspberry Pi has to be tiny and look only at past audio, which makes it easy to fool ("he collects a..." sounds a lot like "Alexa" right up until the next syllable). A bigger model that listens to the full clip is much smarter, but way too heavy to run nonstop.

So Hark splits the job in two: one tiny guard dog that never sleeps, and one heavier bouncer that only gets off the couch when needed.

## 1. Turning your phrase into a target (once on startup)

In v0.3, Hark used eSpeak to convert text into IPA phonemes. That worked okay for English and German, broke in weird ways on made-up names, and dragged a whole speech synthesizer into every install.

In v0.4, your phrase goes straight in as raw UTF-8 text:

- A small character encoder compiles your phrase into a compact ~2 KB query packet (a short sequence of quantized character vectors plus weights for which parts of the phrase matter most).
- At the same time, Hark automatically generates 8 look-alike decoy phrases ("foils"), like swapping a consonant, reversing word order, or dropping a letter. Those decoys are used later by Stage 2 so it doesn't just ask "did that vaguely sound like Jarvis?", it asks "did that sound more like Jarvis than like Darvis, Garvis, or Jarvis-es?".

## 2. Stage 1: always-on streaming listener

Stage 1 listens to your microphone nonstop and does almost all of its work in pure NumPy (no PyTorch overhead per audio chunk):

- **Audio frontend:** turns incoming 16 kHz audio into 48-bin log-mel frames at 50 Hz (every 20 ms), with a simple automatic gain stage so whispers and loud rooms look reasonably similar.
- **Encoder:** a tiny causal 1D conv network (~540 KB quantized to INT8) that only looks backwards in time and carries its small state from chunk to chunk. On a normal CPU it takes around 1.5 ms per 100 ms of audio.
- **Matcher:** compares the live audio stream against your compiled phrase step by step in order, plus a foreground-speech gate so background music and TV chatter don't constantly poke Stage 2.

Most of the day, Stage 1 sees nothing interesting and Stage 2 stays completely asleep.

## 3. Stage 2: the Whisper-based bouncer

Only when Stage 1 fires a candidate does Stage 2 wake up:

- Hark waits about 0.28 seconds after Stage 1 triggers so it also hears what came right after the phrase (that's why there's a tiny beat before the chime).
- It grabs the last 2.0 seconds of audio, runs it through a Whisper-base audio encoder, and matches it against your wake phrase and all 8 look-alike foils at the same time.
- The Stage 1 and Stage 2 scores are combined and checked against your sensitivity setting (strict, balanced, or sensitive). Very short phrases automatically get a slightly stricter bar so random coughs don't summon your smart home.

If Stage 2 rejects a candidate, Hark logs it as a near miss (handy if you're wondering why it ignored you, or grateful that it ignored your podcast).

## Where the code lives

- Audio frontend and Stage 1 encoder: [hark/esp_v4_model.py](../hark/esp_v4_model.py)
- Stage 2 Whisper verifier and foil generator: [hark/v4_whisper_verifier.py](../hark/v4_whisper_verifier.py)
- Pure-NumPy streaming runtime and thresholds: [hark/v4_runtime.py](../hark/v4_runtime.py)
- Unified engine wrapper and weight loader: [hark/streaming.py](../hark/streaming.py)
- Browser demo export (same models in ONNX): [scripts/export_web_demo.py](../scripts/export_web_demo.py)
