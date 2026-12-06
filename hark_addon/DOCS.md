# Hark Wake Word

Hark listens for any wake phrase you type in, across 8 languages (German, English, Swedish, French, Spanish, Italian, Dutch, Polish). No recordings, no training, no phoneme dictionary, and as of v0.5 no PyTorch (Pure-ONNX INT8, ~150 MB RAM).

If your Home Assistant is in German: it calls a wake word "Aktivierungswort". I've put the German menu names in brackets where they help.

## Before you start

Hark only does the wake word. Your assistant also needs speech-to-text and text-to-speech, for example the Whisper (or Speech-to-Phrase) and Piper apps. Install those first and add them under Settings > Devices & services once they show up there. Without speech-to-text, Home Assistant quietly refuses to start the assistant and Hark never hears anything.

German speakers: the Whisper app starts out in English, so set its language to de in its configuration.

You also need a device that streams its microphone to Home Assistant (a "satellite"), more on that below.

## Setup

1. On the Configuration tab, add your wake phrases. Just enter plain text like "Hallo Computer" or "Hey Jarvis". You can still add an optional language tag (:de, :en, :sv, :fr, :es, :it, :nl, :pl) like "Hallo Computer:de" or "Hej Hem:sv", though Hark doesn't need it anymore. Press Enter after each phrase, then Save.
2. Start the app on the Info tab. The first start downloads the ~40 MB ONNX models and verifies their SHA256 checksums. Afterwards the Log tab lists each compiled phrase and its slug.
3. Go to Settings > Devices & services (Geräte & Dienste). Under "Discovered" (Entdeckt) you'll see Hark Wake Word. Click Add, then Submit.
4. Open Settings > Voice assistants (Sprachassistenten) and click your assistant. The wake word setting is hidden in the three-dot menu in the top right of that dialog: "Add streaming wake word" (Streaming-Aktivierungswort hinzufügen). Choose hark as the engine and your phrase as the wake word, then Update.
5. Check that your satellite actually uses this assistant: Settings > Devices & services, open your satellite and look at its Assistant setting. Satellites don't follow the "preferred" assistant.

Now say the wake word, wait for the chime (or pause briefly) and then say your command. Hark confirms the wake word about 0.15–0.25 seconds after you finish it.

## Which devices work with it?

Hark works with any satellite that streams audio to Home Assistant. On a Home Assistant Voice PE or ReSpeaker Lite with Hark firmware, you can pick either "Hark Split (ESP32 Stage 1)" (runs Stage 1 locally on the ESP32-S3 with zero idle Wi-Fi; this app automatically syncs your wake phrase over Wi-Fi as an `HKWPv5` packet) or "In Home Assistant" (continuous streaming). If you use wyoming-satellite on a Raspberry Pi or Linux PC, run it without a local wake word service.

## When something doesn't work

**Nothing in the log when you speak.** As soon as Home Assistant sends audio, the log says "Audio stream started, listening for: ...", and then once a minute shows a "Listening: ..." line with the audio level. If you never see those, Home Assistant isn't running a wake word pipeline for your device. Check speech-to-text and the satellite's assistant (see above).

**The satellite stopped listening.** After this app restarts or updates, after you switch assistants, or after a failed command like "no text recognized", Home Assistant doesn't always restart the satellite. Reload it under Settings > Devices & services > Wyoming Protocol, three-dot menu next to the satellite, "Reload". Or just restart the satellite. The FAQ has an automation that does this for you after every Home Assistant start.

**A new phrase is missing from the wake word list.** Reload the Hark Wake Word entry the same way.

**You want two phrases.** Home Assistant listens for one wake word per assistant. Create a second assistant for a second phrase.

**The first word of your command is cut off.** Pause briefly after the wake word.

**There's no update button.** Home Assistant creates it when its Supervisor integration starts, so it's missing right after the first install. Restart Home Assistant once, or reload Settings > Devices & services > Home Assistant Supervisor. "Rebuild" does not install a newer version.

**Saving fails with "does not match regular expression".** Check that any optional language tag is one of :de, :en, :sv, :fr, :es, :it, :nl, :pl (or just leave the :lang part off).

**The app stopped.** Check the Log tab, and turn on Watchdog on the Info tab so Home Assistant restarts it automatically.

More answers in the FAQ: https://github.com/pioborgelt/hark/blob/main/docs/FAQ.md

## Options

**Wake phrases.** Plain text ("Hallo Computer") or with an optional language tag (:de, :en, :sv, :fr, :es, :it, :nl, :pl). Three or four syllables work best.

**Sensitivity.** `strict` gives fewer false triggers, `sensitive` fewer misses, `balanced` sits in between.

**Stage 1 model profile.** `h208` (543 KB, default, highest accuracy) or `h144` (263 KB, half the CPU load for smaller boards). Keep this matching your ESP32 firmware profile.

**CPU threads.** How many threads Hark uses for detection.

**Log near misses.** Logs close candidates that Stage 2 rejected, with their scores. Handy for tuning.

**Save debug clips.** Keeps the last 30 detected or rejected three-second clips in `/data/debug_clips`. This records real audio from your room, so leave it off unless you're debugging.

## Network

Home Assistant talks to the app over its internal network, so no port is opened on your host. That's also why it doesn't clash with the openWakeWord app, which uses the same port. Only set a host port under Configuration > Network if something outside Home Assistant needs to reach it.

## Status

This is an alpha. If it misses you or goes off when it shouldn't, please [open an issue](https://github.com/pioborgelt/hark/issues/new) with the phrase, language, sensitivity, your microphone and the near-miss lines from the log.
