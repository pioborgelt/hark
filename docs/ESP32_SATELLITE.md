# ESP32 satellites (Voice PE & ReSpeaker Lite)

Stock Voice PE and ReSpeaker Lite firmware only listen for a few fixed on-device wake words. The Hark firmware adds one setting, **Wake word engine location**, with three modes:

- **On device:** behaves identically to the stock firmware.
- **Hark Split (ESP32 Stage 1):** runs Hark v0.5's 543 KB INT8 Stage 1 directly on the ESP32-S3 with zero idle Wi-Fi streaming. Only when Stage 1 hears a candidate does the satellite burst a 1.6 s PSRAM pre-roll plus your live command to Home Assistant for Stage 2 Whisper verification (~150–250 ms end-to-end activation latency). If Stage 2 rejects it, the satellite cancels silently without flashing LEDs, playing a chime, or ducking music.
- **In Home Assistant:** streams the microphone continuously to Home Assistant so Hark listens for all configured phrases on the server.

In both Hark modes, music only ducks and the wake sound chime only plays once Hark confirms the wake word. The center button, mute switch, timers and "stop" word keep working as usual. The firmware also applies +12 dB microphone gain before 16-bit truncation, enables Home Assistant's 31 dBFS auto-gain, disables Wi-Fi modem sleep (`power_save_mode: NONE`) for low-latency bursts, keeps HTTP/Sendspin task stacks in PSRAM for internal SRAM headroom, and patches a race condition in ESPHome's `voice_assistant` where a late `RUN_END` from a cancelled run could kill the next one.

Supported boards:
- **Home Assistant Voice PE (16 MB, standard model):** based on official `26.11.0`. Includes on-device Hark v0.5 Stage 1, wake sound and auto-gain (8 MB models aren't built yet). Feedback in [issue #1](https://github.com/pioborgelt/hark/issues/1) helps a lot.
- **ReSpeaker Lite (XIAO ESP32-S3):** based on formatBCE's `2026.11.1`, tested end-to-end on real hardware. Needs a 2.4 GHz U.FL antenna on the XIAO and [XMOS 48 kHz I2S firmware 1.1.0+](https://wiki.seeedstudio.com/xiao_respeaker/#flash-the-i2s-firmware) (flashed via the main board USB port; skip if you already ran formatBCE's firmware).

## Setup

You need a USB-C data cable, Chrome or Edge on a computer, and the Hark app running in Home Assistant (steps 1 to 3 of the [app docs](../hark_addon/DOCS.md)).

1. **Flash once over USB.** Plug the device into your computer (on ReSpeaker Lite, use the USB-C port on the small XIAO board). Open [pioborgelt.github.io/hark/firmware](https://pioborgelt.github.io/hark/firmware/), pick your device, click **Install Hark firmware**, select **USB JTAG/serial debug unit**, and install (~30 s). USB flashing wipes Wi-Fi, so enter your Wi-Fi at the end, then click **Skip**.
2. **Add to Home Assistant.** Go to Settings > Devices & services (Geräte & Dienste), click **Add** on the discovered device, then **Submit**. In the setup wizard, click **Skip** on the "Okay Nabu" screen (ignore any false muted warning on ReSpeaker), pick your local processing option, and note which assistant it uses.
3. **Attach Hark.** Open Settings > Voice assistants (Sprachassistenten), click that assistant, open the three-dot menu in the top right, choose **Add streaming wake word**, and pick **hark** + your phrase.
4. **Pick a mode.** Open Settings > Devices & services > ESPHome > your device, and set **Wake word engine location** to **Hark Split (ESP32 Stage 1)** (recommended for a single phrase with 0% idle Wi-Fi) or **In Home Assistant** (for multiple simultaneous phrases).
   - Under Diagnostic, **Streaming status** switches to `Hark Stage 1 local (0% Wi-Fi idle)` in Split mode or `streaming, waiting for wake word` in Streaming mode.
   - In Split mode, the Hark Home Assistant app automatically compiles your configured wake phrase into a ~1.5 KB `HKWPv5` packet (with zero-shot Z-calibration) and syncs it to every Hark satellite over Wi-Fi (you can verify the active word under **Hark Stage 1 phrase**). No reflashing needed when you change your phrase.

Say your wake word, wait for the chime, and give your command.

## Updates and going back

Future Hark builds show up as normal firmware updates in Home Assistant and keep your settings. To go back to stock, flash over USB from the [Voice PE installer](https://esphome.github.io/home-assistant-voice-pe/) or [formatBCE's ReSpeaker Lite installer](https://formatbce.github.io/Respeaker-ESPHome-integration/lite/).

## Troubleshooting

- **Device not listed in Chrome:** Try a different USB cable (many are charge-only). On ReSpeaker Lite, hold **BOOT** on the XIAO while plugging in. On Linux, run `sudo usermod -aG dialout $USER` and re-login.
- **Flash fails halfway:** Reload the page and try a direct USB port without a hub.
- **Nothing in the Hark log:** Check that **Wake word engine location** is set to **Hark Split (ESP32 Stage 1)** or **In Home Assistant**, the device's **Assistant** matches the one with Hark (satellites ignore the "preferred" assistant), and that assistant has speech-to-text set up.
- **Stage 1 phrase didn't update in Split mode:** Make sure you updated the Hark app in Home Assistant to `0.5.0-alpha` or newer (it syncs `HKWPv5` packets automatically every 45 s). You can also inspect **Hark Stage 1 phrase** and **Hark Stage 1 threshold** on the ESPHome device page.
- **Misses or lag in Streaming mode:** Usually Wi-Fi drops. Switch to **Hark Split (ESP32 Stage 1)** so audio only crosses Wi-Fi on a wake word, or check the ReSpeaker U.FL antenna.
- **First word cut off:** Pause briefly (~0.2 s) after the wake word while Stage 2 confirms it.
- **ReSpeaker mute / user buttons dead:** Needs the `USR->D2` and `MUTE->D3` solder jumpers bridged on the board.
- **Reflashing over USB / changing Wi-Fi:** USB flashing resets the device, so re-enter Wi-Fi, click **Reconfigure** in Home Assistant, and pick your **Wake word engine location** again.

Technical details and build steps are in [firmware/README.md](../firmware/README.md).
