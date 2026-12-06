"""Home Assistant Wyoming Protocol server for Hark (`wyoming-hark`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import socket
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event, async_read_event
from wyoming.info import Attribution, Describe, Info, WakeModel, WakeProgram
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.wake import Detect, Detection, NotDetected

from .phrases import (
    SUPPORTED_LANGUAGES,
    parse_phrase_spec,
    split_phrase_specs,
)

RATE = 16000

LOGGER = logging.getLogger("wyoming_hark")
STATUS_INTERVAL_SECONDS = 60.0
QUIET_PEAK_DBFS = -50.0
VERSION = "0.5.0-alpha"
# Near-misses this close to the threshold are logged at INFO (and saved as debug clips).
NEAR_MISS_LOG_MARGIN = 2.0


class HarkWyomingState:
    def __init__(
        self,
        engine: Any,
        phrases: list[Any],
        sensitivity: str | float = "balanced",
        threshold_override: float | None = None,
        s1_threshold_override: float | None = None,
        v_weight_override: float | None = None,
        post_frames: int | None = None,
        log_near_misses: bool = True,
        debug_clip_dir: Path | None = None,
        max_debug_clips: int = 30,
        max_dynamic_phrases: int = 8,
    ):
        self.engine = engine
        self.phrases: dict[str, Any] = {p.name: p for p in phrases}
        self.sensitivity = sensitivity
        self.threshold_override = threshold_override
        self.s1_threshold_override = s1_threshold_override
        self.v_weight_override = v_weight_override
        self.post_frames = post_frames
        self.log_near_misses = log_near_misses
        self.debug_clip_dir = debug_clip_dir
        self.max_debug_clips = max_debug_clips
        self.max_dynamic_phrases = max_dynamic_phrases
        self.dynamic_enrollments = 0
        self.lock = asyncio.Lock()
        if self.debug_clip_dir is not None:
            self.debug_clip_dir.mkdir(parents=True, exist_ok=True)

    def build_info(self) -> Info:
        attribution = Attribution(
            name="Pio Borgelt / Hark Contributors",
            url="https://github.com/pioborgelt/hark",
        )
        models = [
            WakeModel(
                name=p.name,
                # Home Assistant shows the description as the wake word name; keep it short.
                # The IPA pronunciation is logged at enrollment instead.
                description=f"{p.phrase} ({p.language.upper()})",
                phrase=p.phrase,
                attribution=attribution,
                installed=True,
                languages=[p.language],
                version=VERSION,
            )
            for p in self.phrases.values()
        ]
        return Info(
            wake=[
                WakeProgram(
                    name="hark",
                    description="Zero-shot phoneme-free wake-word engine (8 languages: DE, EN, SV, FR, ES, IT, NL, PL)",
                    attribution=attribution,
                    installed=True,
                    version=VERSION,
                    models=models,
                )
            ]
        )

    def resolve_targets(self, names: list[str] | None) -> list[Any]:
        if not names:
            return list(self.phrases.values())
        resolved: list[EnrolledPhrase] = []
        for req in names:
            if req in self.phrases:
                resolved.append(self.phrases[req])
                continue
            by_phrase = next(
                (p for p in self.phrases.values() if p.phrase.lower() == req.strip().lower()),
                None,
            )
            if by_phrase is not None:
                resolved.append(by_phrase)
                continue
            # Support dynamic zero-shot enrollment directly from Detect(names=["Okay Küche:de"]).
            # Any network client can send names, so cap how many extra phrases it may add.
            if self.dynamic_enrollments >= self.max_dynamic_phrases:
                LOGGER.warning(
                    'Ignoring unknown wake word "%s": dynamic enrollment limit (%d) reached',
                    req,
                    self.max_dynamic_phrases,
                )
                continue
            try:
                phrase_txt, lang = parse_phrase_spec(req, default_language="en")
                dyn_kw: dict[str, Any] = {}
                if self.s1_threshold_override is not None:
                    dyn_kw["s1_threshold_override"] = self.s1_threshold_override
                if self.v_weight_override is not None:
                    dyn_kw["v_weight_override"] = self.v_weight_override
                enrolled = self.engine.enroll(
                    phrase_txt,
                    language=lang,
                    name=req if ":" not in req else None,
                    sensitivity=self.sensitivity,
                    threshold_override=self.threshold_override,
                    **dyn_kw,
                )
            except (KeyError, ValueError) as exc:
                LOGGER.warning('Cannot enroll requested wake word "%s": %s', req, exc)
                continue
            self.dynamic_enrollments += 1
            self.phrases[enrolled.name] = enrolled
            resolved.append(enrolled)
        if not resolved:
            LOGGER.warning("None of the requested wake words %s are available; using all configured", names)
            return list(self.phrases.values())
        return resolved

    def save_debug_clip(self, kind: str, audio_ring, meta: dict) -> None:
        if self.debug_clip_dir is None or len(audio_ring) == 0:
            return
        try:
            existing = sorted(self.debug_clip_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime)
            while len(existing) >= self.max_debug_clips:
                old = existing.pop(0)
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
            stamp = f"{int(time.time() * 1000)}_{kind}_{meta['name']}"
            wav_path = self.debug_clip_dir / f"{stamp}.wav"
            sf.write(str(wav_path), audio_ring[-RATE * 3 :], RATE)
            wav_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        except Exception as exc:
            LOGGER.warning("Failed to write debug clip: %s", exc)


def _has_buffered_audio_chunk(reader: asyncio.StreamReader) -> bool:
    """Return True iff a complete Wyoming audio-chunk event is already buffered in memory (0 ms wait)."""
    buf = getattr(reader, "_buffer", None)
    if not buf:
        return False
    nl = buf.find(b"\n")
    if nl < 0:
        return False
    try:
        hdr = json.loads(bytes(buf[:nl]))
    except (ValueError, UnicodeDecodeError):
        return False
    if hdr.get("type") != "audio-chunk":
        return False
    need = nl + 1 + int(hdr.get("data_length") or 0) + int(hdr.get("payload_length") or 0)
    return len(buf) >= need


class HarkEventHandler(AsyncEventHandler):
    def __init__(self, state: HarkWyomingState, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state = state
        self.converter = AudioChunkConverter(rate=RATE, width=2, channels=1)
        self.stream: Any | None = None
        self.active_names: list[str] | None = None
        self.detected_in_utterance = False
        self._reset_stats()

    def _reset_stats(self) -> None:
        self.audio_samples = 0
        self.report_samples = 0
        self.report_peak = 0
        self.detections_total = 0
        self.stream_t0: float | None = None
        self.stream_chunks = 0
        self.stream_batches = 0
        self.milestone_logged: set[int] = set()
        self.push_cpu_ms = 0.0

    def _track_audio(self, pcm: bytes, raw_chunks: int = 1) -> None:
        """Log that audio arrives and how loud it is, so users can tell a silent pipeline apart."""
        samples = np.frombuffer(pcm, dtype="<i2")
        if samples.size == 0:
            return
        now = time.perf_counter()
        if self.stream_t0 is None:
            self.stream_t0 = now
        self.stream_chunks += raw_chunks
        self.stream_batches += 1
        self.audio_samples += samples.size
        for sec_x10 in (10, 15, 20):
            if sec_x10 not in self.milestone_logged and self.audio_samples >= (RATE * sec_x10) // 10:
                self.milestone_logged.add(sec_x10)
                LOGGER.info(
                    "Timing: %.1fs audio arrived in %.0fms (%d chunks in %d batches, last=%dB, push_cpu=%.1fms)",
                    sec_x10 / 10.0,
                    (now - self.stream_t0) * 1000.0,
                    self.stream_chunks,
                    self.stream_batches,
                    len(pcm),
                    self.push_cpu_ms,
                )
        self.report_samples += samples.size
        self.report_peak = max(self.report_peak, int(np.abs(samples.astype(np.int32)).max()))
        if self.report_samples < STATUS_INTERVAL_SECONDS * RATE:
            return
        peak_dbfs = 20.0 * np.log10(max(self.report_peak, 1) / 32768.0)
        LOGGER.info(
            "Listening: %.0f s audio received, peak level %.1f dBFS in the last %.0f s, %d detection(s)",
            self.audio_samples / RATE,
            peak_dbfs,
            self.report_samples / RATE,
            self.detections_total,
        )
        if peak_dbfs < QUIET_PEAK_DBFS:
            LOGGER.warning("Audio is nearly silent (peak %.1f dBFS) - is the microphone muted?", peak_dbfs)
        self.report_samples = 0
        self.report_peak = 0

    def _log_stream_end(self, reason: str) -> None:
        if self.audio_samples:
            LOGGER.info(
                "Audio stream ended (%s) after %.1f s, %d detection(s)",
                reason,
                self.audio_samples / RATE,
                self.detections_total,
            )
        self._reset_stats()

    def _ensure_stream(self) -> Any:
        if self.stream is None:
            targets = self.state.resolve_targets(self.active_names)
            stream_kwargs: dict[str, Any] = {
                "targets": targets,
                "on_near_miss": self._on_near_miss,
            }
            if self.state.post_frames is not None:
                stream_kwargs["post_frames"] = self.state.post_frames
            self.stream = self.state.engine.create_stream(**stream_kwargs)
            LOGGER.info(
                "Audio stream started, listening for: %s",
                ", ".join(f'"{t.phrase}" ({t.language})' for t in targets),
            )
        return self.stream

    def _on_near_miss(self, info: dict) -> None:
        # With the low v0.5 Stage-1 gate most rejections are far from the threshold (speech, TV);
        # only the close ones help when a wake word was missed, so only those go to the log/clips.
        close = info["combined_score"] >= info["threshold"] - NEAR_MISS_LOG_MARGIN
        if self.state.log_near_misses:
            s2_ms = f", s2_ms={info['s2_ms']:.1f}" if "s2_ms" in info else ""
            LOGGER.log(
                logging.INFO if close else logging.DEBUG,
                'Near-miss rejected by Stage-2: phrase="%s" (%s) combined=%.2f < %.2f '
                "(s1=%.2f, s2=%.2f%s, rms=%.1fdBFS)",
                info["phrase"],
                info["language"],
                info["combined_score"],
                info["threshold"],
                info["s1_score"],
                info["s2_logit"],
                s2_ms,
                info["rms_dbfs"],
            )
        if close and self.stream is not None:
            self.state.save_debug_clip("nearmiss", self.stream.audio_ring, info)

    async def _emit_detections(self, detections: list[dict]) -> None:
        for det in detections:
            self.detected_in_utterance = True
            self.detections_total += 1
            s2_ms = f", s2_ms={det['s2_ms']:.1f}" if "s2_ms" in det else ""
            el_ms = f", stream_ms={(time.perf_counter() - self.stream_t0) * 1000.0:.0f}" if self.stream_t0 is not None else ""
            LOGGER.info(
                'DETECTED: phrase="%s" (%s) name=%s combined=%.2f >= %.2f '
                "(s1=%.2f, s2=%.2f%s%s, rms=%.1fdBFS)",
                det["phrase"],
                det["language"],
                det["name"],
                det["combined_score"],
                det["threshold"],
                det["s1_score"],
                det["s2_logit"],
                s2_ms,
                el_ms,
                det["rms_dbfs"],
            )
            if self.stream is not None:
                self.state.save_debug_clip("detected", self.stream.audio_ring, det)
            await self.write_event(
                Detection(
                    name=det["name"],
                    timestamp=int(det["time"] * 1000),
                ).event()
            )

    async def _process_pcm_batch(self, pcm: bytes, raw_chunks: int = 1) -> None:
        stream = self._ensure_stream()
        t_p0 = time.perf_counter()
        if self.stream_t0 is None:
            self.stream_t0 = t_p0
        async with self.state.lock:
            detections = stream.push_pcm16(pcm)
        self.push_cpu_ms += (time.perf_counter() - t_p0) * 1000.0
        self._track_audio(pcm, raw_chunks=raw_chunks)
        if detections:
            await self._emit_detections(detections)

    async def run(self) -> None:
        """Receive events with zero-wait AudioChunk burst coalescing and TCP_NODELAY."""
        self._is_running = True
        sock = self.writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        try:
            while self._is_running:
                event = await async_read_event(self.reader)
                if event is None:
                    break

                if AudioChunk.is_type(event.type):
                    first_pcm = self.converter.convert(AudioChunk.from_event(event)).audio
                    parts = [first_pcm]
                    total_bytes = len(first_pcm)
                    # Coalesce any complete AudioChunk events already sitting in the TCP receive buffer.
                    # Adds 0 ms wait on live streams while speeding Split-Mode pre-roll bursts ~10x!
                    while total_bytes < 64000 and _has_buffered_audio_chunk(self.reader):
                        nxt = await async_read_event(self.reader)
                        if nxt is None:
                            self._is_running = False
                            break
                        pcm_n = self.converter.convert(AudioChunk.from_event(nxt)).audio
                        parts.append(pcm_n)
                        total_bytes += len(pcm_n)
                    batch_pcm = parts[0] if len(parts) == 1 else b"".join(parts)
                    await self._process_pcm_batch(batch_pcm, raw_chunks=len(parts))
                    continue

                if not (await self.handle_event(event)):
                    break
        finally:
            await self.disconnect()
            self.writer.close()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.state.build_info().event())
            return True

        if Detect.is_type(event.type):
            detect = Detect.from_event(event)
            self.active_names = detect.names or None
            self.stream = None
            self.detected_in_utterance = False
            return True

        if AudioStart.is_type(event.type):
            self.detected_in_utterance = False
            if self.stream is not None:
                self.stream.reset()
            return True

        if AudioChunk.is_type(event.type):
            chunk = self.converter.convert(AudioChunk.from_event(event))
            await self._process_pcm_batch(chunk.audio, raw_chunks=1)
            return True

        if AudioStop.is_type(event.type):
            if self.stream is not None:
                async with self.state.lock:
                    detections = self.stream.flush()
                if detections:
                    await self._emit_detections(detections)
                self.stream.reset()
            self._log_stream_end("audio-stop")
            if not self.detected_in_utterance:
                await self.write_event(NotDetected().event())
            return False

        return True

    async def disconnect(self) -> None:
        self._log_stream_end("client disconnected")
        await super().disconnect()


def enroll_phrases(
    engine: Any,
    specs: list[str],
    default_language: str = "en",
    sensitivity: str | float = "balanced",
    threshold_override: float | None = None,
    s1_threshold_override: float | None = None,
    v_weight_override: float | None = None,
) -> list[Any]:
    """Enroll every valid phrase; a single bad entry must not take the whole service down."""
    enrolled: dict[str, Any] = {}
    extra_kw: dict[str, Any] = {}
    if s1_threshold_override is not None:
        extra_kw["s1_threshold_override"] = s1_threshold_override
    if v_weight_override is not None:
        extra_kw["v_weight_override"] = v_weight_override
    for spec in specs:
        try:
            phrase, lang = parse_phrase_spec(spec, default_language=default_language)
            target = engine.enroll(
                phrase=phrase,
                language=lang,
                sensitivity=sensitivity,
                threshold_override=threshold_override,
                **extra_kw,
            )
        except (KeyError, ValueError) as exc:
            LOGGER.error('Skipping wake phrase "%s": %s', spec, exc)
            continue
        if target.name in enrolled:
            LOGGER.warning('Skipping duplicate wake phrase "%s" (%s)', spec, target.name)
            continue
        enrolled[target.name] = target
    return list(enrolled.values())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wyoming-hark",
        description="Wyoming Protocol wake-word server for Home Assistant powered by Hark.",
    )
    p.add_argument(
        "--uri",
        default=os.environ.get("HARK_URI", "tcp://0.0.0.0:10400"),
        help="Server URI, e.g. tcp://0.0.0.0:10400",
    )
    p.add_argument(
        "--phrase",
        action="append",
        dest="phrases",
        default=[],
        help='Wake phrase with language tag, e.g. "Okay Haus:de" or "Hey Jarvis:en" (repeatable)',
    )
    p.add_argument(
        "--default-language",
        choices=list(SUPPORTED_LANGUAGES),
        default=os.environ.get("HARK_LANGUAGE", "en"),
    )
    p.add_argument(
        "--sensitivity",
        default=os.environ.get("HARK_SENSITIVITY", "balanced"),
        help="strict | balanced | sensitive | float in [0.0, 1.0]",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=float(os.environ["HARK_THRESHOLD"]) if os.environ.get("HARK_THRESHOLD") else None,
        help="Optional explicit combined Stage-1+Stage-2 score threshold override",
    )
    p.add_argument(
        "--s1-threshold",
        type=float,
        default=float(os.environ["HARK_S1_THRESHOLD"]) if os.environ.get("HARK_S1_THRESHOLD") else None,
        help="Optional explicit Stage-1 score threshold override (Hark v0.5)",
    )
    p.add_argument(
        "--v-weight",
        type=float,
        default=float(os.environ["HARK_V_WEIGHT"]) if os.environ.get("HARK_V_WEIGHT") else None,
        help="Optional explicit Stage-2 verifier blend weight override (Hark v0.5)",
    )
    p.add_argument(
        "--post-frames",
        type=int,
        default=int(os.environ["HARK_POST_FRAMES"]) if os.environ.get("HARK_POST_FRAMES") else None,
        help="Optional explicit post-trigger lookahead frames (20 ms/frame, Hark v0.5 default 4)",
    )
    p.add_argument(
        "--v5-release",
        default=os.environ.get("HARK_V5_RELEASE_DIR"),
        help="Path to zero-PyTorch Hark v0.5 Pure-ONNX release directory",
    )
    p.add_argument(
        "--esp-profile",
        choices=["h208", "h144"],
        default=os.environ.get("HARK_ESP_PROFILE", "h208"),
        help="ESP32-S3 Stage-1 profile for Hark v0.5 (h208=543KB, h144=263KB)",
    )
    p.add_argument("--stage1", default=os.environ.get("HARK_STAGE1_MODEL"), help="Path to legacy Stage-1 .pt checkpoint")
    p.add_argument("--stage2", default=os.environ.get("HARK_STAGE2_MODEL"), help="Path to legacy Stage-2 .pt checkpoint")
    p.add_argument("--cache-dir", default=os.environ.get("HARK_CACHE_DIR"), help="Model download cache directory")
    p.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("HARK_THREADS", "2")),
        help="CPU inference threads (default: 2)",
    )
    p.add_argument(
        "--no-near-miss-logs",
        action="store_true",
        default=os.environ.get("HARK_LOG_NEAR_MISSES", "true").lower() in ("0", "false", "no"),
        help="Disable logging Stage-1 candidates rejected by Stage-2",
    )
    p.add_argument(
        "--debug-clip-dir",
        default=os.environ.get("HARK_DEBUG_CLIP_DIR", ""),
        help="Optional directory to save last 30 detected/near-miss 3s WAV clips locally",
    )
    p.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    return p


async def async_main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    raw_phrases = list(args.phrases)
    env_phrases = os.environ.get("HARK_PHRASES", "").strip()
    if env_phrases:
        raw_phrases.append(env_phrases)
    if not raw_phrases:
        raw_phrases = ["Hey Jarvis:en", "Okay Haus:de"]

    engine: Any
    v5_dir = None
    if args.v5_release or (not args.stage1 and not args.stage2):
        from .v5_runtime import HarkV5Engine, resolve_v5_release_dir

        v5_dir = resolve_v5_release_dir(args.v5_release, cache_dir=args.cache_dir, esp_profile=args.esp_profile)
        LOGGER.info("Starting Zero-PyTorch Hark v0.5 Pure-ONNX INT8 engine from %s (esp=%s)", v5_dir, args.esp_profile)
        engine = HarkV5Engine(v5_dir, esp_profile=args.esp_profile, verifier_threads=args.threads)

    if v5_dir is None:
        from .streaming import HarkEngine  # legacy v0.4 checkpoints (needs torch)

        engine = HarkEngine(
            stage1_checkpoint=args.stage1,
            stage2_checkpoint=args.stage2,
            threads=args.threads,
            cache_dir=args.cache_dir,
        )
    enrolled = enroll_phrases(
        engine,
        split_phrase_specs(raw_phrases),
        default_language=args.default_language,
        sensitivity=args.sensitivity,
        threshold_override=args.threshold,
        s1_threshold_override=args.s1_threshold,
        v_weight_override=args.v_weight,
    )
    if not enrolled:
        raise SystemExit("No valid wake phrase configured; see the errors above")

    state = HarkWyomingState(
        engine=engine,
        phrases=enrolled,
        sensitivity=args.sensitivity,
        threshold_override=args.threshold,
        s1_threshold_override=args.s1_threshold,
        v_weight_override=args.v_weight,
        post_frames=args.post_frames,
        log_near_misses=not args.no_near_miss_logs,
        debug_clip_dir=Path(args.debug_clip_dir) if args.debug_clip_dir else None,
    )

    server = AsyncServer.from_uri(args.uri)
    LOGGER.info(
        "wyoming-hark %s listening on %s (%d wake phrases ready)",
        VERSION,
        args.uri,
        len(enrolled),
    )
    await server.run(partial(HarkEventHandler, state))


def main(argv: list[str] | None = None) -> None:
    try:
        asyncio.run(async_main(argv))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
