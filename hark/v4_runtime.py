"""Optimized CPU streaming runtime for Hark-v4 (100% phoneme-free).

Combines the performance findings from live Winserver/CPU deployment:
1. `NumpyEspV4Stream`: Pure-NumPy time-major port of `CausalLogMelNorm48` + INT8-folded
   `HarkEspV4Encoder` (~1.5 ms per 100 ms audio block vs ~5.0 ms in PyTorch, 0.0 score diff).
2. `EspV4Decoder`: Streaming monotonic character-embedding Viterbi + on-chip Reels gate,
   bit-equivalent to `hark.esp_v4_model._decode_esp_v4_monotonic_njit`.
3. `cache_text_encoder`: Memoizes `HarkV4WhisperVerifier.text_enc.forward` per fixed phrase+foils
   cohort (0.0 score diff, saves ~8 ms per Stage-2 candidate).
4. Per-candidate multi-threaded Stage-2 verification (`verifier_threads`, default 2) while
   keeping continuous Stage-1 streaming lightweight and single-threaded.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from .audio import RATE
from .esp_v4_model import (
    CausalLogMelNorm48,
    EspV4QueryCompiler,
    HarkEspV4Encoder,
    compile_hkwp4_packet,
    quantize_unit_to_int8_np,
    unpack_hkwp4_packet,
)
from .v4_whisper_verifier import HarkV4WhisperVerifier

V4_WINDOW_SAMPLES = 32000  # 2.0 s @ 16 kHz
V4_FRAME_SAMPLES = 320  # 20 ms @ 16 kHz (50 Hz)
V4_POST_FRAMES = 14  # 280 ms post-trigger lookahead (matches Round 234 eval)

# Calibrated on PAI-Bench DE (1,020 trials) & EN (800 trials) vs 28.2 h continuous speech+music (+ OVOS Track A):
# - strict:    0 FA / 28 h   (84.2% DE, 82.2% EN, 0 rap FA)
# - balanced:  ~2 FA / 28 h  (~90.5% DE, ~94.5% EN, 0 rap FA)
# - sensitive: ~7 FA / 28 h  (91.6% DE, 96.4% EN, 0 rap FA; looser Stage 1 for short noisy words)
V4_SENSITIVITY_PRESETS: dict[str, dict[str, float]] = {
    "strict": {
        "s1_threshold": 0.34,
        "v_weight": 0.50,
        "combined_threshold": 3.05,
        "short_phrase_bonus": 0.25,
    },
    "balanced": {
        "s1_threshold": 0.34,
        "v_weight": 0.50,
        "combined_threshold": 2.30,
        "short_phrase_bonus": 0.20,
    },
    "sensitive": {
        "s1_threshold": 0.32,
        "v_weight": 0.50,
        "combined_threshold": 2.15,
        "short_phrase_bonus": 0.15,
    },
}


def resolve_v4_sensitivity(
    sensitivity: str | float = "balanced",
    threshold_override: float | None = None,
) -> dict[str, float]:
    if isinstance(sensitivity, str) and sensitivity in V4_SENSITIVITY_PRESETS:
        cfg = dict(V4_SENSITIVITY_PRESETS[sensitivity])
    else:
        try:
            val = float(sensitivity)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"sensitivity must be one of {tuple(V4_SENSITIVITY_PRESETS)} or a float in [0.0, 1.0]"
            ) from exc
        val = max(0.0, min(1.0, val))
        # 0.0 -> strict (3.10), 0.5 -> balanced (2.35), 1.0 -> sensitive (1.60)
        cfg = {
            "s1_threshold": 0.35 - 0.03 * val,
            "v_weight": 0.50,
            "combined_threshold": 3.10 - 1.50 * val,
            "short_phrase_bonus": 0.25 - 0.10 * val,
        }
    if threshold_override is not None:
        cfg["combined_threshold"] = float(threshold_override)
        cfg["short_phrase_bonus"] = 0.0
    return cfg


def cache_text_encoder(verifier: HarkV4WhisperVerifier, limit: int = 64) -> HarkV4WhisperVerifier:
    """Memoize `verifier.text_enc.forward` — phrase and foil tokens are fixed per wake word."""
    module = verifier.text_enc
    if getattr(module, "_hark_cached", False):
        return verifier
    forward = module.forward
    cache: dict[tuple, tuple] = {}

    def cached(token_ids: torch.Tensor, lengths: torch.Tensor):
        key = (
            tuple(token_ids.shape),
            token_ids.detach().cpu().numpy().tobytes(),
            lengths.detach().cpu().numpy().tobytes(),
        )
        hit = cache.get(key)
        if hit is None:
            hit = forward(token_ids, lengths)
            if len(cache) < limit:
                cache[key] = hit
        return hit

    module.forward = cached  # type: ignore[method-assign]
    module._hark_cached = True  # type: ignore[attr-defined]
    return verifier


class NumpyEspV4Stream:
    """Pure-NumPy streaming port of `CausalLogMelNorm48` + INT8-folded `HarkEspV4Encoder`.

    Because the encoder is tiny (~0.6 MMAC/frame), PyTorch per-op dispatch dominates CPU cost;
    running the identical float32 math over time-major `(T, C)` NumPy arrays cuts block latency
    ~3.3x while matching `HarkEspV4Encoder` offline scores with 0.0 diff.
    """

    def __init__(self, front: CausalLogMelNorm48, model: HarkEspV4Encoder):
        def arr(tensor: torch.Tensor) -> np.ndarray:
            return tensor.detach().float().cpu().numpy().copy()

        self.win = int(front.win_length)
        self.hop = int(front.hop_length)
        self.n_fft = int(front.n_fft)
        self.alpha = np.float32(front.agc_alpha)
        self.target_rms = np.float32(front.target_rms)
        self.rms_floor = np.float32(front.rms_floor)
        self.max_gain = np.float32(front.max_gain)
        self.window = arr(front.window)
        self.fb_t = arr(front.fb).T.copy()

        # Model must already have BatchNorm folded via `apply_folded_int8_v4`.
        stem = arr(model.stem_conv.weight)  # (C_out, C_in, K)
        self.stem_ctx = int(stem.shape[2] - 1)
        self.stem_w = stem.transpose(1, 2, 0).reshape(-1, stem.shape[0]).copy()  # (C_in*K, C_out)
        self.stem_b = arr(model.stem_conv.bias)
        self.blocks = []
        for block in model.blocks:
            dw = arr(block.dw.weight)[:, 0, :]  # (C, K)
            self.blocks.append((
                int(block.dilation),
                int((dw.shape[1] - 1) * block.dilation),
                dw.T.copy(),  # (K, C)
                arr(block.dw.bias),
                arr(block.pw.weight)[:, :, 0].T.copy(),  # (C, C)
                arr(block.pw.bias),
            ))
        self.lat_w = arr(model.lat_conv.weight)[:, :, 0].T.copy()
        self.lat_b = arr(model.lat_conv.bias)
        self.fg_w = arr(model.fg_conv.weight)[:, :, 0].T.copy()
        self.fg_b = arr(model.fg_conv.bias)
        self.bins = int(stem.shape[1])
        self.reset()

    def reset(self) -> None:
        self.agc: np.float32 | None = None
        self.stem_hist = np.zeros((self.stem_ctx, self.bins), dtype=np.float32)
        self.hists = [
            np.zeros((ctx, dw.shape[1]), dtype=np.float32)
            for _, ctx, dw, _, _, _ in self.blocks
        ]

    def features(self, chunk: np.ndarray) -> np.ndarray:
        frames = np.lib.stride_tricks.sliding_window_view(chunk, self.win)[:: self.hop]
        rms = np.sqrt(np.square(frames).mean(axis=1, dtype=np.float32) + np.float32(1e-12))
        r = (
            np.float32(max(float(rms[:12].mean()), float(self.rms_floor)))
            if self.agc is None
            else self.agc
        )
        keep = np.float32(1.0) - self.alpha
        seq = np.empty_like(rms)
        for t, value in enumerate(rms):
            r = keep * r + self.alpha * value
            seq[t] = r
        self.agc = r
        gain = np.minimum(self.target_rms / np.maximum(seq, self.rms_floor), self.max_gain)
        spec = np.fft.rfft(frames * gain[:, None] * self.window, n=self.n_fft, axis=-1)
        power = spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2
        mel = np.log(np.maximum(power @ self.fb_t, np.float32(1e-7)))
        std = np.maximum(mel.std(axis=1, ddof=1, keepdims=True), np.float32(0.1))
        return np.clip((mel - mel.mean(axis=1, keepdims=True)) / std, -4.0, 4.0).astype(np.float32)

    def encode(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frames = len(features)
        joined = np.concatenate((self.stem_hist, features))
        self.stem_hist = joined[-self.stem_ctx :].copy()
        taps = np.lib.stride_tricks.sliding_window_view(joined, self.stem_ctx + 1, axis=0)
        h = np.clip(taps.reshape(frames, -1) @ self.stem_w + self.stem_b, 0.0, 6.0)
        for index, (dilation, ctx, dw, dw_b, pw, pw_b) in enumerate(self.blocks):
            joined = np.concatenate((self.hists[index], h))
            self.hists[index] = joined[-ctx:].copy()
            y = dw_b + joined[:frames] * dw[0]
            for k in range(1, len(dw)):
                y += joined[k * dilation : k * dilation + frames] * dw[k]
            np.clip(y, 0.0, 6.0, out=y)
            h = h + np.clip(y @ pw + pw_b, 0.0, 6.0)
        latent = h @ self.lat_w + self.lat_b
        latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), np.float32(1e-6))
        fg = (h @ self.fg_w + self.fg_b)[:, 0].astype(np.float32)
        return latent.astype(np.float32), fg


class EspV4Decoder:
    """Streaming monotonic character-embedding decoder (identical to `_decode_esp_v4_monotonic_njit`)."""

    def __init__(
        self,
        packet: dict,
        threshold: float,
        refractory_frames: int = 40,
        skip_penalty: float = 0.25,
    ):
        self.q = packet["q_s8"].astype(np.int32).T
        self.sal = [float(x) for x in np.asarray(packet["sal"], dtype=np.float32)]
        self.length = int(packet["L"])
        self.fg_weight = float(packet["fg_veto_scale"])
        self.max_win = max(45, min(115, int(round(self.length * 6.5)) + 25))
        self.threshold = float(threshold)
        self.refractory = int(refractory_frames)
        self.skip = float(skip_penalty)
        self.reset()

    def reset(self) -> None:
        self.val = [-1e9] * self.length
        self.start = [0] * self.length
        self.best = [-1e9] * self.length
        self.cooldown = 0
        self.fg_ema = 0.0
        self.t = 0

    def push(self, h_s8: np.ndarray, fg_logit: np.ndarray) -> list[tuple[int, int, float]]:
        sim = (h_s8.astype(np.int32) @ self.q).astype(np.float32) * np.float32(1.0 / (127.0 * 127.0))
        events: list[tuple[int, int, float]] = []
        L, sal, skip, win = self.length, self.sal, self.skip, self.max_win
        for row, fg in zip(sim.tolist(), np.asarray(fg_logit, dtype=np.float32).tolist()):
            t = self.t
            self.t += 1
            self.fg_ema = 0.92 * self.fg_ema + 0.08 * fg
            e = self.fg_ema
            fg_logsig = -math.log1p(math.exp(-e)) if e >= 0.0 else e - math.log1p(math.exp(e))
            val, start, best = self.val, self.start, self.best
            nval, nstart, nbest = [0.0] * L, [0] * L, [0.0] * L
            s0, w0 = row[0], sal[0]
            fresh0 = w0 * s0
            if val[0] > -5e8 and t - start[0] <= win:
                nb0 = s0 if s0 > best[0] else best[0]
                if w0 * nb0 >= fresh0:
                    nval[0], nstart[0], nbest[0] = w0 * nb0, start[0], nb0
                else:
                    nval[0], nstart[0], nbest[0] = fresh0, t, s0
            else:
                nval[0], nstart[0], nbest[0] = fresh0, t, s0
            for l in range(1, L):
                sl, wl = row[l], sal[l]
                bv, bs, bb = -1e9, t, sl
                if val[l] > -5e8 and t - start[l] <= win:
                    if sl > best[l]:
                        cv, cb = val[l] + wl * (sl - best[l]), sl
                    else:
                        cv, cb = val[l], best[l]
                    if cv > bv:
                        bv, bs, bb = cv, start[l], cb
                if val[l - 1] > -5e8 and t - start[l - 1] <= win:
                    cv = val[l - 1] + wl * sl
                    if cv > bv:
                        bv, bs, bb = cv, start[l - 1], sl
                if l >= 2 and val[l - 2] > -5e8 and t - start[l - 2] <= win:
                    cv = val[l - 2] + wl * sl - sal[l - 1] * skip
                    if cv > bv:
                        bv, bs, bb = cv, start[l - 2], sl
                if l == 1:
                    cv = wl * sl - sal[0] * skip
                    if cv > bv:
                        bv, bs, bb = cv, t, sl
                nval[l], nstart[l], nbest[l] = bv, bs, bb
            self.val, self.start, self.best = nval, nstart, nbest
            if self.cooldown > 0:
                self.cooldown -= 1
                continue
            end_sc, end_st = nval[L - 1], nstart[L - 1]
            if L >= 3:
                alt = nval[L - 2] - sal[L - 1] * skip
                if alt > end_sc:
                    end_sc, end_st = alt, nstart[L - 2]
            final = end_sc + self.fg_weight * fg_logsig
            if final >= self.threshold and t - end_st >= max(4, L // 2):
                events.append((t, end_st, final))
                self.cooldown = self.refractory
        return events


@dataclass
class _V4PendingCandidate:
    target: object  # EnrolledPhrase
    end_frame: int
    start_frame: int
    s1_score: float
    rms_dbfs: float


class HarkV4Stream:
    """Stateful streaming session for Hark-v4 (NumPy Stage-1 + cached Whisper-Base Stage-2)."""

    def __init__(
        self,
        engine,
        targets: Sequence,
        cooldown_seconds: float = 1.2,
        post_frames: int = V4_POST_FRAMES,
        on_near_miss: Callable[[dict], None] | None = None,
    ):
        if not targets:
            raise ValueError("At least one EnrolledPhrase target is required")
        self.engine = engine
        self.targets = list(targets)
        self.cooldown_frames = max(1, int(round(cooldown_seconds / 0.02)))
        self.post_frames = max(4, int(post_frames))
        self.on_near_miss = on_near_miss
        self.reset()

    def reset(self) -> None:
        self.np_stream = NumpyEspV4Stream(self.engine.v4_front, self.engine.stage1)
        self.decoders: dict[str, EspV4Decoder] = {
            t.name: EspV4Decoder(t.hkwp4_unpacked, threshold=t.s1_threshold)
            for t in self.targets
        }
        self.s1_buffer = np.zeros(0, dtype=np.float32)
        self.audio_ring = np.zeros(0, dtype=np.float32)
        self.audio_base = 0
        self.max_audio_samples = max(RATE * 6, 3 * V4_WINDOW_SAMPLES)
        self.global_frame = 0
        self.pending: list[_V4PendingCandidate] = []
        self.last_emitted_frame: dict[str, int] = {t.name: -100000 for t in self.targets}

    def push_pcm16(self, pcm_bytes: bytes) -> list[dict]:
        if not pcm_bytes:
            return []
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        return self.push(samples)

    def push(self, samples: np.ndarray) -> list[dict]:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
        rms_dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 1)

        self.audio_ring = np.concatenate((self.audio_ring, x))
        self.s1_buffer = np.concatenate((self.s1_buffer, x))

        win, hop = self.np_stream.win, self.np_stream.hop
        if len(self.s1_buffer) >= win:
            count = 1 + (len(self.s1_buffer) - win) // hop
            chunk = self.s1_buffer[: (count - 1) * hop + win]
            self.s1_buffer = self.s1_buffer[count * hop :].copy()
            latent, fg = self.np_stream.encode(self.np_stream.features(chunk))
            h_s8 = quantize_unit_to_int8_np(latent)
            for target in self.targets:
                events = self.decoders[target.name].push(h_s8, fg)
                for end_f, start_f, score in events:
                    self.pending.append(
                        _V4PendingCandidate(
                            target=target,
                            end_frame=end_f,
                            start_frame=start_f,
                            s1_score=float(score),
                            rms_dbfs=rms_dbfs,
                        )
                    )
            self.global_frame += count

        return self._evaluate_ready(force=False)

    def flush(self) -> list[dict]:
        return self._evaluate_ready(force=True)

    @torch.inference_mode()
    def _evaluate_ready(self, force: bool = False) -> list[dict]:
        if not self.pending:
            self._trim_audio()
            return []

        audio_end = self.audio_base + len(self.audio_ring)
        remaining: list[_V4PendingCandidate] = []
        ready_cands: list[tuple[_V4PendingCandidate, int]] = []
        for cand in self.pending:
            stop = (cand.end_frame + self.post_frames) * V4_FRAME_SAMPLES
            ready = force or audio_end >= stop
            if not ready:
                remaining.append(cand)
                continue
            expired = (stop - V4_WINDOW_SAMPLES < self.audio_base) and self.audio_base > 0
            if expired or (cand.end_frame - self.last_emitted_frame[cand.target.name] <= self.cooldown_frames):
                continue
            ready_cands.append((cand, min(stop, audio_end)))
        self.pending = remaining

        if not ready_cands:
            self._trim_audio()
            return []

        detections: list[dict] = []
        v_threads = int(getattr(self.engine, "verifier_threads", 2))
        prev_threads = torch.get_num_threads()
        if v_threads != prev_threads:
            torch.set_num_threads(v_threads)
        try:
            for cand, stop in ready_cands:
                start_rel = max(0, stop - V4_WINDOW_SAMPLES - self.audio_base)
                end_rel = max(start_rel, stop - self.audio_base)
                window = self.audio_ring[start_rel:end_rel]
                if len(window) < V4_WINDOW_SAMPLES:
                    window = np.pad(window, (V4_WINDOW_SAMPLES - len(window), 0))
                elif len(window) > V4_WINDOW_SAMPLES:
                    window = window[-V4_WINDOW_SAMPLES:]
                s2_logit = float(
                    self.engine.verifier.score_snippets_for_phrase(
                        window[None], cand.target.phrase, device=self.engine.device
                    )[0]
                )
                vw = cand.target.v_weight
                combined = (1.0 - vw) * cand.s1_score + vw * s2_logit
                info = {
                    "name": cand.target.name,
                    "phrase": cand.target.phrase,
                    "language": cand.target.language,
                    "time": round(0.025 + cand.end_frame * 0.02, 3),
                    "start": round(cand.start_frame * 0.02, 3),
                    "s1_score": round(cand.s1_score, 3),
                    "s2_logit": round(s2_logit, 3),
                    "combined_score": round(combined, 3),
                    "threshold": cand.target.combined_threshold,
                    "rms_dbfs": cand.rms_dbfs,
                }
                if combined >= cand.target.combined_threshold:
                    self.last_emitted_frame[cand.target.name] = cand.end_frame
                    detections.append(info)
                elif self.on_near_miss is not None:
                    self.on_near_miss(info)
        finally:
            if torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)

        self._trim_audio()
        return detections

    def _trim_audio(self) -> None:
        if len(self.audio_ring) > self.max_audio_samples:
            trim = len(self.audio_ring) - self.max_audio_samples
            self.audio_ring = self.audio_ring[trim:].copy()
            self.audio_base += trim


def compile_v4_phrase(
    esp_model: HarkEspV4Encoder,
    compiler: EspV4QueryCompiler,
    phrase: str,
) -> tuple[bytes, dict]:
    """Compile any UTF-8 wake phrase to a compact HKWPv4 packet + unpacked dict."""
    raw_pkt = compile_hkwp4_packet(esp_model, compiler, phrase)
    return raw_pkt, unpack_hkwp4_packet(raw_pkt)
