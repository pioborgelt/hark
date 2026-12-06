"""Zero-PyTorch Pure-ONNX INT8 + Pure-NumPy Production Runtime for Hark v0.5 (`hark/v5_runtime.py`).

CRITICAL GUARANTEE:
  This module NEVER imports `torch`. Production Home Assistant / Raspberry Pi 4 & 5 / Docker deployments
  require ONLY `numpy` and `onnxruntime` (~128 MB RSS vs ~490 MB PyTorch, ~26 MB model vs ~96 MB + 1.4 GB torch).

Components:
1. `whisper_logmel80_v5_np`: Exact Pure-NumPy mirror of `WhisperLogMel80v5` (0.32s local-RMS-envelope AGC).
2. `NumpyEspV5Stream`: Exact Pure-NumPy streaming `CausalLogMelNorm48` + folded INT8 `HarkEspV5Encoder`
   loaded straight from a compact `HKEV5I8` binary (`~543 KB` h208 or `~263 KB` h144).
3. `EspV5Decoder`: Bit-exact streaming monotonic Viterbi decoder with:
   - Background-contrastive `null_s8` subtraction
   - Zero-Shot `HKWPv5` Background Z-Calibration (`(score - cal_offset) / cal_scale`)
   - Peak-Hold (`hold_frames=4`, 80 ms) + stronger-peak re-trigger (eliminates lookahead cliff!)
4. `OnnxEspV5Compiler`: Compiles any UTF-8 wake phrase into an `HKWPv5` packet (and calibrates Z-score
   against the bundled precomputed background bank in < 10 ms, zero PyTorch!).
5. `OnnxV5Stage2Verifier`: Memoized `s2_text_enc.onnx` + `s2_audio_verify_int8.onnx` (`25.8 MB` INT8,
   `14.9 ms` @2t, `0.00 pp` drift).
6. `HarkV5Engine` & `HarkV5Stream`: Drop-in streaming engine (`post_frames=4` = 80 ms default lookahead).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import time
import unicodedata
from typing import Callable, Sequence

import numpy as np

from .phrases import slugify_phrase

try:
    import onnxruntime as ort
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("hark.v5_runtime requires `onnxruntime` (`pip install onnxruntime`)") from exc

RATE = 16000
V5_WINDOW_SAMPLES = 32000  # 2.0 s @ 16 kHz
V5_FRAME_SAMPLES = 320     # 20 ms @ 16 kHz (50 Hz)
V5_DEFAULT_POST_FRAMES = 4  # 80 ms post-trigger lookahead (paired with 80 ms Stage-1 Peak-Hold -> ~160 ms total!)

BOS_ID = 256
EOS_ID = 257
ESP5_BIN_MAGIC = b"HKEV5I8\x00"
HKWP5_MAGIC = b"HKWPv5\x00\x00"

# Global operating points (one setting for every phrase), calibrated 2026-12-06 on all 2,293 real
# WWB keyword clips (6 words, DEMAND noise at 10 dB SNR) against 2 h of LibriSpeech + DEMAND
# with 10 enrolled phrases (mean false alarms per phrase-hour):
#   strict    89.4 % hits @ 0.05 FA/h   (previous preset: 77.9 % @ 0.05)
#   balanced  92.2 % hits @ 0.15 FA/h   (previous preset: 85.0 % @ 0.15)
#   sensitive 95.3 % hits @ 0.50 FA/h   (previous preset: 89.7 % @ 0.25)
# A low Stage-1 gate (-0.6) lets Stage 2 decide; on ESP32 split mode this means more (cheap)
# Wi-Fi bursts that Stage 2 rejects silently.
V5_SENSITIVITY_PRESETS: dict[str, dict[str, float]] = {
    "strict": {
        "s1_threshold": -0.60,
        "v_weight": 0.90,
        "combined_threshold": 2.50,
        "short_phrase_bonus": 0.20,
    },
    "balanced": {
        "s1_threshold": -0.60,
        "v_weight": 0.50,
        "combined_threshold": 1.50,
        "short_phrase_bonus": 0.15,
    },
    "sensitive": {
        "s1_threshold": -0.60,
        "v_weight": 0.50,
        "combined_threshold": 0.75,
        "short_phrase_bonus": 0.10,
    },
}


def resolve_v5_sensitivity(
    sensitivity: str | float = "balanced",
    threshold_override: float | None = None,
) -> dict[str, float]:
    if isinstance(sensitivity, str) and sensitivity in V5_SENSITIVITY_PRESETS:
        cfg = dict(V5_SENSITIVITY_PRESETS[sensitivity])
    else:
        # 0.0 = strict, 0.5 = balanced, 1.0 = sensitive; piecewise linear in between
        val = max(0.0, min(1.0, float(sensitivity)))
        lo, hi, t = ("strict", "balanced", val / 0.5) if val <= 0.5 else ("balanced", "sensitive", (val - 0.5) / 0.5)
        a, b = V5_SENSITIVITY_PRESETS[lo], V5_SENSITIVITY_PRESETS[hi]
        cfg = {k: a[k] + (b[k] - a[k]) * t for k in a}
    if threshold_override is not None:
        cfg["combined_threshold"] = float(threshold_override)
        cfg["short_phrase_bonus"] = 0.0
    return cfg


def normalize_utf8_phrase(phrase: str) -> str:
    s = unicodedata.normalize("NFKC", phrase).lower().strip()
    out = []
    for ch in s:
        if ch.isalnum() or ch in (" ", "-", "'"):
            out.append(" " if ch == "-" else ch)
        elif ch.isspace():
            out.append(" ")
    return " ".join("".join(out).split())


def encode_utf8_bytes_np(phrase: str, max_bytes: int = 64) -> list[int]:
    raw = list(normalize_utf8_phrase(phrase).encode("utf-8"))[: max_bytes - 2]
    return [BOS_ID] + raw + [EOS_ID]


_CONSONANTS = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiouyäöüå"
_CLOSE_CONS = {
    "p": "btdk", "b": "pdgv", "t": "dkps", "d": "tbgn", "k": "gptc", "g": "kdbv",
    "m": "nblp", "n": "mldr", "s": "ztxf", "z": "svdj", "f": "vpst", "v": "fbwz",
    "r": "lnst", "l": "rnmt", "c": "tsgm", "h": "mfkg", "j": "gzvb", "w": "bmtf",
}
_VOWEL_SWAPS = {
    "a": "ou", "e": "io", "i": "ae", "o": "au", "u": "oi",
    "y": "ao", "ä": "ou", "ö": "ae", "ü": "ao", "å": "ei",
}


def generate_char_foils_np(phrase: str, max_foils: int = 8) -> list[str]:
    """Exact zero-dependency mirror of `hark.v4_whisper_verifier.generate_char_foils`."""
    norm = normalize_utf8_phrase(phrase)
    if not norm:
        return ["x"] * max_foils
    foils: list[str] = []
    seen = {norm}

    def _add(cand: str):
        c = normalize_utf8_phrase(cand)
        if len(c) >= 2 and c not in seen and len(foils) < max_foils:
            seen.add(c)
            foils.append(c)

    words = norm.split()
    chars = list(norm)

    if len(words) >= 2:
        _add(" ".join(reversed(words)))
        _add(words[-1])
        _add(words[0])
        if len(words) >= 3:
            _add(" ".join(words[1:]))
            _add(" ".join(words[:-1]))

    for wi, w in enumerate(words):
        if len(w) >= 3:
            c0 = w[0]
            repl = _CLOSE_CONS.get(c0, "mkst")[0] if c0 in _CONSONANTS else "t"
            w2 = repl + w[1:]
            _add(" ".join(words[:wi] + [w2] + words[wi + 1 :]))

    cons_pos = [i for i, ch in enumerate(chars) if ch in _CONSONANTS and 0 < i < len(chars) - 1]
    if cons_pos:
        for idx in (cons_pos[len(cons_pos) // 2], cons_pos[0], cons_pos[-1]):
            ch = chars[idx]
            alts = _CLOSE_CONS.get(ch, "tnsr")
            for alt in alts[:2]:
                if alt != ch:
                    _add("".join(chars[:idx] + [alt] + chars[idx + 1 :]))
                    break

    for suf in ("s", "n", "er", "t"):
        if not norm.endswith(suf):
            _add(norm + suf)
            break

    if len(chars) >= 5:
        mid = len(chars) // 2
        if chars[mid] != " ":
            _add("".join(chars[:mid] + chars[mid + 1 :]))

    if len(norm) >= 6:
        _add(norm[:-2])
        _add(norm[2:])

    vow_pos = [i for i, ch in enumerate(chars) if ch in _VOWELS]
    if vow_pos:
        idx = vow_pos[len(vow_pos) // 2]
        alt = _VOWEL_SWAPS.get(chars[idx], "a")[0]
        _add("".join(chars[:idx] + [alt] + chars[idx + 1 :]))

    for i in range(len(chars) - 1):
        if len(foils) >= max_foils:
            break
        if chars[i] != chars[i + 1] and chars[i] != " " and chars[i + 1] != " ":
            sw = list(chars)
            sw[i], sw[i + 1] = sw[i + 1], sw[i]
            _add("".join(sw))
    for pad_c in ("k", "m", "t", "s", "p", "r", "n", "l"):
        if len(foils) >= max_foils:
            break
        _add(pad_c + norm[1:] if len(norm) > 2 else norm + pad_c)
    while len(foils) < max_foils:
        foils.append(foils[-1] if foils else "xx")
    return foils[:max_foils]


def slaney_mel_filterbank_np(n_fft: int = 400, n_mels: int = 80, sr: int = RATE) -> np.ndarray:
    """Exact Pure-NumPy Slaney-scaled mel filterbank matching Whisper / `hark.v4_whisper_verifier`."""
    f_min, f_max = 0.0, sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(hz: float) -> float:
        return min_log_mel + math.log(hz / min_log_hz) / logstep if hz >= min_log_hz else hz / f_sp

    def _mel_to_hz(m: np.ndarray) -> np.ndarray:
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    mels = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    hz = _mel_to_hz(mels)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fb = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - fl) / max(fc - fl, 1e-12)
        down = (fr - freqs) / max(fr - fc, 1e-12)
        enorm = 2.0 / max(fr - fl, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(up, down)) * enorm
    return fb.astype(np.float32)


def _hann_periodic_np(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)).astype(np.float32)


def whisper_logmel80_v5_np(
    audio: np.ndarray,
    window: np.ndarray,
    mel_fb: np.ndarray,
    local_agc: bool = True,
) -> np.ndarray:
    """Exact Pure-NumPy mirror of `WhisperLogMel80v5` (`local_agc=True` 0.32s local-RMS envelope AGC)."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    B, N = x.shape

    if local_agc:
        k = min(5120, max(320, N))
        p_l = k // 2
        p_r = k - 1 - p_l
        pad_mode = "reflect" if N > max(p_l, p_r) else "edge"
        sq = np.pad(x * x, ((0, 0), (p_l, p_r)), mode=pad_mode)
        # Fast O(N) sliding window mean via cumulative sum, strided every 320 samples (exact match to F.avg_pool1d!)
        cs = np.concatenate([np.zeros((B, 1), dtype=np.float64), np.cumsum(sq, axis=1, dtype=np.float64)], axis=1)
        starts = np.arange(0, sq.shape[1] - k + 1, 320)
        env_rms = np.sqrt(((cs[:, starts + k] - cs[:, starts]) / float(k)).astype(np.float32) + np.float32(1e-10))
        gain_low = np.minimum(np.float32(0.10) / np.maximum(env_rms, np.float32(3.5e-4)), np.float32(64.0))
        # Exact match to torch.nn.functional.interpolate(mode='linear', align_corners=False)
        M = gain_low.shape[1]
        if M == 1:
            gain_full = np.repeat(gain_low, N, axis=1)
        else:
            src_x = np.arange(M, dtype=np.float64)
            dst_x = np.clip((np.arange(N, dtype=np.float64) + 0.5) * (M / float(N)) - 0.5, 0.0, M - 1.0)
            gain_full = np.empty((B, N), dtype=np.float32)
            for bi in range(B):
                gain_full[bi] = np.interp(dst_x, src_x, gain_low[bi]).astype(np.float32)
        x = np.clip(x * gain_full, -1.0, 1.0)
    else:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-10))
        scale = np.minimum(np.float32(0.10) / np.maximum(rms, np.float32(1e-3)), np.float32(25.0))
        x = np.clip(x * scale, -1.0, 1.0)

    # Whisper centered STFT (n_fft=400, hop=160, reflect pad 200)
    padded = np.pad(x, ((0, 0), (200, 200)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400, axis=-1)[:, ::160, :][:, :-1, :]
    spec = np.fft.rfft(frames * window[None, None, :], n=400, axis=-1)
    mag2 = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)
    mel = mag2 @ mel_fb  # (B, T, 80)
    log_m = np.log10(np.maximum(mel, np.float32(1e-10)))
    mx = log_m.max(axis=(1, 2), keepdims=True)
    log_m = np.maximum(log_m, mx - np.float32(8.0))
    log_m = (log_m + np.float32(4.0)) / np.float32(4.0)
    return np.ascontiguousarray(log_m.transpose(0, 2, 1), dtype=np.float32)  # (B, 80, T)


def quantize_unit_to_int8_np(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    unit = vec / np.maximum(norm, np.float32(1e-6))
    return np.clip(np.rint(unit * np.float32(127.0)), -127, 127).astype(np.int8)


def pack_hkwp5_packet(pkt: dict) -> bytes:
    q_s8 = np.ascontiguousarray(pkt["q_s8"], dtype=np.int8)
    null_s8 = np.ascontiguousarray(pkt["null_s8"], dtype=np.int8)
    sal = np.ascontiguousarray(pkt["sal"], dtype=np.float32)
    L, lat_dim = int(q_s8.shape[0]), int(q_s8.shape[1])
    hdr = struct.pack(
        "<8sHHHHffff",
        HKWP5_MAGIC,
        int(pkt.get("version", 50)),
        L,
        lat_dim,
        int(pkt.get("hold_frames", 4)),
        float(pkt["fg_veto_scale"]),
        float(pkt.get("null_weight", 0.0)),
        float(pkt.get("cal_offset", 0.0)),
        float(pkt.get("cal_scale", 1.0)),
    )
    return hdr + null_s8.tobytes() + sal.tobytes() + q_s8.tobytes()


def unpack_hkwp5_packet(blob: bytes) -> dict:
    hdr_sz = struct.calcsize("<8sHHHHffff")
    magic, ver, L, lat_dim, hold_frames, fg_w, null_w, cal_off, cal_sc = struct.unpack("<8sHHHHffff", blob[:hdr_sz])
    if magic != HKWP5_MAGIC:
        raise ValueError(f"Invalid HKWPv5 magic: {magic!r}")
    pos = hdr_sz
    null_s8 = np.frombuffer(blob, dtype=np.int8, count=lat_dim, offset=pos).copy()
    pos += lat_dim
    sal = np.frombuffer(blob, dtype=np.float32, count=L, offset=pos).copy()
    pos += L * 4
    q_s8 = np.frombuffer(blob, dtype=np.int8, count=L * lat_dim, offset=pos).reshape(L, lat_dim).copy()
    return {
        "version": int(ver),
        "L": int(L),
        "lat_dim": int(lat_dim),
        "hold_frames": int(hold_frames),
        "fg_veto_scale": float(fg_w),
        "null_weight": float(null_w),
        "cal_offset": float(cal_off),
        "cal_scale": float(cal_sc),
        "null_s8": null_s8,
        "sal": sal,
        "q_s8": q_s8,
    }


def load_esp_v5_bin(bin_path: str | Path) -> dict:
    """Parse an `HKEV5I8` folded INT8 ESP32-S3 binary into pure-NumPy dequantized weights + metadata."""
    raw = Path(bin_path).read_bytes()
    hdr_fmt = "<8sHHHHHff"
    hdr_sz = struct.calcsize(hdr_fmt)
    magic, ver, bins, hidden, lat_dim, n_layers, fg_veto, null_weight = struct.unpack(hdr_fmt, raw[:hdr_sz])
    if magic != ESP5_BIN_MAGIC:
        raise ValueError(f"Invalid HKEV5I8 magic in {bin_path}: {magic!r}")
    pos = hdr_sz
    null_s8 = np.frombuffer(raw, dtype=np.int8, count=lat_dim, offset=pos).copy()
    pos += lat_dim
    while pos % 4 != 0:
        pos += 1

    layers = []
    lhdr_fmt = "<HHHHHH"
    lhdr_sz = struct.calcsize(lhdr_fmt)
    for _ in range(n_layers):
        c_out, c_in, k_sz, groups, dil, k_chk = struct.unpack(lhdr_fmt, raw[pos : pos + lhdr_sz])
        pos += lhdr_sz
        n_w = c_out * c_in * k_sz
        w_i8 = np.frombuffer(raw, dtype=np.int8, count=n_w, offset=pos).reshape(c_out, c_in, k_sz).copy()
        pos += n_w
        while pos % 4 != 0:
            pos += 1
        scales = np.frombuffer(raw, dtype=np.float32, count=c_out, offset=pos).copy()
        pos += c_out * 4
        bias = np.frombuffer(raw, dtype=np.float32, count=c_out, offset=pos).copy()
        pos += c_out * 4
        w_fp = w_i8.astype(np.float32) * scales[:, None, None]
        layers.append({
            "weight": w_fp,
            "bias": bias,
            "groups": int(groups),
            "dilation": int(dil),
            "kernel_size": int(k_chk),
        })
    return {
        "version": int(ver),
        "bins": int(bins),
        "hidden": int(hidden),
        "lat_dim": int(lat_dim),
        "fg_veto_scale": float(fg_veto),
        "null_weight": float(null_weight),
        "null_s8": null_s8,
        "layers": layers,
    }


def _esp48_mel_filterbank_np(n_fft: int = 512, n_mels: int = 48, sr: int = RATE, fmin: float = 50.0, fmax: float = 7600.0) -> np.ndarray:
    """Exact Pure-NumPy mirror of `CausalLogMelNorm48` continuous mel filterbank (`hark.esp_v4_model`)."""
    hz = 700.0 * (
        10.0 ** np.linspace(math.log10(1.0 + fmin / 700.0), math.log10(1.0 + fmax / 700.0), n_mels + 2, dtype=np.float64)
        - 1.0
    )
    freq = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fb = np.maximum(
        0.0,
        np.minimum(
            (freq[None, :] - hz[:-2, None]) / np.maximum(hz[1:-1, None] - hz[:-2, None], 1e-6),
            (hz[2:, None] - freq[None, :]) / np.maximum(hz[2:, None] - hz[1:-1, None], 1e-6),
        ),
    )
    return fb.astype(np.float32)


class NumpyEspV5Stream:
    """Zero-PyTorch Pure-NumPy streaming `CausalLogMelNorm48` + Folded INT8 `HarkEspV5Encoder`."""

    def __init__(self, esp_bin: dict):
        self.bins = int(esp_bin["bins"])
        self.hidden = int(esp_bin["hidden"])
        self.lat_dim = int(esp_bin["lat_dim"])
        self.fg_veto_scale = float(esp_bin["fg_veto_scale"])
        self.null_weight = float(esp_bin["null_weight"])
        self.null_s8 = esp_bin["null_s8"]

        self.win = 400
        self.hop = 320
        self.n_fft = 512
        self.alpha = np.float32(0.05)
        self.target_rms = np.float32(0.10)
        self.rms_floor = np.float32(1e-4)
        self.max_gain = np.float32(64.0)
        self.window = _hann_periodic_np(self.win)
        self.fb_t = _esp48_mel_filterbank_np(self.n_fft, self.bins, RATE).T.copy()

        layers = esp_bin["layers"]
        stem = layers[0]
        sw = stem["weight"]  # (C_out, C_in, K)
        self.stem_ctx = int(sw.shape[2] - 1)
        self.stem_w = sw.transpose(1, 2, 0).reshape(-1, sw.shape[0]).copy()
        self.stem_b = stem["bias"].copy()

        # Blocks are pairs `(dw, pw)` between stem (0) and heads (-2, -1)
        self.blocks = []
        for idx in range(1, len(layers) - 2, 2):
            dw_l, pw_l = layers[idx], layers[idx + 1]
            dw = dw_l["weight"][:, 0, :]  # (C, K)
            dil = int(dw_l["dilation"])
            ctx = int((dw.shape[1] - 1) * dil)
            self.blocks.append((
                dil,
                ctx,
                dw.T.copy(),
                dw_l["bias"].copy(),
                pw_l["weight"][:, :, 0].T.copy(),
                pw_l["bias"].copy(),
            ))

        self.lat_w = layers[-2]["weight"][:, :, 0].T.copy()
        self.lat_b = layers[-2]["bias"].copy()
        self.fg_w = layers[-1]["weight"][:, :, 0].T.copy()
        self.fg_b = layers[-1]["bias"].copy()
        self.reset()

    def reset(self) -> None:
        self.agc: np.float32 | None = None
        self.stem_hist = np.zeros((self.stem_ctx, self.bins), dtype=np.float32)
        self.hists = [np.zeros((ctx, dw.shape[1]), dtype=np.float32) for _, ctx, dw, _, _, _ in self.blocks]

    def features(self, chunk: np.ndarray) -> np.ndarray:
        frames = np.lib.stride_tricks.sliding_window_view(chunk, self.win)[:: self.hop]
        rms = np.sqrt(np.square(frames).mean(axis=1, dtype=np.float32) + np.float32(1e-12))
        r = np.float32(max(float(rms[:12].mean()), float(self.rms_floor))) if self.agc is None else self.agc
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


class EspV5Decoder:
    """Bit-exact streaming monotonic Viterbi decoder with null contrast, Z-calibration & Peak-Hold."""

    def __init__(
        self,
        packet: dict,
        threshold: float = 0.0,
        use_calibration: bool = True,
        refractory_frames: int = 40,
        skip_penalty: float = 0.25,
        hold_frames: int | None = None,
    ):
        self.q = packet["q_s8"].astype(np.int32).T
        self.sal = [float(x) for x in np.asarray(packet["sal"], dtype=np.float32)]
        self.length = int(packet["L"])
        self.fg_weight = float(packet["fg_veto_scale"])
        self.null_weight = float(packet.get("null_weight", 0.0))
        self.null_s8 = packet.get("null_s8")
        self.null_i32 = self.null_s8.astype(np.int32) if self.null_s8 is not None else None
        self.cal_offset = float(packet.get("cal_offset", 0.0))
        self.cal_scale = max(float(packet.get("cal_scale", 1.0)), 1e-4)
        self.use_calibration = bool(use_calibration)
        self.max_win = max(40, min(110, int(round(self.length * 6.5)) + 22))
        self.min_dur = max(4, self.length // 2)
        self.threshold = float(threshold)
        self.refractory = int(refractory_frames)
        self.skip = float(skip_penalty)
        self.hold_frames = int(hold_frames if hold_frames is not None else packet.get("hold_frames", 4))
        self.retrigger_margin = 0.40 if self.use_calibration else 0.08
        self.reset()

    def reset(self) -> None:
        self.ring_size = 15  # gap_frames = 14 (280 ms per char transition) + current frame
        self.ring = [[-1e9] * self.ring_size for _ in range(self.length)]
        self.ring_st = [[0] * self.ring_size for _ in range(self.length)]
        self.fg_ema = 0.0
        self.t = 0
        # Peak-Hold + stronger-peak re-trigger state
        self.cooldown = 0
        self.last_fire_score = -1e9
        self.holding = False
        self.hold_left = 0
        self.peak_t = 0
        self.peak_start = 0
        self.peak_score = -1e9

    def score_trace(self, h_s8: np.ndarray, fg_logit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Advance Streaming Gap-Viterbi DP across `(T, 128)` INT8 frames and return `(scores, starts)`."""
        inv_q2 = np.float32(1.0 / (127.0 * 127.0))
        h_i32 = h_s8.astype(np.int32)
        sim = (h_i32 @ self.q).astype(np.float32) * inv_q2
        if self.null_weight > 0.0 and self.null_i32 is not None:
            null_sim = (h_i32 @ self.null_i32).astype(np.float32) * inv_q2
            sim = sim - np.float32(self.null_weight) * null_sim[:, None]

        T = sim.shape[0]
        scores = np.full(T, -1e9, dtype=np.float32)
        starts = np.zeros(T, dtype=np.int32)
        L, sal, skip, G = self.length, self.sal, self.skip, self.ring_size
        ring, ring_st = self.ring, self.ring_st

        for i, (row, fg) in enumerate(zip(sim.tolist(), np.asarray(fg_logit, dtype=np.float32).tolist())):
            t = self.t
            self.t += 1
            self.fg_ema = 0.92 * self.fg_ema + 0.08 * fg
            e = self.fg_ema
            fg_logsig = -math.log1p(math.exp(-e)) if e >= 0.0 else e - math.log1p(math.exp(e))
            pos = t % G

            ring[0][pos] = sal[0] * row[0]
            ring_st[0][pos] = t

            for l in range(1, L):
                sl, wl = row[l], sal[l]
                prev_r = ring[l - 1]
                prev_s = ring_st[l - 1]
                bv = -1e9
                bs = t
                for k in range(G):
                    v = prev_r[k]
                    if v > bv:
                        bv = v
                        bs = prev_s[k]
                best_val = (bv + wl * sl) if bv > -5e8 else -1e9
                best_st = bs

                if l >= 2:
                    prev2_r = ring[l - 2]
                    prev2_s = ring_st[l - 2]
                    bv2 = -1e9
                    bs2 = t
                    for k in range(G):
                        v = prev2_r[k]
                        if v > bv2:
                            bv2 = v
                            bs2 = prev2_s[k]
                    if bv2 > -5e8:
                        cand2 = bv2 + wl * sl - sal[l - 1] * skip
                        if cand2 > best_val:
                            best_val = cand2
                            best_st = bs2
                elif l == 1:
                    cand1 = wl * sl - sal[0] * skip
                    if cand1 > best_val:
                        best_val = cand1
                        best_st = t

                ring[l][pos] = best_val
                ring_st[l][pos] = best_st

            end_sc, end_st = ring[L - 1][pos], ring_st[L - 1][pos]
            if L >= 3:
                alt = ring[L - 2][pos] - sal[L - 1] * skip
                if alt > end_sc:
                    end_sc, end_st = alt, ring_st[L - 2][pos]
            if end_sc > -5e8 and (t - end_st) >= self.min_dur:
                raw_sc = end_sc + self.fg_weight * fg_logsig
                scores[i] = (raw_sc - self.cal_offset) / self.cal_scale if self.use_calibration else raw_sc
                starts[i] = end_st
        return scores, starts

    def push(self, h_s8: np.ndarray, fg_logit: np.ndarray) -> list[tuple[int, int, float]]:
        t0 = self.t
        scores, starts = self.score_trace(h_s8, fg_logit)
        events: list[tuple[int, int, float]] = []
        for idx in range(len(scores)):
            t = t0 + idx
            sc = float(scores[idx])
            st = int(starts[idx])
            if self.holding:
                if sc > self.peak_score:
                    self.peak_score = sc
                    self.peak_t = t
                    self.peak_start = st
                    self.hold_left = self.hold_frames
                else:
                    self.hold_left -= 1
                if self.hold_left <= 0:
                    events.append((self.peak_t, self.peak_start, self.peak_score))
                    self.last_fire_score = self.peak_score
                    self.cooldown = self.refractory
                    self.holding = False
                continue

            if self.cooldown > 0:
                self.cooldown -= 1
                if sc >= self.threshold and sc >= self.last_fire_score + self.retrigger_margin:
                    self.holding = True
                    self.hold_left = self.hold_frames
                    self.peak_score = sc
                    self.peak_t = t
                    self.peak_start = st
                continue

            if sc >= self.threshold:
                if self.hold_frames <= 0:
                    events.append((t, st, sc))
                    self.last_fire_score = sc
                    self.cooldown = self.refractory
                else:
                    self.holding = True
                    self.hold_left = self.hold_frames
                    self.peak_score = sc
                    self.peak_t = t
                    self.peak_start = st
        return events

    def flush(self) -> list[tuple[int, int, float]]:
        if self.holding:
            ev = (self.peak_t, self.peak_start, self.peak_score)
            self.last_fire_score = self.peak_score
            self.cooldown = self.refractory
            self.holding = False
            return [ev]
        return []


class OnnxEspV5Compiler:
    """Zero-PyTorch ONNX Runtime UTF-8 Query Compiler + Zero-Shot Background Z-Calibrator (`HKWPv5`)."""

    def __init__(
        self,
        compiler_onnx_path: str | Path,
        esp_bin: dict,
        bg_bank_npz: str | Path | None = None,
    ):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(compiler_onnx_path), opts, providers=["CPUExecutionProvider"])
        self.esp_bin = esp_bin
        self.bg_bank: tuple[np.ndarray, np.ndarray] | None = None
        if bg_bank_npz is not None and Path(bg_bank_npz).exists():
            z = np.load(bg_bank_npz)
            self.bg_bank = (np.ascontiguousarray(z["h_s8"], dtype=np.int8), np.ascontiguousarray(z["fg"], dtype=np.float32))

    def compile(self, phrase: str) -> tuple[bytes, dict]:
        tok = encode_utf8_bytes_np(phrase)
        ids = np.array([tok], dtype=np.int64)
        lens = np.array([len(tok)], dtype=np.int64)
        q_lat, q_sal = self.sess.run(None, {"token_ids": ids, "lengths": lens})
        # Exact BOS=256 / EOS=257 stripping!
        if len(tok) >= 4 and tok[0] == BOS_ID and tok[-1] == EOS_ID:
            q_use = q_lat[0, 1:-1]
            s_use = q_sal[0, 1:-1]
        else:
            q_use = q_lat[0]
            s_use = q_sal[0]
        s_use = s_use / max(float(s_use.sum()), 1e-6)
        q_s8 = quantize_unit_to_int8_np(q_use)
        pkt = {
            "version": 50,
            "L": int(q_s8.shape[0]),
            "lat_dim": int(self.esp_bin["lat_dim"]),
            "hold_frames": 4,
            "fg_veto_scale": float(self.esp_bin["fg_veto_scale"]),
            "null_weight": float(self.esp_bin["null_weight"]),
            "null_s8": self.esp_bin["null_s8"].copy(),
            "sal": s_use.astype(np.float32),
            "q_s8": q_s8,
            "cal_offset": 0.0,
            "cal_scale": 1.0,
        }
        if self.bg_bank is not None:
            dec = EspV5Decoder(pkt, threshold=0.0, use_calibration=False)
            tr, _ = dec.score_trace(self.bg_bank[0], self.bg_bank[1])
            valid = tr[tr > -1e5]
            if len(valid) >= 100:
                q_anchor = 0.99 if len(valid) >= 15000 else 0.995
                q95 = float(np.quantile(valid, 0.95))
                q_hi = float(np.quantile(valid, q_anchor))
                q995 = float(np.quantile(valid, 0.995))
                pkt["cal_offset"] = q_hi
                pkt["cal_scale"] = max(q995 - q95, 0.035)
        blob = pack_hkwp5_packet(pkt)
        return blob, pkt


class OnnxV5Stage2Verifier:
    """Zero-PyTorch Pure-ONNX Dynamic INT8 Stage-2 Verifier (`~25.8 MB`, `~14.9 ms` @2t, `~128 MB` RSS)."""

    def __init__(
        self,
        audio_int8_onnx: str | Path,
        text_enc_onnx: str | Path,
        cohort_size: int = 8,
        local_agc: bool = True,
        threads: int = 2,
    ):
        self.cohort_size = int(cohort_size)
        self.local_agc = bool(local_agc)
        self.window = _hann_periodic_np(400)
        self.mel_fb = slaney_mel_filterbank_np(400, 80, RATE)

        opts_a = ort.SessionOptions()
        opts_a.intra_op_num_threads = max(1, int(threads))
        opts_a.inter_op_num_threads = 1
        opts_a.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.audio_sess = ort.InferenceSession(str(audio_int8_onnx), opts_a, providers=["CPUExecutionProvider"])

        opts_t = ort.SessionOptions()
        opts_t.intra_op_num_threads = 1
        opts_t.inter_op_num_threads = 1
        self.text_sess = ort.InferenceSession(str(text_enc_onnx), opts_t, providers=["CPUExecutionProvider"])
        self._text_cache: dict[str, dict[str, np.ndarray]] = {}

    def _encode_cohort(self, phrase: str) -> dict[str, np.ndarray]:
        key = normalize_utf8_phrase(phrase)
        hit = self._text_cache.get(key)
        if hit is not None:
            return hit
        tgt = encode_utf8_bytes_np(key)
        fls = [encode_utf8_bytes_np(f) for f in generate_char_foils_np(key, max_foils=self.cohort_size)]
        while len(fls) < self.cohort_size:
            fls.append(encode_utf8_bytes_np("ka"))
        Lmax = max(len(tgt), max(len(f) for f in fls))
        ids = np.zeros((self.cohort_size + 1, Lmax), dtype=np.int64)
        lens = np.zeros((self.cohort_size + 1,), dtype=np.int64)
        ids[0, : len(tgt)] = tgt
        lens[0] = len(tgt)
        for ki, fk in enumerate(fls[: self.cohort_size]):
            ids[ki + 1, : len(fk)] = fk
            lens[ki + 1] = len(fk)
        q_ctx, q_lat, q_sal, q_pad = self.text_sess.run(None, {"token_ids": ids, "lengths": lens})
        res = {
            "q_ctx": np.ascontiguousarray(q_ctx, dtype=np.float32),
            "q_lat": np.ascontiguousarray(q_lat, dtype=np.float32),
            "q_sal": np.ascontiguousarray(q_sal, dtype=np.float32),
            "q_pad": np.ascontiguousarray(q_pad, dtype=bool),
        }
        if len(self._text_cache) < 128:
            self._text_cache[key] = res
        return res

    def score_snippets_for_phrase(self, snippets: np.ndarray, phrase: str) -> np.ndarray:
        snips = np.asarray(snippets, dtype=np.float32)
        if snips.ndim == 1:
            snips = snips[None, :]
        if len(snips) == 0:
            return np.zeros((0,), dtype=np.float32)
        q = self._encode_cohort(phrase)
        out = np.empty(len(snips), dtype=np.float32)
        for i in range(len(snips)):
            mel = whisper_logmel80_v5_np(snips[i : i + 1], self.window, self.mel_fb, local_agc=self.local_agc)
            out[i] = float(self.audio_sess.run(None, {"log_mel": mel, **q})[0][0])
        return out


V5_RELEASE_TAG = "v0.5.0-alpha"
V5_GITHUB_REPO = os.environ.get("HARK_MODEL_REPO", "pioborgelt/hark")
V5_HF_REPO = os.environ.get("HARK_HF_REPO", "Pioborgelt/hark")
# Pinned Hugging Face commit for the v0.5 assets (SHA256 pins below also guard integrity).
V5_HF_REVISION = os.environ.get("HARK_HF_REVISION_V5", "adaf1dce6c8bca0382e9da3c68274aacf577788b")
V5_HF_SUBDIR = "v0.5"

# SHA256 pins of every v0.5 release asset (identical to artifacts/hark-v5-release/manifest.json).
V5_ASSET_SHA256: dict[str, str] = {
    "manifest.json": "8c84e975c7f395ff431d8376bf42ed2c135a47442542d957d69ed6e379cfbd14",
    "hark_v5_stage2_audio_int8.onnx": "812ee6609eb680e3239b5b32b54bee26d852b8b4c2ed8e95a4f8e0eb32a6acdd",
    "hark_v5_stage2_text.onnx": "16a7c027135ca86ca9a93113d55d8df57a1f539ce8fc4223fab3edcf2d477d43",
    "hark_esp_v5_h208_int8.bin": "3d53966899cd01d2bf62a7f6a1be69f53119af8b5b30aa48d218843f4a45039f",
    "hark_esp_v5_h208_compiler.onnx": "20843b006f750e3c37f596387167976b526ad131d356e77edb8a5c6b774c5f29",
    "hark_esp_v5_h208_bg_bank.npz": "909bef56a48f254bf1e8cd00a5b4805a3698f75e7f93346f0b77d8836aa1f52a",
    "hark_esp_v5_h144_int8.bin": "f4e782173df5f05cc1e4f4dbe64a2a9f34138e8eaeae33fabfd127464b9cd8a0",
    "hark_esp_v5_h144_compiler.onnx": "ab8f4d336d5660cf5b38063f93bfe7b8a4a2e90009ffd1cb9278143ff2767b66",
    "hark_esp_v5_h144_bg_bank.npz": "7b5d5d9ddc494a42bc68f992b9479a2ac1c221d72c2f2c9d4c08e7083ba12c75",
}


class V5ChecksumError(ValueError):
    """A v0.5 release asset does not match its pinned SHA256."""


def v5_asset_names(esp_profile: str = "h208") -> list[str]:
    if esp_profile not in ("h208", "h144"):
        raise ValueError(f"Unknown ESP profile {esp_profile!r} (expected h208 or h144)")
    return [
        "manifest.json",
        "hark_v5_stage2_audio_int8.onnx",
        "hark_v5_stage2_text.onnx",
        f"hark_esp_v5_{esp_profile}_int8.bin",
        f"hark_esp_v5_{esp_profile}_compiler.onnx",
        f"hark_esp_v5_{esp_profile}_bg_bank.npz",
    ]


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _v5_asset_urls(name: str) -> list[str]:
    override = os.environ.get("HARK_V5_BASE_URL", "").strip()
    if override:  # mirrors / tests
        return [f"{override.rstrip('/')}/{name}"]
    return [
        f"https://huggingface.co/{V5_HF_REPO}/resolve/{V5_HF_REVISION}/{V5_HF_SUBDIR}/{name}",
        f"https://github.com/{V5_GITHUB_REPO}/releases/download/{V5_RELEASE_TAG}/{name}",
    ]


def _download_v5_asset(name: str, dest: Path, log: Callable[[str], None]) -> None:
    import urllib.request

    expected = V5_ASSET_SHA256[name]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    errors: list[str] = []
    for url in _v5_asset_urls(name):
        headers = {"User-Agent": "hark-ww/0.5"}
        token = os.environ.get("HF_TOKEN") if "huggingface.co" in url else None
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            log(f"Downloading {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1024 * 256):
                    out.write(chunk)
            actual = _sha256_file(tmp)
            if actual != expected:
                raise V5ChecksumError(f"{name} from {url} has sha256 {actual}, expected {expected}")
            tmp.replace(dest)
            return
        except Exception as exc:  # try the next mirror
            tmp.unlink(missing_ok=True)
            errors.append(f"{url}: {exc}")
            log(f"Download of {name} failed ({exc})")
    raise RuntimeError(f"Could not download Hark v0.5 asset {name}: " + "; ".join(errors))


def default_v5_cache_dir(cache_dir: str | Path | None = None) -> Path:
    base = cache_dir or os.environ.get("HARK_CACHE_DIR") or (Path.home() / ".cache" / "hark")
    return Path(base) / "hark-v5-release"


def ensure_v5_release(
    cache_dir: str | Path | None = None,
    esp_profile: str = "h208",
    log: Callable[[str], None] | None = None,
) -> Path:
    """Return a verified v0.5 release folder, downloading missing or corrupt assets (no torch).

    Assets come from Hugging Face (pinned revision) with the GitHub release as fallback. Every
    file is checked against `V5_ASSET_SHA256`; a corrupt cached file is deleted and fetched again.
    """
    import logging

    logger = logging.getLogger("hark")
    say = log or logger.info
    target = default_v5_cache_dir(cache_dir)
    for name in v5_asset_names(esp_profile):
        dest = target / name
        if dest.is_file():
            if _sha256_file(dest) == V5_ASSET_SHA256[name]:
                continue
            say(f"Cached {dest} fails its SHA256 pin; downloading again")
            dest.unlink()
        _download_v5_asset(name, dest, say)
    return target


def verify_v5_release_dir(rdir: str | Path, esp_profile: str | None = None) -> list[str]:
    """Return the names of release files in `rdir` that do not match their pins (missing files are skipped)."""
    rdir = Path(rdir)
    bad = []
    names = v5_asset_names(esp_profile) if esp_profile else list(V5_ASSET_SHA256)
    for name in names:
        p = rdir / name
        if p.is_file() and _sha256_file(p) != V5_ASSET_SHA256[name]:
            bad.append(name)
    return bad


def resolve_v5_release_dir(
    explicit: str | Path | None = None,
    cache_dir: str | Path | None = None,
    esp_profile: str = "h208",
    download: bool = True,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Find a local v0.5 release (checked against the SHA256 pins) or download it into the cache."""
    if explicit:
        # An explicitly configured folder may hold custom-trained models: used as is, never downloaded over.
        found = find_v5_release_dir(explicit)
        if found is None or Path(explicit).resolve() != found.resolve():
            raise FileNotFoundError(f"Configured Hark v0.5 release folder {explicit} has no stage-2 ONNX files")
        return found
    found = find_v5_release_dir(None, cache_dir=cache_dir)
    if found is not None and not verify_v5_release_dir(found) and (
        (found / f"hark_esp_v5_{esp_profile}_int8.bin").is_file()
    ):
        return found
    if not download:
        raise FileNotFoundError("No Hark v0.5 release found and downloading is disabled")
    return ensure_v5_release(cache_dir, esp_profile=esp_profile, log=log)


def find_v5_release_dir(
    explicit: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Locate a zero-PyTorch Hark v0.5 Pure-ONNX release folder (returns None if not present)."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("HARK_V5_RELEASE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    if cache_dir:
        candidates.append(Path(cache_dir))
        candidates.append(Path(cache_dir) / "hark-v5-release")
    candidates.extend([
        Path("models/hark-v5-release"),
        Path("artifacts/hark-v5-release"),
    ])
    for cand in candidates:
        if (cand / "hark_v5_stage2_audio_int8.onnx").is_file() and (cand / "hark_v5_stage2_text.onnx").is_file():
            return cand
    return None


@dataclass
class EnrolledV5Phrase:
    name: str
    phrase: str
    language: str
    hkwp5_bytes: bytes
    hkwp5_packet: dict
    s1_threshold: float
    v_weight: float
    combined_threshold: float


class HarkV5Engine:
    """Zero-PyTorch Pure-ONNX INT8 + Pure-NumPy Two-Stage Wake-Word Engine (`Hark v0.5`)."""

    def __init__(
        self,
        release_dir: str | Path,
        esp_profile: str = "h208",
        verifier_threads: int = 2,
    ):
        rdir = Path(release_dir)
        self.release_dir = rdir
        self.manifest = json.loads((rdir / "manifest.json").read_text()) if (rdir / "manifest.json").exists() else {}
        self.esp_profile = esp_profile
        esp_bin_path = rdir / f"hark_esp_v5_{esp_profile}_int8.bin"
        esp_comp_path = rdir / f"hark_esp_v5_{esp_profile}_compiler.onnx"
        bg_bank_path = rdir / f"hark_esp_v5_{esp_profile}_bg_bank.npz"
        if not esp_bin_path.is_file():
            # Fall back to the other bundled profile if only one profile exists in release_dir
            alt = "h144" if esp_profile == "h208" else "h208"
            if (rdir / f"hark_esp_v5_{alt}_int8.bin").is_file():
                self.esp_profile = alt
                esp_bin_path = rdir / f"hark_esp_v5_{alt}_int8.bin"
                esp_comp_path = rdir / f"hark_esp_v5_{alt}_compiler.onnx"
                bg_bank_path = rdir / f"hark_esp_v5_{alt}_bg_bank.npz"

        self.esp_bin = load_esp_v5_bin(esp_bin_path)
        self.compiler = OnnxEspV5Compiler(esp_comp_path, self.esp_bin, bg_bank_npz=bg_bank_path)
        self.verifier = OnnxV5Stage2Verifier(
            audio_int8_onnx=rdir / "hark_v5_stage2_audio_int8.onnx",
            text_enc_onnx=rdir / "hark_v5_stage2_text.onnx",
            cohort_size=int(self.manifest.get("cohort_size", 8)),
            local_agc=bool(self.manifest.get("local_agc", True)),
            threads=verifier_threads,
        )

    def enroll(
        self,
        phrase: str,
        name: str | None = None,
        language: str = "en",
        sensitivity: str | float = "balanced",
        threshold_override: float | None = None,
        s1_threshold_override: float | None = None,
        v_weight_override: float | None = None,
    ) -> EnrolledV5Phrase:
        display_p = " ".join(str(phrase).split())
        norm_p = normalize_utf8_phrase(display_p)
        cfg = resolve_v5_sensitivity(sensitivity, threshold_override=threshold_override)
        if s1_threshold_override is not None:
            cfg["s1_threshold"] = float(s1_threshold_override)
        if v_weight_override is not None:
            cfg["v_weight"] = float(v_weight_override)
        blob, pkt = self.compiler.compile(norm_p)
        short_bonus = cfg["short_phrase_bonus"] if len(norm_p) <= 7 else 0.0
        # Warm Stage-2 text encoder cache immediately at enrollment time
        self.verifier._encode_cohort(norm_p)
        return EnrolledV5Phrase(
            name=name or slugify_phrase(display_p, language),
            phrase=display_p,
            language=language,
            hkwp5_bytes=blob,
            hkwp5_packet=pkt,
            s1_threshold=cfg["s1_threshold"],
            v_weight=cfg["v_weight"],
            combined_threshold=cfg["combined_threshold"] + short_bonus,
        )

    def create_stream(
        self,
        targets: Sequence[EnrolledV5Phrase],
        cooldown_seconds: float = 1.2,
        post_frames: int = V5_DEFAULT_POST_FRAMES,
        on_near_miss: Callable[[dict], None] | None = None,
    ) -> HarkV5Stream:
        return HarkV5Stream(self, targets, cooldown_seconds=cooldown_seconds, post_frames=post_frames, on_near_miss=on_near_miss)


@dataclass
class _V5PendingCandidate:
    target: EnrolledV5Phrase
    end_frame: int
    start_frame: int
    s1_score: float
    rms_dbfs: float


class HarkV5Stream:
    """Stateful Zero-PyTorch streaming session (Pure-NumPy ESP-v5 Stage-1 + Pure-ONNX INT8 Stage-2)."""

    def __init__(
        self,
        engine: HarkV5Engine,
        targets: Sequence[EnrolledV5Phrase],
        cooldown_seconds: float = 1.2,
        post_frames: int = V5_DEFAULT_POST_FRAMES,
        on_near_miss: Callable[[dict], None] | None = None,
    ):
        if not targets:
            raise ValueError("At least one EnrolledV5Phrase target is required")
        self.engine = engine
        self.targets = list(targets)
        self.cooldown_frames = max(1, int(round(cooldown_seconds / 0.02)))
        self.post_frames = max(0, int(post_frames))
        self.on_near_miss = on_near_miss
        self.reset()

    def reset(self) -> None:
        self.np_stream = NumpyEspV5Stream(self.engine.esp_bin)
        self.decoders: dict[str, EspV5Decoder] = {
            t.name: EspV5Decoder(t.hkwp5_packet, threshold=t.s1_threshold, use_calibration=True)
            for t in self.targets
        }
        self.s1_buffer = np.zeros(0, dtype=np.float32)
        self.max_audio_samples = max(RATE * 6, 3 * V5_WINDOW_SAMPLES)
        self._ring_buf = np.empty(self.max_audio_samples * 2, dtype=np.float32)
        self._ring_start = 0
        self._ring_end = 0
        self.audio_base = 0
        self.global_frame = 0
        self.pending: list[_V5PendingCandidate] = []
        self.last_emitted_frame: dict[str, int] = {t.name: -100000 for t in self.targets}

    @property
    def audio_ring(self) -> np.ndarray:
        return self._ring_buf[self._ring_start : self._ring_end]

    def _append_audio(self, x: np.ndarray) -> None:
        n = int(x.size)
        if n == 0:
            return
        if n >= self.max_audio_samples:
            keep = self.max_audio_samples
            discarded = (self._ring_end - self._ring_start) + (n - keep)
            self._ring_buf[:keep] = x[-keep:]
            self._ring_start = 0
            self._ring_end = keep
            self.audio_base += discarded
            return
        if self._ring_end + n > self._ring_buf.size:
            cur_len = self._ring_end - self._ring_start
            if cur_len > 0:
                self._ring_buf[:cur_len] = self._ring_buf[self._ring_start : self._ring_end]
            self._ring_start = 0
            self._ring_end = cur_len
        self._ring_buf[self._ring_end : self._ring_end + n] = x
        self._ring_end += n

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

        self._append_audio(x)
        if self.s1_buffer.size == 0:
            self.s1_buffer = x
        else:
            self.s1_buffer = np.concatenate((self.s1_buffer, x))

        win, hop = self.np_stream.win, self.np_stream.hop
        if len(self.s1_buffer) >= win:
            count = 1 + (len(self.s1_buffer) - win) // hop
            chunk = self.s1_buffer[: (count - 1) * hop + win]
            self.s1_buffer = self.s1_buffer[count * hop :].copy()
            latent, fg = self.np_stream.encode(self.np_stream.features(chunk))
            h_s8 = quantize_unit_to_int8_np(latent)
            for target in self.targets:
                for end_f, start_f, score in self.decoders[target.name].push(h_s8, fg):
                    self.pending.append(_V5PendingCandidate(target, end_f, start_f, float(score), rms_dbfs))
            self.global_frame += count

        return self._evaluate_ready(force=False)

    def flush(self) -> list[dict]:
        for target in self.targets:
            for end_f, start_f, score in self.decoders[target.name].flush():
                self.pending.append(_V5PendingCandidate(target, end_f, start_f, float(score), -40.0))
        return self._evaluate_ready(force=True)

    def _evaluate_ready(self, force: bool = False) -> list[dict]:
        if not self.pending:
            self._trim_audio()
            return []

        ring = self.audio_ring
        audio_end = self.audio_base + len(ring)
        remaining: list[_V5PendingCandidate] = []
        ready_cands: list[tuple[_V5PendingCandidate, int]] = []
        for cand in self.pending:
            stop = (cand.end_frame + self.post_frames) * V5_FRAME_SAMPLES
            if not (force or audio_end >= stop):
                remaining.append(cand)
                continue
            expired = (stop - V5_WINDOW_SAMPLES < self.audio_base) and self.audio_base > 0
            if expired or self._suppressed(cand):
                continue
            ready_cands.append((cand, min(stop, audio_end)))
        self.pending = remaining

        detections: list[dict] = []
        for cand, stop in ready_cands:
            if self._suppressed(cand):  # an earlier candidate of this batch just fired
                continue
            start_rel = max(0, stop - V5_WINDOW_SAMPLES - self.audio_base)
            end_rel = max(start_rel, stop - self.audio_base)
            window = ring[start_rel:end_rel]
            if len(window) < V5_WINDOW_SAMPLES:
                window = np.pad(window, (V5_WINDOW_SAMPLES - len(window), 0))
            elif len(window) > V5_WINDOW_SAMPLES:
                window = window[-V5_WINDOW_SAMPLES:]
            t_s2 = time.perf_counter()
            s2_logit = float(self.engine.verifier.score_snippets_for_phrase(window[None], cand.target.phrase)[0])
            s2_ms = (time.perf_counter() - t_s2) * 1000.0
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
                "s2_ms": round(s2_ms, 1),
                "combined_score": round(combined, 3),
                "threshold": cand.target.combined_threshold,
                "rms_dbfs": cand.rms_dbfs,
            }
            if combined >= cand.target.combined_threshold:
                self.last_emitted_frame[cand.target.name] = cand.end_frame
                detections.append(info)
            elif self.on_near_miss is not None:
                self.on_near_miss(info)

        self._trim_audio()
        return detections

    def _suppressed(self, cand: _V5PendingCandidate) -> bool:
        """Cooldown after a detection, and never a second detection for the same utterance: a
        candidate whose Stage-1 alignment starts before the previous detection ended is a late
        re-trigger of the words that already fired."""
        last = self.last_emitted_frame[cand.target.name]
        return cand.end_frame - last <= self.cooldown_frames or cand.start_frame < last

    def _trim_audio(self) -> None:
        cur_len = self._ring_end - self._ring_start
        if cur_len > self.max_audio_samples:
            trim = cur_len - self.max_audio_samples
            self._ring_start += trim
            self.audio_base += trim
