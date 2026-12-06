"""Hark-v5 Sharpened Universal Phoneme-Free ESP32-S3 INT8 Stage-1 Architecture (`hark/v5_esp_model.py`).

Key Upgrades over HarkEspV4 (`v0.4`):
1. `CausalDualAgcLogMel48`: Dual-time-constant (fast-attack 0.28 / fast-release 0.15) causal RMS-AGC
   with `rms_floor=3e-5`, `max_gain=120.0` (+41.6 dB) using ONLY 1 float32 of state on ESP32-S3!
   Solves BOTH ultra-quiet (`-46 dBFS`) far-field/whispered speech AND `quiet_after_loud` recovery (<150 ms).
2. Fixed `BOS/EOS` stripping (`BOS_ID=256`, `EOS_ID=257` — fixes the v0.4 `tok[0]==1` bug!).
3. Background-Contrastive Null Vector (`null_vec`, 128-d INT8) subtracting generic babble/speech bias
   at 0.02% compute cost (1 extra 128-d INT8 dot product/frame).
4. Zero-Shot Per-Phrase Background Z-Calibration (`cal_offset`, `cal_scale` stored in `HKWPv5` header):
   Computed ONCE on Home Assistant in < 5 ms against a tiny bundled 60s generic speech feature bank
   (zero user audio!). Aligns short words (`alexa`) and long phrases (`smart mirror`, `hallo wohnzimmer`)
   to ONE SINGLE `one_setting` ESP32 threshold with bounded wakes/hour!
5. Supports flexible ESP32-S3 footprints:
   - `h=208, L=10` (~543 KB Flash, 27.2 KB SRAM, 26.0 MMAC/s — matched to v0.4)
   - `h=144, L=9`  (~263 KB Flash, 14.4 KB SRAM, 12.3 MMAC/s — 2x smaller, ~10% of 1 ESP32-S3 core!)
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn

from hark.audio import RATE
from hark.esp_model import (
    CausalDSConvBlock,
    fake_quant_act_per_tensor,
    fake_quant_weight_per_channel,
)
from hark.esp_v4_model import CausalLogMelNorm48, fake_quant_int8_unit, quantize_unit_to_int8_np
from hark.v4_whisper_verifier import BOS_ID, EOS_ID, CharTextEncoder, encode_utf8_bytes

ESP_V5_KIND = "own-hark-esp-v5-phonemefree"
HKWP5_MAGIC = b"HKWPv5\x00\x00"


def make_esp_v5_frontend(frontend: str = "causal_logmel_norm48", n_mels: int = 48) -> nn.Module:
    """Return the exact Stage-1 causal frontend for an ESP-v5 checkpoint.

    Round 235 ablation proved per-band causal CMVN (`CausalLogMelNorm48`) beats time-domain
    `CausalDualAgcLogMel48` by +27 pp on -46 dB, +15 pp on quiet_after_loud, and +39 pp on 10 dB DEMAND,
    so production `v0.5` uses `causal_logmel_norm48` while older R235 PoCs remain loadable.
    """
    if frontend == "causal_logmel_norm48":
        return CausalLogMelNorm48(n_mels=n_mels)
    if frontend == "causal_dual_agc":
        return CausalDualAgcLogMel48(n_mels=n_mels)
    raise ValueError(f"Unknown ESP-v5 frontend: {frontend!r}")


@njit(cache=True)
def _causal_dual_agc_njit(frm_rms: np.ndarray, r0: np.ndarray, a_atk: np.float32, a_rel: np.float32):
    B, T = frm_rms.shape
    out = np.empty_like(frm_rms)
    end_state = np.empty_like(r0)
    one_atk = np.float32(1.0) - a_atk
    one_rel = np.float32(1.0) - a_rel
    for b in range(B):
        r = r0[b]
        for t in range(T):
            v = frm_rms[b, t]
            if v > r:
                r = one_atk * r + a_atk * v
            else:
                r = one_rel * r + a_rel * v
            out[b, t] = r
        end_state[b] = r
    return out, end_state


class CausalDualAgcLogMel48(nn.Module):
    """Causal 50 Hz 48-bin Log-Mel with Dual-Time-Constant RMS-AGC (1 float32 state on ESP32-S3!)."""

    def __init__(
        self,
        n_mels: int = 48,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 320,
        alpha_attack: float = 0.28,
        alpha_release: float = 0.15,
        rms_floor: float = 3.0e-5,
        max_gain: float = 120.0,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.alpha_attack = float(alpha_attack)
        self.alpha_release = float(alpha_release)
        self.target_rms = 0.10
        self.rms_floor = float(rms_floor)
        self.max_gain = float(max_gain)
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        hz = 700.0 * (10.0 ** torch.linspace(math.log10(1.0 + 50.0 / 700.0), math.log10(1.0 + 7600.0 / 700.0), n_mels + 2) - 1.0)
        freq = torch.linspace(0.0, RATE / 2.0, n_fft // 2 + 1)
        fb = torch.minimum(
            (freq[None] - hz[:-2, None]) / (hz[1:-1, None] - hz[:-2, None]).clamp_min(1e-6),
            (hz[2:, None] - freq[None]) / (hz[2:, None] - hz[1:-1, None]).clamp_min(1e-6),
        ).clamp_min(0.0)
        self.register_buffer("fb", fb.to(torch.float32), persistent=False)

    def forward(self, audio: torch.Tensor, agc_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze = audio.ndim == 1
        if squeeze:
            audio = audio.unsqueeze(0)
        B, S = audio.shape
        if S < self.win_length:
            audio = F.pad(audio, (0, self.win_length - S))

        frames = audio.float().unfold(1, self.win_length, self.hop_length)
        T = frames.shape[1]
        frm_rms = torch.sqrt(frames.square().mean(dim=-1) + 1e-12)

        if agc_state is None:
            r0 = frm_rms[:, : min(T, 8)].mean(dim=1).clamp_min(self.rms_floor)
        else:
            r0 = agc_state.to(frames.device, dtype=torch.float32)

        if T <= 256:
            r_list = []
            r = r0
            a_atk, a_rel = self.alpha_attack, self.alpha_release
            for t in range(T):
                v = frm_rms[:, t]
                r = torch.where(v > r, (1.0 - a_atk) * r + a_atk * v, (1.0 - a_rel) * r + a_rel * v)
                r_list.append(r)
            rms_seq = torch.stack(r_list, dim=1)
            new_state = r.detach()
        else:
            rms_np, r_end = _causal_dual_agc_njit(
                frm_rms.detach().cpu().numpy().astype(np.float32),
                r0.detach().cpu().numpy().astype(np.float32),
                np.float32(self.alpha_attack),
                np.float32(self.alpha_release),
            )
            rms_seq = torch.from_numpy(rms_np).to(frames.device, dtype=torch.float32)
            new_state = torch.from_numpy(r_end).to(frames.device, dtype=torch.float32)

        gain = (self.target_rms / rms_seq.clamp_min(self.rms_floor)).clamp_max(self.max_gain)
        win_frames = (frames * gain.unsqueeze(-1)) * self.window.to(frames.device)
        spec = torch.fft.rfft(win_frames, n=self.n_fft, dim=-1)
        pwr = spec.real.square() + spec.imag.square()
        mel = torch.matmul(pwr, self.fb.to(pwr.device).t()).clamp_min(1e-7).log()
        norm = ((mel - mel.mean(dim=-1, keepdim=True)) / mel.std(dim=-1, keepdim=True).clamp_min(0.1)).clamp(-4.0, 4.0)
        if squeeze:
            return norm[0], new_state[0]
        return norm, new_state


class HarkEspV5Encoder(nn.Module):
    """Sharpened Universal Phoneme-Free ESP32-S3 INT8 Encoder with Background-Contrastive Null Vector."""

    def __init__(
        self,
        hidden: int = 208,
        dilations: tuple[int, ...] = (1, 1, 2, 2, 4, 4, 8, 8, 1, 2),
        bins: int = 48,
        lat_dim: int = 128,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert bins % 16 == 0 and hidden % 16 == 0 and lat_dim % 16 == 0
        self.hidden = hidden
        self.dilations = tuple(dilations)
        self.bins = bins
        self.lat_dim = lat_dim
        self.dropout_p = dropout
        self.qat = False

        self.stem_ctx = 4
        self.stem_conv = nn.Conv1d(bins, hidden, kernel_size=5, bias=False)
        self.stem_bn = nn.BatchNorm1d(hidden)
        self.blocks = nn.ModuleList([
            CausalDSConvBlock(hidden, kernel_size=5, dilation=d, dropout=dropout)
            for d in self.dilations
        ])
        self.lat_conv = nn.Conv1d(hidden, lat_dim, kernel_size=1, bias=True)
        self.fg_conv = nn.Conv1d(hidden, 1, kernel_size=1, bias=True)

        # Learned generic-speech / background null contrast vector (128-d INT8 on-chip!)
        self.null_vec = nn.Parameter(torch.randn(lat_dim) * 0.05)
        self.null_weight = nn.Parameter(torch.tensor(0.30))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.fg_veto_scale = nn.Parameter(torch.tensor(0.28))

    def enable_qat(self, enabled: bool = True):
        self.qat = enabled
        for blk in self.blocks:
            blk.qat = enabled

    def get_null_unit(self) -> torch.Tensor:
        if self.qat:
            return fake_quant_int8_unit(self.null_vec)
        return F.normalize(self.null_vec.float(), dim=-1, eps=1e-6)

    def forward(self, features: torch.Tensor, state: dict | None = None):
        x = features.transpose(1, 2)
        if self.qat:
            x = fake_quant_act_per_tensor(x, amax_val=4.0)
        B = x.shape[0]
        s_hist = state["stem"].to(dtype=x.dtype) if state is not None else x.new_zeros((B, self.bins, self.stem_ctx))
        s_join = torch.cat([s_hist, x], dim=-1)
        new_s_hist = s_join[:, :, -self.stem_ctx :].clone()

        if self.qat:
            if self.training:
                with torch.no_grad():
                    _ = self.stem_bn(self.stem_conv(s_join))
            inv_std = torch.rsqrt(self.stem_bn.running_var + self.stem_bn.eps)
            wf = fake_quant_weight_per_channel(self.stem_conv.weight * (self.stem_bn.weight * inv_std).view(-1, 1, 1))
            bf = self.stem_bn.bias - self.stem_bn.running_mean * self.stem_bn.weight * inv_std
            h = F.relu6(F.conv1d(s_join, wf, bf))
            h = fake_quant_act_per_tensor(h, amax_val=6.0)
        else:
            h = F.relu6(self.stem_bn(self.stem_conv(s_join)))

        new_blk_hists = []
        prev_blks = None if state is None else state["blocks"]
        for i, blk in enumerate(self.blocks):
            h, bh = blk(h, None if prev_blks is None else prev_blks[i])
            new_blk_hists.append(bh)

        lw = fake_quant_weight_per_channel(self.lat_conv.weight) if self.qat else self.lat_conv.weight
        fw = fake_quant_weight_per_channel(self.fg_conv.weight) if self.qat else self.fg_conv.weight
        raw_lat = F.conv1d(h, lw, self.lat_conv.bias).transpose(1, 2)
        fg_logit = F.conv1d(h, fw, self.fg_conv.bias).squeeze(1).float()
        h_lat = fake_quant_int8_unit(raw_lat) if self.qat else F.normalize(raw_lat.float(), dim=-1, eps=1e-6)
        return h_lat.float(), fg_logit, {"stem": new_s_hist, "blocks": new_blk_hists}

    @torch.no_grad()
    def export_folded_int8_bundle(self) -> dict:
        self.eval()
        layers = []

        def _fold(conv: nn.Conv1d, bn: nn.BatchNorm1d | None, name: str):
            if bn is not None:
                inv_std = torch.rsqrt(bn.running_var + bn.eps)
                w = conv.weight * (bn.weight * inv_std).view(-1, 1, 1)
                b = bn.bias - bn.running_mean * bn.weight * inv_std
            else:
                w = conv.weight
                b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
            amax = w.abs().amax(dim=(1, 2)).clamp_min(1e-8)
            scales = (amax / 127.0).cpu()
            q_w = torch.clamp(torch.round(w.cpu() / scales.view(-1, 1, 1)), -127, 127).to(torch.int8)
            layers.append({
                "name": name, "groups": int(conv.groups), "dilation": int(conv.dilation[0]),
                "kernel_size": int(conv.kernel_size[0]), "weight_int8": q_w,
                "weight_scales_fp32": scales.to(torch.float32), "bias_fp32": b.cpu().to(torch.float32),
            })

        _fold(self.stem_conv, self.stem_bn, "stem")
        for idx, blk in enumerate(self.blocks):
            _fold(blk.dw, blk.dw_bn, f"block_{idx}_dw")
            _fold(blk.pw, blk.pw_bn, f"block_{idx}_pw")
        _fold(self.lat_conv, None, "lat_head")
        _fold(self.fg_conv, None, "fg_head")

        int8_bytes = sum(x["weight_int8"].numel() + x["bias_fp32"].numel() * 4 + x["weight_scales_fp32"].numel() * 4 for x in layers) + self.lat_dim
        sram_bytes = 4 + self.stem_ctx * self.bins + sum(b.ctx * self.hidden for b in self.blocks)
        macs_per_frame = sum(int(x["weight_int8"].numel()) for x in layers) + self.lat_dim
        return {
            "model_kind": ESP_V5_KIND,
            "hidden": self.hidden, "bins": self.bins, "lat_dim": self.lat_dim,
            "dilations": list(self.dilations),
            "fg_veto_scale": float(self.fg_veto_scale.item()),
            "null_weight": float(self.null_weight.clamp(0.0, 0.8).item()),
            "null_s8": quantize_unit_to_int8_np(self.null_vec.detach().cpu().numpy()),
            "total_int8_footprint_bytes": int(int8_bytes),
            "sram_ringbuffer_state_bytes": int(sram_bytes),
            "mmacs_per_sec": round((macs_per_frame * 50) / 1e6, 2),
            "layers": layers,
        }


class EspV5QueryCompiler(nn.Module):
    """Server-side UTF-8 Query Compiler with FIXED inner-char BOS/EOS masking (`256`, `257`)."""

    def __init__(self, d_text: int = 192, lat_dim: int = 128, text_layers: int = 2, dropout: float = 0.08, sal_cap: float = 0.0):
        super().__init__()
        self.d_text = d_text
        self.lat_dim = lat_dim
        self.text_layers = text_layers
        self.sal_cap = float(sal_cap)
        self.text_enc = CharTextEncoder(d_model=d_text, n_heads=4, n_layers=text_layers, dropout=dropout)
        self.to_esp_lat = nn.Linear(d_text, lat_dim)
        self.to_esp_sal = nn.Linear(d_text, 1)

    def warmstart_from_stage2(self, sd: dict[str, torch.Tensor]) -> int:
        own = self.text_enc.state_dict()
        copied = 0
        with torch.no_grad():
            for k, dst in own.items():
                sk = f"text_enc.{k}"
                if sk in sd and sd[sk].shape == dst.shape:
                    dst.copy_(sd[sk].to(dst.dtype))
                    copied += 1
        return copied

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor, qat_int8: bool = False):
        x, _, _, pad_mask = self.text_enc(token_ids, lengths)
        # Mask out BOS=256 and EOS=257 so salience & alignment operate STRICTLY on actual characters!
        is_special = (token_ids == BOS_ID) | (token_ids == EOS_ID) | pad_mask
        # Fallback if a degenerate 1-token phrase would become all-masked (boolean ops avoid ONNX bool-Where)
        all_masked = is_special.all(dim=-1, keepdim=True)
        char_mask = (all_masked & pad_mask) | ((~all_masked) & is_special)
        valid = (~char_mask).float()

        raw_q = self.to_esp_lat(x)
        q_lat = (fake_quant_int8_unit(raw_q) if qat_int8 else F.normalize(raw_q.float(), dim=-1, eps=1e-6)) * valid.unsqueeze(-1)
        raw_sal = self.to_esp_sal(x).squeeze(-1).float()
        if self.sal_cap > 0.0:
            raw_sal = self.sal_cap * torch.tanh(raw_sal)
        sal_lg = raw_sal.masked_fill(char_mask, -1e4)
        q_sal = torch.softmax(sal_lg, dim=-1) * valid
        q_sal = q_sal / q_sal.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return q_lat, q_sal, char_mask


@torch.no_grad()
def apply_folded_int8_v5(model: HarkEspV5Encoder) -> HarkEspV5Encoder:
    model.eval()
    model.enable_qat(False)
    bundle = model.export_folded_int8_bundle()
    layer_map = {x["name"]: x for x in bundle["layers"]}

    def _replace(conv: nn.Conv1d, bn: nn.BatchNorm1d | None, name: str) -> nn.Conv1d:
        e = layer_map[name]
        w_deq = e["weight_int8"].float() * e["weight_scales_fp32"].view(-1, 1, 1)
        b_fp = e["bias_fp32"].float()
        nc = nn.Conv1d(
            conv.in_channels, conv.out_channels, conv.kernel_size[0],
            stride=conv.stride[0], padding=conv.padding[0], dilation=conv.dilation[0],
            groups=conv.groups, bias=True,
        ).to(conv.weight.device)
        nc.weight.copy_(w_deq.to(conv.weight.device))
        nc.bias.copy_(b_fp.to(conv.weight.device))
        if bn is not None:
            bn.weight.fill_(1.0)
            bn.bias.zero_()
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
        return nc

    model.stem_conv = _replace(model.stem_conv, model.stem_bn, "stem")
    for idx, blk in enumerate(model.blocks):
        blk.dw = _replace(blk.dw, blk.dw_bn, f"block_{idx}_dw")
        blk.pw = _replace(blk.pw, blk.pw_bn, f"block_{idx}_pw")
    model.lat_conv = _replace(model.lat_conv, None, "lat_head")
    model.fg_conv = _replace(model.fg_conv, None, "fg_head")
    return model


@njit(cache=True)
def _decode_esp_v5_raw_trace_njit(
    sim_mat: np.ndarray,    # (T, L) float32 (already null-subtracted!)
    fg_logit: np.ndarray,   # (T,) float32
    sal_w: np.ndarray,      # (L,) float32
    fg_veto_weight: float,
    max_win_frames: int,    # kept in signature for compatibility; uses exact gap_frames=14 streaming ring!
    skip_penalty: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Streaming Gap-Viterbi Character-Embedding Decoder (exact mirror of training loss & ESP32-S3 C++!).

    Eliminates stale-`dp_start[0]` expiry cliffs during continuous context speech, loud music, and
    quiet-after-loud transitions by maintaining a bounded 15-frame (`gap_frames=14`, 280 ms) sliding
    transition window per character.
    """
    T, L = sim_mat.shape
    NEG_INF = np.float32(-1e9)
    G = 15  # gap_frames = 14 (280 ms per char step) + current frame
    ring = np.full((L, G), NEG_INF, dtype=np.float32)
    ring_st = np.zeros((L, G), dtype=np.int32)

    scores = np.full(T, NEG_INF, dtype=np.float32)
    starts = np.zeros(T, dtype=np.int32)
    fg_ema = np.float32(0.0)
    min_dur = max(4, L // 2)

    for t in range(T):
        fg_ema = np.float32(0.92) * fg_ema + np.float32(0.08) * fg_logit[t]
        if fg_ema >= 0.0:
            fg_logsig = -math.log1p(math.exp(-fg_ema))
        else:
            fg_logsig = fg_ema - math.log1p(math.exp(fg_ema))
        fg_pen = np.float32(fg_veto_weight * fg_logsig)
        pos = t % G

        ring[0, pos] = sal_w[0] * sim_mat[t, 0]
        ring_st[0, pos] = t

        for l in range(1, L):
            sl, wl = sim_mat[t, l], sal_w[l]
            bv = NEG_INF
            bs = t
            for k in range(G):
                v = ring[l - 1, k]
                if v > bv:
                    bv = v
                    bs = ring_st[l - 1, k]
            best_val = (bv + wl * sl) if bv > np.float32(-5e8) else NEG_INF
            best_st = bs

            if l >= 2:
                bv2 = NEG_INF
                bs2 = t
                for k in range(G):
                    v = ring[l - 2, k]
                    if v > bv2:
                        bv2 = v
                        bs2 = ring_st[l - 2, k]
                if bv2 > np.float32(-5e8):
                    cand2 = bv2 + wl * sl - sal_w[l - 1] * np.float32(skip_penalty)
                    if cand2 > best_val:
                        best_val = cand2
                        best_st = bs2
            elif l == 1:
                cand1 = wl * sl - sal_w[0] * np.float32(skip_penalty)
                if cand1 > best_val:
                    best_val = cand1
                    best_st = t

            ring[l, pos] = best_val
            ring_st[l, pos] = best_st

        end_sc, end_st = ring[L - 1, pos], ring_st[L - 1, pos]
        if L >= 3:
            alt_sc = ring[L - 2, pos] - sal_w[L - 1] * np.float32(skip_penalty)
            if alt_sc > end_sc:
                end_sc, end_st = alt_sc, ring_st[L - 2, pos]
        if end_sc > np.float32(-5e8) and (t - end_st) >= min_dur:
            scores[t] = end_sc + fg_pen
            starts[t] = end_st
    return scores, starts


@njit(cache=True)
def _trigger_from_trace_njit(
    scores: np.ndarray,
    starts: np.ndarray,
    threshold: float,
    refractory: int,
    hold_frames: int = 4,
    retrigger_margin: float = 0.08,
) -> np.ndarray:
    """Peak-Hold Trigger Detector: tracks local score peak over `hold_frames` (80ms) instead of firing early on rising edge!

    Eliminates premature `-235 ms` triggers (slashing required Stage-2 lookahead in HA!) and allows re-triggering
    inside cooldown if a genuine quiet wake word scores > `retrigger_margin` above a premature burst trigger!
    """
    T = len(scores)
    out = np.empty((max(16, T // 10), 3), dtype=np.float32)
    n_out = 0
    t = 0
    last_t = -100000
    last_sc = np.float32(-1e9)
    while t < T:
        sc = scores[t]
        in_cd = (t - last_t) < refractory
        can_fire = (sc >= threshold) and ((not in_cd) or (sc > last_sc + retrigger_margin))
        if can_fire:
            pk_t = t
            pk_sc = sc
            if hold_frames > 0:
                end_w = min(T, t + hold_frames + 1)
                k = t + 1
                while k < end_w:
                    sk = scores[k]
                    if sk > pk_sc:
                        pk_sc = sk
                        pk_t = k
                        end_w = min(T, pk_t + hold_frames + 1)
                    k += 1
            if n_out < out.shape[0]:
                out[n_out, 0] = np.float32(pk_t)
                out[n_out, 1] = np.float32(starts[pk_t])
                out[n_out, 2] = pk_sc
                n_out += 1
            last_t = pk_t
            last_sc = pk_sc
            t = pk_t + 1
        else:
            t += 1
    return out[:n_out]


@torch.no_grad()
def compile_hkwp5_packet(
    esp_model: HarkEspV5Encoder,
    compiler: EspV5QueryCompiler,
    phrase: str,
    bg_bank: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Compile any UTF-8 phrase -> `HKWPv5` dict with FIXED BOS/EOS stripping, null vector, & optional zero-shot Z-calibration!"""
    tok = encode_utf8_bytes(phrase)
    dev = next(compiler.parameters()).device
    qt = torch.tensor(tok, dtype=torch.long, device=dev).unsqueeze(0)
    ql = torch.tensor([len(tok)], dtype=torch.long, device=dev)
    compiler.eval()
    q_lat, q_sal, _ = compiler(qt, ql, qat_int8=True)
    # FIXED BOS/EOS stripping (`BOS_ID=256`, `EOS_ID=257`)!
    if len(tok) >= 4 and tok[0] == BOS_ID and tok[-1] == EOS_ID:
        q_use = q_lat[0, 1:-1].cpu().numpy()
        s_use = q_sal[0, 1:-1].cpu().numpy()
    else:
        q_use = q_lat[0].cpu().numpy()
        s_use = q_sal[0].cpu().numpy()
    s_use = s_use / max(float(s_use.sum()), 1e-6)
    q_s8 = quantize_unit_to_int8_np(q_use)
    null_s8 = quantize_unit_to_int8_np(esp_model.null_vec.detach().cpu().numpy())
    null_w = float(esp_model.null_weight.clamp(0.0, 0.8).item())
    fg_w = float(esp_model.fg_veto_scale.clamp(0.02, 1.5).item())

    pkt = {
        "version": 50,
        "L": int(q_s8.shape[0]),
        "lat_dim": int(compiler.lat_dim),
        "fg_veto_scale": fg_w,
        "null_weight": null_w,
        "null_s8": null_s8,
        "sal": s_use.astype(np.float32),
        "q_s8": q_s8,
        "cal_offset": 0.0,
        "cal_scale": 1.0,
    }
    if bg_bank is not None:
        bg_h, bg_fg = bg_bank
        tr, _ = compute_esp_v5_trace(bg_h, bg_fg, pkt, use_calibration=False)
        valid = tr[tr > -1e5]
        if len(valid) >= 100:
            # On a >=10-min calibration bank (>=15k frames), q99 has ~300+ tail samples -> ultra-low variance!
            q_anchor = 0.99 if len(valid) >= 15000 else 0.995
            q95 = float(np.quantile(valid, 0.95))
            q_hi = float(np.quantile(valid, q_anchor))
            q995 = float(np.quantile(valid, 0.995))
            pkt["cal_offset"] = q_hi
            pkt["cal_scale"] = max(q995 - q95, 0.035)
    return pkt


def pack_hkwp5_packet(pkt: dict) -> bytes:
    """Serialize an `HKWPv5` dict to compact little-endian wire bytes for ESP32-S3 OTA sync."""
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
    """Deserialize compact `HKWPv5` wire bytes back to the decoder dict."""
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


def compute_esp_v5_trace(
    h_lat_s8: np.ndarray,
    fg_logit: np.ndarray,
    pkt: dict,
    use_calibration: bool = True,
    skip_penalty: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    q_s8 = pkt["q_s8"]
    sal = pkt["sal"].astype(np.float32)
    L = int(pkt["L"])
    inv_q2 = np.float32(1.0 / (127.0 * 127.0))
    h_i32 = h_lat_s8.astype(np.int32)
    sim_mat = (h_i32 @ q_s8.astype(np.int32).T).astype(np.float32) * inv_q2
    null_w = float(pkt.get("null_weight", 0.0))
    if null_w > 0.0 and "null_s8" in pkt:
        null_sim = (h_i32 @ pkt["null_s8"].astype(np.int32)).astype(np.float32) * inv_q2
        sim_mat = sim_mat - np.float32(null_w) * null_sim[:, None]
    sim_mat = np.ascontiguousarray(sim_mat)
    max_win = max(40, min(110, int(round(L * 6.5)) + 22))
    scores, starts = _decode_esp_v5_raw_trace_njit(
        sim_mat,
        np.ascontiguousarray(fg_logit.astype(np.float32)),
        np.ascontiguousarray(sal),
        float(pkt["fg_veto_scale"]),
        int(max_win),
        float(skip_penalty),
    )
    if use_calibration:
        off = np.float32(pkt.get("cal_offset", 0.0))
        sc = np.float32(max(float(pkt.get("cal_scale", 1.0)), 1e-4))
        valid = scores > -1e5
        scores = np.where(valid, (scores - off) / sc, scores)
    return scores, starts


def decode_esp_v5_stream(
    h_lat_s8: np.ndarray,
    fg_logit: np.ndarray,
    pkt: dict,
    threshold: float = 0.0,
    use_calibration: bool = True,
    refractory_frames: int = 40,
    skip_penalty: float = 0.25,
    hold_frames: int = 4,
) -> np.ndarray:
    scores, starts = compute_esp_v5_trace(h_lat_s8, fg_logit, pkt, use_calibration=use_calibration, skip_penalty=skip_penalty)
    rm = 0.40 if use_calibration else 0.08
    return _trigger_from_trace_njit(scores, starts, float(threshold), int(refractory_frames), int(hold_frames), float(rm))


def save_esp_v5_checkpoint(
    path: str | Path,
    esp: HarkEspV5Encoder,
    comp: EspV5QueryCompiler,
    step: int,
    metrics: dict | None = None,
    frontend: str = "causal_logmel_norm48",
):
    torch.save({
        "model_kind": ESP_V5_KIND,
        "frontend": str(frontend),
        "hidden": int(esp.hidden),
        "bins": int(esp.bins),
        "lat_dim": int(esp.lat_dim),
        "dilations": [int(d) for d in esp.dilations],
        "qat": bool(esp.qat),
        "d_text": int(comp.d_text),
        "text_layers": int(comp.text_layers),
        "sal_cap": float(getattr(comp, "sal_cap", 0.0)),
        "step": int(step),
        "metrics": metrics or {},
        "esp_model": {k: v.detach().cpu().clone() for k, v in esp.state_dict().items()},
        "query_compiler": {k: v.detach().cpu().clone() for k, v in comp.state_dict().items()},
    }, path)


def load_esp_v5_checkpoint(path: str | Path, device: str = "cpu", simulate_int8: bool = False):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck.get("model_kind") != ESP_V5_KIND:
        raise ValueError(f"Expected {ESP_V5_KIND}, got {ck.get('model_kind')}")
    esp = HarkEspV5Encoder(
        hidden=int(ck["hidden"]),
        dilations=tuple(ck["dilations"]),
        bins=int(ck["bins"]),
        lat_dim=int(ck["lat_dim"]),
        dropout=0.0,
    ).to(device)
    esp.load_state_dict(ck["esp_model"])
    if simulate_int8:
        apply_folded_int8_v5(esp)
    esp.eval()
    comp = EspV5QueryCompiler(
        d_text=int(ck.get("d_text", 192)),
        lat_dim=int(ck["lat_dim"]),
        text_layers=int(ck.get("text_layers", 2)),
        dropout=0.0,
        sal_cap=float(ck.get("sal_cap", 0.0)),
    ).to(device)
    comp.load_state_dict(ck["query_compiler"])
    comp.eval()
    return esp, comp, ck
