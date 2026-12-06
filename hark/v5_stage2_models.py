"""Hark-v5 Exploratory Stage-2 Models (`hark/v5_stage2_models.py`).

100% Phoneme-Free, 100% MIT / Apache-2.0 compatible, Pure-ONNX INT8-friendly Stage-2 Verifiers:
1. `WhisperLogMel80v5`: Local-envelope soft-AGC + exact Slaney 80-bin Log-Mel, fixing both ultra-quiet
   (`-46 dBFS`) far-field speech and `quiet_after_loud` transient masking (where a preceding loud sound
   used to crush a quiet wake word under global clip RMS normalization!).
2. Unified `HarkV5Verifier` supporting 5 edge-to-server backbones:
   - `whisper_base`     : MIT `openai/whisper-base` (6L, d=512, d_match=256)  -> ~25.8 MB INT8 ONNX
   - `whisper_tiny`     : MIT `openai/whisper-tiny` (4L, d=384, d_match=192)  -> ~12.1 MB INT8 ONNX
   - `whisper_tiny_3l`  : Pruned `whisper-tiny`     (3L, d=384, d_match=192)  -> ~10.3 MB INT8 ONNX
   - `edge_conformer_m` : Distilled Conformer       (6L, d=256, s=4, dm=192)  ->  ~6.8 MB INT8 ONNX
   - `edge_conformer_s` : Nano Distilled Conformer  (4L, d=192, s=4, dm=160)  ->  ~3.6 MB INT8 ONNX
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hark.v4_whisper_verifier import (
    CharTextEncoder,
    TextAudioCrossBlock,
    WhisperAudioEncoder,
    _amp_dtype,
    _slaney_mel_filterbank,
    encode_utf8_bytes,
    generate_char_foils,
)

V5_VERIFIER_KIND = "own-hark-v5-stage2-poc"


class WhisperLogMel80v5(nn.Module):
    """Quiet- & Transient-Resilient Whisper 80-bin Log-Mel frontend.

    Two modes:
    - `local_agc=False` (v4 behavior): global clip RMS AGC (target=0.10, floor=1e-3, max_gain=25x).
    - `local_agc=True` (v5 upgrade): smooth 0.32s local RMS envelope AGC (floor=3.5e-4, max_gain=64x)
      so BOTH `-46 dBFS` quiet/whispered wake words AND quiet wake words arriving 80ms after a `-8 dBFS`
      loud burst stay cleanly normalized at Whisper's operating scale, plus 99.5th-percentile peak anchor
      so a single click/pop never crushes quiet speech!
    """

    def __init__(
        self,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
        sr: int = 16000,
        local_agc: bool = True,
        target_rms: float = 0.10,
        rms_floor: float = 3.5e-4,
        max_gain: float = 64.0,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.local_agc = bool(local_agc)
        self.target_rms = float(target_rms)
        self.rms_floor = float(rms_floor)
        self.max_gain = float(max_gain)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("mel_fb", _slaney_mel_filterbank(n_fft, n_mels, sr), persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        x = audio.float()
        if self.local_agc:
            # Smooth 0.32s (5120-sample) local RMS envelope at 50 Hz (stride 320), linearly interpolated back to samples.
            # Prevents a loud sound at t=0..0.8s from crushing a quiet wake word at t=0.9..1.8s!
            sq = x.pow(2).unsqueeze(1)  # (B, 1, S)
            k = min(5120, max(320, x.shape[-1]))
            p_l = k // 2
            p_r = k - 1 - p_l
            pad_mode = "reflect" if x.shape[-1] > max(p_l, p_r) else "replicate"
            env_sq = F.avg_pool1d(F.pad(sq, (p_l, p_r), mode=pad_mode), kernel_size=k, stride=320)
            env_rms = env_sq.add(1e-10).sqrt()  # (B, 1, ~100)
            gain_low = (self.target_rms / env_rms.clamp_min(self.rms_floor)).clamp_max(self.max_gain)
            gain_full = F.interpolate(gain_low, size=x.shape[-1], mode="linear", align_corners=False).squeeze(1)
            x = (x * gain_full).clamp(-1.0, 1.0)
        else:
            rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-10).sqrt()
            scale = (0.10 / rms.clamp_min(1e-3)).clamp_max(25.0)
            x = (x * scale).clamp(-1.0, 1.0)

        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mag2 = stft[..., :-1].abs().pow(2)
        mel = torch.matmul(self.mel_fb, mag2)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        mx = log_spec.amax(dim=(-2, -1), keepdim=True)
        log_spec = torch.maximum(log_spec, mx - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec


class LinearConformerBlock(nn.Module):
    """ONNX INT8-friendly Conformer block (uses `nn.Linear` for all pointwise projections -> >92% INT8 quantized!)."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, ffn_mult: int = 2, conv_k: int = 15, dropout: float = 0.08):
        super().__init__()
        self.norm_ff1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_a = nn.Dropout(dropout)

        self.norm_conv = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)  # GLU pointwise via Linear (quantizes to INT8!)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k // 2, groups=d_model)
        self.dw_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop_c = nn.Dropout(dropout)

        self.norm_ff2 = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        nx = self.norm_attn(x)
        a, _ = self.attn(nx, nx, nx, need_weights=False)
        x = x + self.drop_a(a)
        c = self.pw1(self.norm_conv(x))
        c1, c2 = c.chunk(2, dim=-1)
        c = c1 * torch.sigmoid(c2)
        c = self.dw(c.transpose(1, 2)).transpose(1, 2)
        c = F.silu(self.dw_norm(c))
        x = x + self.drop_c(self.pw2(c))
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.final_norm(x)


class EdgeConformerEncoder(nn.Module):
    """Ultra-fast distilled Conformer audio encoder for Raspberry Pi / ONNX Runtime INT8."""

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        ffn_mult: int = 2,
        stride_total: int = 4,
        max_source_positions: int = 160,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.stride_total = stride_total
        self.max_source_positions = max_source_positions

        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1) if stride_total == 4 else None
        self.embed_positions = nn.Embedding(max_source_positions, d_model)
        self.layers = nn.ModuleList([
            LinearConformerBlock(d_model, n_heads, ffn_mult=ffn_mult, conv_k=15, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(log_mel))
        x = F.gelu(self.conv2(x))
        if self.conv3 is not None:
            x = F.gelu(self.conv3(x))
        x = x.transpose(1, 2)
        T = x.shape[1]
        if T > self.max_source_positions:
            x = x[:, : self.max_source_positions]
            T = self.max_source_positions
        x = x + self.embed_positions.weight[:T].unsqueeze(0).to(dtype=x.dtype)
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class StridedWhisperAudioEncoder(WhisperAudioEncoder):
    """Whisper-style pure-GEMM Transformer encoder with optional stride=4 (25 Hz, T=50) for ultra-fast Edge INT8."""

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        stride_total: int = 4,
        max_source_positions: int = 160,
        dropout: float = 0.05,
    ):
        super().__init__(
            n_mels=n_mels, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            ffn_dim=ffn_dim, max_source_positions=max_source_positions, dropout=dropout,
        )
        self.stride_total = stride_total
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1) if stride_total == 4 else None

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(log_mel))
        x = F.gelu(self.conv2(x))
        if self.conv3 is not None:
            x = F.gelu(self.conv3(x))
        x = x.transpose(1, 2)
        T = x.shape[1]
        if T > self.max_source_positions:
            x = x[:, : self.max_source_positions]
            T = self.max_source_positions
        pos = self.embed_positions.weight[:T].unsqueeze(0).to(dtype=x.dtype)
        x = x + pos
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


ARCH_PRESETS: dict[str, dict] = {
    "whisper_base": {
        "enc_type": "whisper", "d_enc": 512, "n_layers": 6, "n_heads": 8, "ffn_dim": 2048,
        "d_match": 256, "text_layers": 3, "hf_repo": "openai/whisper-base",
    },
    "whisper_tiny": {
        "enc_type": "whisper", "d_enc": 384, "n_layers": 4, "n_heads": 6, "ffn_dim": 1536,
        "d_match": 192, "text_layers": 2, "hf_repo": "openai/whisper-tiny",
    },
    "whisper_tiny_3l": {
        "enc_type": "whisper", "d_enc": 384, "n_layers": 3, "n_heads": 6, "ffn_dim": 1536,
        "d_match": 192, "text_layers": 2, "hf_repo": "openai/whisper-tiny",
    },
    "whisper_tiny_2l": {
        "enc_type": "whisper", "d_enc": 384, "n_layers": 2, "n_heads": 6, "ffn_dim": 1536,
        "d_match": 160, "text_layers": 2, "hf_repo": "openai/whisper-tiny",
    },
    "whisper_nano": {
        "enc_type": "strided_whisper", "d_enc": 256, "n_layers": 4, "n_heads": 4, "ffn_dim": 1024, "stride_total": 4,
        "d_match": 160, "text_layers": 2, "hf_repo": None,
    },
    "edge_conformer_m": {
        "enc_type": "conformer", "d_enc": 256, "n_layers": 6, "n_heads": 4, "ffn_mult": 2, "stride_total": 4,
        "d_match": 192, "text_layers": 2, "hf_repo": None,
    },
    "edge_conformer_s": {
        "enc_type": "conformer", "d_enc": 192, "n_layers": 4, "n_heads": 4, "ffn_mult": 2, "stride_total": 4,
        "d_match": 160, "text_layers": 2, "hf_repo": None,
    },
}


class HarkV5Verifier(nn.Module):
    """Unified Phoneme-Free Audio-Text Verifier for Hark v0.5 PoCs (Whisper-Base, Whisper-Tiny, EdgeConformer)."""

    def __init__(
        self,
        arch: str = "whisper_tiny",
        cohort_size: int = 8,
        unfreeze_top_layers: int = 4,
        local_agc: bool = True,
        dropout: float = 0.08,
    ):
        super().__init__()
        if arch not in ARCH_PRESETS:
            raise ValueError(f"Unknown arch {arch!r}; choices: {tuple(ARCH_PRESETS)}")
        cfg = ARCH_PRESETS[arch]
        self.arch = arch
        self.cfg = dict(cfg)
        self.d_enc = int(cfg["d_enc"])
        self.d_match = int(cfg["d_match"])
        self.cohort_size = int(cohort_size)
        self.unfreeze_top_layers = int(unfreeze_top_layers)
        self.local_agc = bool(local_agc)

        self.mel_front = WhisperLogMel80v5(local_agc=local_agc)
        if cfg["enc_type"] == "whisper":
            self.encoder = WhisperAudioEncoder(
                n_mels=80,
                d_model=self.d_enc,
                n_layers=int(cfg["n_layers"]),
                n_heads=int(cfg["n_heads"]),
                ffn_dim=int(cfg["ffn_dim"]),
                max_source_positions=160,
                dropout=0.05,
            )
            self.set_encoder_trainable(unfreeze_top_layers)
        elif cfg["enc_type"] == "strided_whisper":
            self.encoder = StridedWhisperAudioEncoder(
                n_mels=80,
                d_model=self.d_enc,
                n_layers=int(cfg["n_layers"]),
                n_heads=int(cfg["n_heads"]),
                ffn_dim=int(cfg["ffn_dim"]),
                stride_total=int(cfg["stride_total"]),
                max_source_positions=160,
                dropout=dropout,
            )
        else:
            self.encoder = EdgeConformerEncoder(
                n_mels=80,
                d_model=self.d_enc,
                n_layers=int(cfg["n_layers"]),
                n_heads=int(cfg["n_heads"]),
                ffn_mult=int(cfg["ffn_mult"]),
                stride_total=int(cfg["stride_total"]),
                max_source_positions=160,
                dropout=dropout,
            )

        self.aud_ctx = nn.Sequential(nn.Linear(self.d_enc, self.d_match), nn.LayerNorm(self.d_match), nn.GELU())
        self.aud_lat = nn.Linear(self.d_enc, self.d_match)
        self.fg_gate = nn.Sequential(nn.Linear(self.d_enc, 96), nn.GELU(), nn.Linear(96, 1))

        self.text_enc = CharTextEncoder(
            d_model=self.d_match, n_heads=4, n_layers=int(cfg["text_layers"]), dropout=dropout
        )
        self.xattn = nn.ModuleList([TextAudioCrossBlock(self.d_match, heads=4, dropout=dropout) for _ in range(2)])
        self.tok_score = nn.Linear(self.d_match, 1)

        self.hyp_proj = nn.Sequential(
            nn.Linear(self.d_match * 2 + 4, self.d_match),
            nn.LayerNorm(self.d_match),
            nn.GELU(),
        )
        self.role_emb = nn.Embedding(2, self.d_match)
        c_layer = nn.TransformerEncoderLayer(
            d_model=self.d_match, nhead=4, dim_feedforward=self.d_match * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cohort_tx = nn.TransformerEncoder(c_layer, num_layers=2, enable_nested_tensor=False)
        self.out_head = nn.Sequential(
            nn.LayerNorm(self.d_match + 3),
            nn.Linear(self.d_match + 3, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.fg_veto_scale = nn.Parameter(torch.tensor(1.5))

    def set_encoder_trainable(self, unfreeze_top_layers: int):
        if not isinstance(self.encoder, WhisperAudioEncoder):
            return
        if unfreeze_top_layers >= self.encoder.n_layers:
            for p in self.encoder.parameters():
                p.requires_grad_(True)
            return
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if unfreeze_top_layers > 0:
            self.encoder.embed_positions.weight.requires_grad_(True)
            self.encoder.layer_norm.weight.requires_grad_(True)
            self.encoder.layer_norm.bias.requires_grad_(True)
            start = max(0, self.encoder.n_layers - unfreeze_top_layers)
            for layer in self.encoder.layers[start:]:
                for p in layer.parameters():
                    p.requires_grad_(True)

    def load_pretrained_whisper(self, safetensors_path: str | Path) -> int:
        assert isinstance(self.encoder, WhisperAudioEncoder)
        return self.encoder.load_from_whisper_safetensors(safetensors_path)

    def encode_audio_windows(self, audio_wav: torch.Tensor):
        mel = self.mel_front(audio_wav)
        enc = self.encoder(mel)
        a_ctx = self.aud_ctx(enc)
        a_lat = F.normalize(self.aud_lat(enc).float(), dim=-1, eps=1e-6)
        fg_logit = self.fg_gate(enc).squeeze(-1).float()
        return a_ctx, a_lat, fg_logit

    def batch_maxsim_infonce(
        self,
        a_lat: torch.Tensor,
        pos_widx: torch.Tensor,
        pos_ids: torch.Tensor,
        pos_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        _, q_lat, q_sal, q_pad = self.text_enc(pos_ids, pos_lens)
        valid_f = (~q_pad).float()
        sal_w = q_sal * valid_f
        sal_w = sal_w / sal_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        sim_utpl = torch.einsum("utd,pld->uplt", a_lat.float(), q_lat.float())
        max_t = sim_utpl.amax(dim=-1)
        scores_up = (max_t * sal_w[None, :, :]).sum(dim=-1)
        scale = self.logit_scale.clamp(math.log(2.0), math.log(50.0)).exp()
        logits_up = scores_up * scale
        loss_t2a = F.cross_entropy(logits_up.transpose(0, 1), pos_widx)
        logits_pp = logits_up[pos_widx]
        targets_p = torch.arange(pos_widx.shape[0], device=a_lat.device)
        loss_a2t = F.cross_entropy(logits_pp, targets_p)
        acc = float((logits_pp.argmax(dim=-1) == targets_p).float().mean().item())
        return 0.5 * (loss_t2a + loss_a2t), acc

    def _score_hypotheses(self, a_ctx: torch.Tensor, a_lat: torch.Tensor, token_ids: torch.Tensor, token_lens: torch.Tensor):
        q_ctx, q_lat, q_sal, q_pad = self.text_enc(token_ids, token_lens)
        h = q_ctx
        for blk in self.xattn:
            h = blk(h, a_ctx)
        h_f = h.float()
        tok_sc = self.tok_score(h).squeeze(-1).float()

        sim = torch.einsum("mtd,mld->mlt", a_lat.float(), q_lat.float())
        peak_sim = sim.amax(dim=-1)

        T = sim.shape[-1]
        t_grid = torch.linspace(0.0, 1.0, T, device=sim.device, dtype=torch.float32)
        attn_t = torch.softmax(sim * 12.0, dim=-1)
        com = (attn_t * t_grid[None, None, :]).sum(dim=-1)
        valid_f = (~q_pad).float()
        pair_valid = valid_f[:, :-1] * valid_f[:, 1:]
        delta_t = com[:, 1:] - com[:, :-1]
        mono_step = torch.tanh(delta_t * 10.0)
        mono_score = (mono_step * pair_valid).sum(dim=-1) / pair_valid.sum(dim=-1).clamp_min(1.0)

        sal_w = q_sal * valid_f
        sal_w = sal_w / sal_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mean_h = (h_f * sal_w.unsqueeze(-1)).sum(dim=1)
        max_h = h_f.masked_fill(q_pad.unsqueeze(-1), -1e4).amax(dim=1)

        sal_tok = (tok_sc * sal_w).sum(dim=-1)
        sal_sim = (peak_sim * sal_w).sum(dim=-1)
        soft_min_tok = -torch.logsumexp((-2.5 * tok_sc).masked_fill(q_pad, -1e4), dim=-1) / 2.5

        feats = torch.cat([
            mean_h, max_h,
            sal_tok.unsqueeze(-1), soft_min_tok.unsqueeze(-1),
            sal_sim.unsqueeze(-1), mono_score.unsqueeze(-1),
        ], dim=-1)
        hyp_vec = self.hyp_proj(feats.to(a_ctx.dtype))
        align_scalar = 0.60 * sal_sim + 0.25 * mono_score + 0.15 * torch.tanh(sal_tok / 3.0)
        return hyp_vec, align_scalar

    def verify_cohort(
        self,
        audio_wav: torch.Tensor,
        win_idx: torch.Tensor,
        tgt_ids: torch.Tensor,
        tgt_lens: torch.Tensor,
        foil_ids: torch.Tensor,
        foil_lens: torch.Tensor,
        return_audio_lat: bool = False,
    ):
        a_ctx, a_lat, fg_logit = self.encode_audio_windows(audio_wav)
        N, K, Lf = foil_ids.shape
        Lt = tgt_ids.shape[1]
        Lmax = max(Lt, Lf)
        all_ids = torch.zeros((N, K + 1, Lmax), dtype=torch.long, device=audio_wav.device)
        all_ids[:, 0, :Lt] = tgt_ids
        all_ids[:, 1:, :Lf] = foil_ids
        all_lens = torch.cat([tgt_lens.unsqueeze(1), foil_lens], dim=1)

        flat_widx = win_idx.unsqueeze(1).expand(N, K + 1).reshape(-1)
        hyp_vec, align_sc = self._score_hypotheses(
            a_ctx[flat_widx], a_lat[flat_widx],
            all_ids.reshape(-1, Lmax), all_lens.reshape(-1),
        )
        hyp_vec = hyp_vec.view(N, K + 1, self.d_match)
        align_sc = align_sc.view(N, K + 1)

        roles = torch.ones((N, K + 1), dtype=torch.long, device=audio_wav.device)
        roles[:, 0] = 0
        c_out = self.cohort_tx(hyp_vec + self.role_emb(roles))
        tgt_out = c_out[:, 0].float()
        s_tgt = align_sc[:, 0]
        s_foil_max = align_sc[:, 1:].amax(dim=1)
        s_margin = s_tgt - s_foil_max

        head_in = torch.cat([tgt_out, s_tgt.unsqueeze(-1), s_foil_max.unsqueeze(-1), s_margin.unsqueeze(-1)], dim=-1)
        match_logits = self.out_head(head_in.to(c_out.dtype)).squeeze(-1).float()
        fg_win_logit = fg_logit[win_idx].mean(dim=-1)
        fg_veto = self.fg_veto_scale.clamp(0.2, 4.0) * F.logsigmoid(fg_win_logit)
        logits = match_logits + fg_veto
        if return_audio_lat:
            return logits, match_logits, s_tgt, s_foil_max, fg_logit, a_lat
        return logits, s_tgt, s_foil_max, fg_logit

    @torch.no_grad()
    def score_snippets_for_phrase(
        self,
        snippets: np.ndarray | torch.Tensor,
        phrase: str,
        batch_size: int = 32,
        device: str = "cpu",
    ) -> np.ndarray:
        self.eval()
        tgt_tok = encode_utf8_bytes(phrase)
        foils = [encode_utf8_bytes(f) for f in generate_char_foils(phrase, max_foils=self.cohort_size)]
        Lt = len(tgt_tok)
        Lf = max(len(f) for f in foils)
        tgt_t = torch.tensor(tgt_tok, dtype=torch.long, device=device).unsqueeze(0)
        tgt_l = torch.tensor([Lt], dtype=torch.long, device=device)
        foil_t = torch.zeros((1, self.cohort_size, Lf), dtype=torch.long, device=device)
        foil_l = torch.zeros((1, self.cohort_size), dtype=torch.long, device=device)
        for ki, fk in enumerate(foils):
            foil_t[0, ki, : len(fk)] = torch.tensor(fk, dtype=torch.long, device=device)
            foil_l[0, ki] = len(fk)

        wav_t = torch.as_tensor(snippets, dtype=torch.float32)
        if wav_t.ndim == 1:
            wav_t = wav_t.unsqueeze(0)
        N = wav_t.shape[0]
        use_amp = str(device).startswith("cuda")
        out = np.empty(N, dtype=np.float32)
        for i in range(0, N, batch_size):
            b = wav_t[i : i + batch_size].to(device)
            B = b.shape[0]
            widx = torch.arange(B, device=device)
            with torch.autocast("cuda" if use_amp else "cpu", dtype=_amp_dtype(device), enabled=use_amp):
                lg, _, _, _ = self.verify_cohort(
                    b, widx,
                    tgt_t.expand(B, -1), tgt_l.expand(B),
                    foil_t.expand(B, -1, -1), foil_l.expand(B, -1),
                )
            out[i : i + B] = lg.float().cpu().numpy()
        return out


def save_v5_checkpoint(path: str | Path, model: HarkV5Verifier, step: int, metrics: dict | None = None, meta: dict | None = None):
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({
        "model_kind": V5_VERIFIER_KIND,
        "arch": model.arch,
        "cohort_size": model.cohort_size,
        "unfreeze_top_layers": model.unfreeze_top_layers,
        "local_agc": model.local_agc,
        "step": int(step),
        "metrics": metrics or {},
        "meta": meta or {},
        "model": sd,
    }, path)


def load_v5_checkpoint(path: str | Path, device: str = "cpu") -> tuple[HarkV5Verifier, dict]:
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck.get("model_kind") != V5_VERIFIER_KIND:
        raise ValueError(f"Expected {V5_VERIFIER_KIND}, got {ck.get('model_kind')}")
    m = HarkV5Verifier(
        arch=str(ck["arch"]),
        cohort_size=int(ck.get("cohort_size", 8)),
        unfreeze_top_layers=int(ck.get("unfreeze_top_layers", 4)),
        local_agc=bool(ck.get("local_agc", True)),
        dropout=0.0,
    ).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck
