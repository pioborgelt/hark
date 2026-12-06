"""Export Zero-PyTorch Production Release Bundle for Hark v0.5 (`scripts/export_v5_release.py`).

Produces a self-contained, 0%-PyTorch deployment folder containing:
  1. `hark_v5_stage2_audio_int8.onnx`   (~25.8 MB Pure-ONNX Dynamic INT8 Stage-2 verifier)
  2. `hark_v5_stage2_text.onnx`         (~1.5 MB UTF-8 byte text encoder ONNX)
  3. `hark_esp_v5_h208_int8.bin`        (~543 KB folded INT8 ESP32-S3 encoder)
  4. `hark_esp_v5_h208_compiler.onnx`   (~1.5 MB zero-PyTorch HKWPv5 query compiler)
  5. `hark_esp_v5_h208_bg_bank.npz`     (precomputed INT8 calibration frames for zero-shot Z-calibration)
  6. `hark_esp_v5_h144_int8.bin`        (~263 KB ultra-light folded INT8 ESP32-S3 encoder)
  7. `hark_esp_v5_h144_compiler.onnx`   (~1.5 MB zero-PyTorch HKWPv5 query compiler)
  8. `hark_esp_v5_h144_bg_bank.npz`     (precomputed INT8 calibration frames)
  9. `manifest.json`                    (SHA256 checksums, hardware metrics, 100% open licenses)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F

from hark.v5_esp_model import (
    BOS_ID,
    EOS_ID,
    HarkEspV5Encoder,
    load_esp_v5_checkpoint,
)
from hark.v5_runtime import ESP5_BIN_MAGIC, load_esp_v5_bin, quantize_unit_to_int8_np
from hark.v5_stage2_models import HarkV5Verifier, load_v5_checkpoint


def _mha_onnx_safe(
    mha: nn.MultiheadAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """100% dynamic-shape ONNX-safe MultiheadAttention using exact weights of `nn.MultiheadAttention`."""
    n_heads = mha.num_heads
    head_dim = mha.embed_dim // n_heads
    w_q, w_k, w_v = mha.in_proj_weight.chunk(3, dim=0)
    if mha.in_proj_bias is not None:
        b_q, b_k, b_v = mha.in_proj_bias.chunk(3, dim=0)
    else:
        b_q = b_k = b_v = None
    Q = F.linear(q, w_q, b_q).unflatten(-1, (n_heads, head_dim)).transpose(1, 2)
    K = F.linear(k, w_k, b_k).unflatten(-1, (n_heads, head_dim)).transpose(1, 2)
    V = F.linear(v, w_v, b_v).unflatten(-1, (n_heads, head_dim)).transpose(1, 2)
    attn = torch.matmul(Q, K.transpose(-2, -1)) * (float(head_dim) ** -0.5)
    if key_padding_mask is not None:
        attn = attn.masked_fill(key_padding_mask[:, None, None, :], -1e9)
    probs = torch.softmax(attn, dim=-1)
    out = torch.matmul(probs, V).transpose(1, 2).flatten(2)
    return mha.out_proj(out)


def _tx_onnx_safe(
    tx: nn.TransformerEncoder,
    x: torch.Tensor,
    src_key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ONNX-safe forward for `nn.TransformerEncoder(norm_first=True, activation='gelu')`."""
    for layer in tx.layers:
        if layer.norm_first:
            h = layer.norm1(x)
            x = x + _mha_onnx_safe(layer.self_attn, h, h, h, key_padding_mask=src_key_padding_mask)
            h2 = layer.norm2(x)
            x = x + layer.linear2(F.gelu(layer.linear1(h2)))
        else:
            x = layer.norm1(x + _mha_onnx_safe(layer.self_attn, x, x, x, key_padding_mask=src_key_padding_mask))
            x = layer.norm2(x + layer.linear2(F.gelu(layer.linear1(x))))
    if tx.norm is not None:
        x = tx.norm(x)
    return x


def _char_text_enc_onnx_safe(text_enc: nn.Module, token_ids: torch.Tensor, lengths: torch.Tensor):
    L = token_ids.shape[1]
    pos = torch.arange(L, device=token_ids.device).clamp_max(79)
    x = text_enc.emb(token_ids) + text_enc.pos_emb(pos)[None, :, :]
    pad_mask = torch.arange(L, device=token_ids.device)[None, :] >= lengths[:, None]
    valid = (~pad_mask).unsqueeze(-1).to(x.dtype)

    xt = (x * valid).transpose(1, 2)
    c = torch.cat([F.silu(text_enc.conv3(xt)), F.silu(text_enc.conv5(xt))], dim=1).transpose(1, 2)
    x = text_enc.conv_norm(x + c) * valid
    x = text_enc.out_norm(_tx_onnx_safe(text_enc.tx, x, src_key_padding_mask=pad_mask)) * valid
    q_lat = F.normalize(text_enc.to_lat(x).float(), dim=-1, eps=1e-6)
    sal_logits = text_enc.to_sal(x).squeeze(-1).float().masked_fill(pad_mask, -1e4)
    q_sal = torch.softmax(sal_logits, dim=-1)
    return x, q_lat, q_sal, pad_mask


class Stage2TextOnnxWrapper(nn.Module):
    def __init__(self, verifier: HarkV5Verifier):
        super().__init__()
        self.text_enc = verifier.text_enc

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor):
        return _char_text_enc_onnx_safe(self.text_enc, token_ids, lengths)


class Stage2AudioOnnxWrapper(nn.Module):
    """100% dynamic-shape ONNX Stage-2 Scorer matching `HarkV5Verifier.score_with_foils` bit-for-bit."""

    def __init__(self, verifier: HarkV5Verifier):
        super().__init__()
        self.v = verifier

    def forward(
        self,
        log_mel: torch.Tensor,   # (1, 80, T_mel)
        q_ctx: torch.Tensor,     # (K+1, L, D)
        q_lat: torch.Tensor,     # (K+1, L, D)
        q_sal: torch.Tensor,     # (K+1, L)
        q_pad: torch.Tensor,     # (K+1, L) bool
    ) -> torch.Tensor:
        enc = self.v.encoder(log_mel)
        a_ctx = self.v.aud_ctx(enc)
        a_lat = F.normalize(self.v.aud_lat(enc), dim=-1, eps=1e-6)
        fg_logit = self.v.fg_gate(enc).squeeze(-1)

        M = q_ctx.shape[0]
        a_ctx_m = a_ctx.expand(M, -1, -1)
        a_lat_m = a_lat.expand(M, -1, -1)

        h = q_ctx
        for blk in self.v.xattn:
            qn = blk.q_norm(h)
            kvn = blk.kv_norm(a_ctx_m)
            h = h + _mha_onnx_safe(blk.xattn, qn, kvn, kvn)
            h = h + blk.ffn(blk.ffn_norm(h))
        tok_sc = self.v.tok_score(h).squeeze(-1)

        sim = torch.bmm(q_lat, a_lat_m.transpose(1, 2))
        peak_sim = sim.amax(dim=-1)

        t_idx = torch.arange(sim.shape[-1], device=sim.device, dtype=sim.dtype)
        t_grid = t_idx / t_idx[-1].clamp_min(1.0)
        attn_t = torch.softmax(sim * 12.0, dim=-1)
        com = (attn_t * t_grid[None, None, :]).sum(dim=-1)
        valid_f = (~q_pad).to(sim.dtype)
        pair_valid = valid_f[:, :-1] * valid_f[:, 1:]
        delta_t = com[:, 1:] - com[:, :-1]
        mono_step = torch.tanh(delta_t * 10.0)
        mono_score = (mono_step * pair_valid).sum(dim=-1) / pair_valid.sum(dim=-1).clamp_min(1.0)

        sal_w = q_sal * valid_f
        sal_w = sal_w / sal_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mean_h = (h * sal_w.unsqueeze(-1)).sum(dim=1)
        max_h = h.masked_fill(q_pad.unsqueeze(-1), -1e4).amax(dim=1)

        sal_tok = (tok_sc * sal_w).sum(dim=-1)
        sal_sim = (peak_sim * sal_w).sum(dim=-1)
        soft_min_tok = -torch.logsumexp((-2.5 * tok_sc).masked_fill(q_pad, -1e4), dim=-1) / 2.5

        feats = torch.cat([
            mean_h,
            max_h,
            sal_tok.unsqueeze(-1),
            soft_min_tok.unsqueeze(-1),
            sal_sim.unsqueeze(-1),
            mono_score.unsqueeze(-1),
        ], dim=-1)
        hyp_vec = self.v.hyp_proj(feats).unsqueeze(0)
        align_sc = (0.60 * sal_sim + 0.25 * mono_score + 0.15 * torch.tanh(sal_tok / 3.0)).unsqueeze(0)

        # Dynamic role indices: [0, 1, 1, ..., 1] of length M
        roles = (torch.arange(M, device=log_mel.device) > 0).to(torch.long).unsqueeze(0)
        c_out = _tx_onnx_safe(self.v.cohort_tx, hyp_vec + self.v.role_emb(roles))
        tgt_out = c_out[:, 0]
        s_tgt = align_sc[:, 0]
        s_foil_max = align_sc[:, 1:].amax(dim=1)
        s_margin = s_tgt - s_foil_max

        head_in = torch.cat([tgt_out, s_tgt.unsqueeze(-1), s_foil_max.unsqueeze(-1), s_margin.unsqueeze(-1)], dim=-1)
        match_logit = self.v.out_head(head_in).squeeze(-1)
        fg_win = fg_logit.mean(dim=-1)
        fg_veto = self.v.fg_veto_scale.clamp(0.2, 4.0) * F.logsigmoid(fg_win)
        return match_logit + fg_veto


class EspV5CompilerOnnxWrapper(nn.Module):
    def __init__(self, compiler: nn.Module):
        super().__init__()
        self.compiler = compiler

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor):
        x, _, _, pad_mask = _char_text_enc_onnx_safe(self.compiler.text_enc, token_ids, lengths)
        is_special = (token_ids == BOS_ID) | (token_ids == EOS_ID) | pad_mask
        all_masked = is_special.all(dim=-1, keepdim=True)
        char_mask = (all_masked & pad_mask) | ((~all_masked) & is_special)
        valid = (~char_mask).float()

        raw_q = self.compiler.to_esp_lat(x)
        q_lat = F.normalize(raw_q.float(), dim=-1, eps=1e-6) * valid.unsqueeze(-1)
        raw_sal = self.compiler.to_esp_sal(x).squeeze(-1).float()
        if getattr(self.compiler, "sal_cap", 0.0) > 0.0:
            raw_sal = float(self.compiler.sal_cap) * torch.tanh(raw_sal)
        sal_lg = raw_sal.masked_fill(char_mask, -1e4)
        q_sal = torch.softmax(sal_lg, dim=-1) * valid
        q_sal = q_sal / q_sal.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return q_lat, q_sal


def serialize_esp_v5_bin(esp: HarkEspV5Encoder) -> tuple[bytes, dict]:
    bundle = esp.export_folded_int8_bundle()
    blob = bytearray()
    blob.extend(ESP5_BIN_MAGIC)
    layers = bundle["layers"]
    blob.extend(
        struct.pack(
            "<HHHHHff",
            50,
            bundle["bins"],
            bundle["hidden"],
            bundle["lat_dim"],
            len(layers),
            bundle["fg_veto_scale"],
            bundle["null_weight"],
        )
    )
    blob.extend(np.ascontiguousarray(bundle["null_s8"], dtype=np.int8).tobytes())
    while len(blob) % 4 != 0:
        blob.append(0)
    for lyr in layers:
        w = lyr["weight_int8"].detach().cpu().numpy()
        sc = lyr["weight_scales_fp32"].detach().cpu().numpy()
        bi = lyr["bias_fp32"].detach().cpu().numpy()
        blob.extend(struct.pack("<HHHHHH", w.shape[0], w.shape[1], w.shape[2], lyr["groups"], lyr["dilation"], lyr["kernel_size"]))
        blob.extend(w.tobytes())
        while len(blob) % 4 != 0:
            blob.append(0)
        blob.extend(sc.tobytes())
        blob.extend(bi.tobytes())
    return bytes(blob), bundle


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def export_stage2_onnx(s2_ckpt: str | Path, out_dir: Path) -> dict:
    s2, ck = load_v5_checkpoint(s2_ckpt, device="cpu")
    s2.eval()

    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        # 1. Export Stage-2 Text Encoder ONNX (FP32, ~1.5 MB)
        text_wrap = Stage2TextOnnxWrapper(s2).eval()
        dummy_ids = torch.randint(32, 122, (9, 14), dtype=torch.long)
        dummy_ids[:, 0] = 256
        dummy_ids[:, -1] = 257
        dummy_lens = torch.full((9,), 14, dtype=torch.long)
        text_onnx = out_dir / "hark_v5_stage2_text.onnx"
        torch.onnx.export(
            text_wrap,
            (dummy_ids, dummy_lens),
            str(text_onnx),
            input_names=["token_ids", "lengths"],
            output_names=["q_ctx", "q_lat", "q_sal", "q_pad"],
            dynamic_axes={
                "token_ids": {0: "cohort", 1: "seq"},
                "lengths": {0: "cohort"},
                "q_ctx": {0: "cohort", 1: "seq"},
                "q_lat": {0: "cohort", 1: "seq"},
                "q_sal": {0: "cohort", 1: "seq"},
                "q_pad": {0: "cohort", 1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )

        # 2. Export Stage-2 Audio Verifier ONNX + Dynamic INT8 Quantization (~25.8 MB!)
        audio_wrap = Stage2AudioOnnxWrapper(s2).eval()
        q_ctx, q_lat, q_sal, q_pad = text_wrap(dummy_ids, dummy_lens)
        dummy_mel = torch.randn(1, 80, 200, dtype=torch.float32)
        fp32_onnx = out_dir / "_tmp_stage2_audio_fp32.onnx"
        int8_onnx = out_dir / "hark_v5_stage2_audio_int8.onnx"
        torch.onnx.export(
            audio_wrap,
            (dummy_mel, q_ctx, q_lat, q_sal, q_pad),
            str(fp32_onnx),
            input_names=["log_mel", "q_ctx", "q_lat", "q_sal", "q_pad"],
            output_names=["match_logit"],
            dynamic_axes={
                "log_mel": {0: "batch", 2: "frames"},
                "q_ctx": {0: "cohort", 1: "seq"},
                "q_lat": {0: "cohort", 1: "seq"},
                "q_sal": {0: "cohort", 1: "seq"},
                "q_pad": {0: "cohort", 1: "seq"},
                "match_logit": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    fp32_onnx.unlink(missing_ok=True)
    return {
        "arch": ck.get("arch", "whisper_base"),
        "cohort_size": int(s2.cohort_size),
        "local_agc": bool(s2.local_agc),
        "step": int(ck.get("step", 0)),
        "audio_int8_onnx": {"file": int8_onnx.name, "bytes": int8_onnx.stat().st_size, "sha256": _sha256(int8_onnx)},
        "text_onnx": {"file": text_onnx.name, "bytes": text_onnx.stat().st_size, "sha256": _sha256(text_onnx)},
    }


@torch.no_grad()
def export_esp_profile(
    profile: str,
    esp_ckpt: str | Path,
    out_dir: Path,
    cal_audio: np.ndarray | None = None,
) -> dict:
    esp, comp, ck = load_esp_v5_checkpoint(esp_ckpt, device="cpu", simulate_int8=False)
    esp.eval()
    comp.eval()

    # 1. Folded INT8 ESP32-S3 Binary (`HKEV5I8`)
    bin_bytes, bundle = serialize_esp_v5_bin(esp)
    bin_path = out_dir / f"hark_esp_v5_{profile}_int8.bin"
    bin_path.write_bytes(bin_bytes)

    # 2. Zero-PyTorch Query Compiler ONNX (`~1.5 MB`)
    c_wrap = EspV5CompilerOnnxWrapper(comp).eval()
    dummy_ids = torch.tensor([[256, 104, 101, 121, 32, 104, 97, 114, 107, 257]], dtype=torch.long)
    dummy_lens = torch.tensor([10], dtype=torch.long)
    comp_onnx = out_dir / f"hark_esp_v5_{profile}_compiler.onnx"
    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.onnx.export(
            c_wrap,
            (dummy_ids, dummy_lens),
            str(comp_onnx),
            input_names=["token_ids", "lengths"],
            output_names=["q_lat", "q_sal"],
            dynamic_axes={
                "token_ids": {0: "batch", 1: "seq"},
                "lengths": {0: "batch"},
                "q_lat": {0: "batch", 1: "seq"},
                "q_sal": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)

    # 3. Precompute compact INT8 background calibration bank (`h_s8 (T,128)`, `fg (T,)`)
    bg_info = None
    if cal_audio is not None and len(cal_audio) > 16000:
        from hark.v5_runtime import NumpyEspV5Stream

        stream = NumpyEspV5Stream(load_esp_v5_bin(bin_path))
        # Stream in 60s chunks (bit-exact to ESP32-S3!)
        hs, fgs = [], []
        hop, win = stream.hop, stream.win
        total_f = 1 + max(0, (len(cal_audio) - win) // hop)
        step_f = 60 * 50
        for f0 in range(0, total_f, step_f):
            f1 = min(total_f, f0 + step_f)
            s0 = f0 * hop
            s1 = s0 + (f1 - f0 - 1) * hop + win
            lat, fg = stream.encode(stream.features(cal_audio[s0:s1]))
            hs.append(quantize_unit_to_int8_np(lat))
            fgs.append(fg)
        h_s8 = np.concatenate(hs, axis=0)
        fg_arr = np.concatenate(fgs, axis=0)
        bg_path = out_dir / f"hark_esp_v5_{profile}_bg_bank.npz"
        np.savez_compressed(bg_path, h_s8=h_s8, fg=fg_arr.astype(np.float16))
        bg_info = {"file": bg_path.name, "frames": int(len(h_s8)), "seconds": round(len(h_s8) * 0.02, 1), "bytes": bg_path.stat().st_size, "sha256": _sha256(bg_path)}

    return {
        "profile": profile,
        "frontend": ck.get("frontend", "causal_logmel_norm48"),
        "hidden": int(bundle["hidden"]),
        "layers": len(bundle["dilations"]),
        "step": int(ck.get("step", 0)),
        "int8_flash_kb": round(len(bin_bytes) / 1024.0, 1),
        "sram_kb": round(bundle["sram_ringbuffer_state_bytes"] / 1024.0, 1),
        "mmacs_per_sec": bundle["mmacs_per_sec"],
        "bin": {"file": bin_path.name, "bytes": len(bin_bytes), "sha256": _sha256(bin_path)},
        "compiler_onnx": {"file": comp_onnx.name, "bytes": comp_onnx.stat().st_size, "sha256": _sha256(comp_onnx)},
        "bg_bank": bg_info,
    }


def _load_default_cal_audio(cache_dir: Path, minutes: float = 10.0) -> np.ndarray | None:
    """Build a generic speech+music calibration clip (10 min = 30k frames) if cached audio exists."""
    parts = []
    per_src = int((minutes * 60.0 / 3.0) * 16000)
    for name in ("neg_speech_de_i16.npy", "neg_speech_en_i16.npy", "neg_music_i16.npy"):
        p = cache_dir / name
        if p.exists():
            mm = np.load(p, mmap_mode="r")
            parts.append(np.asarray(mm[:per_src], dtype=np.float32) / 32767.0)
    if parts:
        return np.concatenate(parts).astype(np.float32)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s2-ckpt", required=True)
    p.add_argument("--esp-h208-ckpt", default="")
    p.add_argument("--esp-h144-ckpt", default="")
    p.add_argument("--cal-cache-dir", default="/tmp/hark_v05_diag_cache")
    p.add_argument("--out-dir", default="artifacts/hark-v5-release")
    a = p.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s2_info = export_stage2_onnx(a.s2_ckpt, out_dir)
    cal_wav = _load_default_cal_audio(Path(a.cal_cache_dir), minutes=10.0)

    esp_profiles = {}
    if a.esp_h208_ckpt:
        esp_profiles["h208"] = export_esp_profile("h208", a.esp_h208_ckpt, out_dir, cal_audio=cal_wav)
    if a.esp_h144_ckpt:
        esp_profiles["h144"] = export_esp_profile("h144", a.esp_h144_ckpt, out_dir, cal_audio=cal_wav)

    manifest = {
        "hark_version": "0.5.0",
        "zero_pytorch_runtime": True,
        "license_compliance": "100% MIT / Apache-2.0 / CC0-1.0 / CC-BY-4.0 (ZERO Gemini-TTS, ZERO NC)",
        "cohort_size": s2_info["cohort_size"],
        "local_agc": s2_info["local_agc"],
        "default_post_frames": 4,
        "stage2": s2_info,
        "esp_profiles": esp_profiles,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
