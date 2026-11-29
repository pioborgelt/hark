#!/usr/bin/env python3
"""Export Hark-v4 (100% phoneme-free, 8 languages) ONNX models and WASM assets for the static web demo.

Produces self-contained assets under `demo/models/` and `demo/vendor/`:
- `stage1_v4.onnx` (weight-only per-channel INT8 causal HarkEspV4Encoder, ~0.6 MB)
- `query_compiler_v4.onnx` (weight-only per-channel INT8 UTF-8 EspV4QueryCompiler, ~2.6 MB)
- `stage2_v4.onnx` (weight-only per-channel INT8 Whisper-Base HarkV4WhisperVerifier, ~25.5 MB)
- `hark_config.json` (CausalLogMelNorm48 + WhisperLogMel80 filterbanks, thresholds, 8 languages)
- `vendor/` (`onnxruntime-web` SIMD WASM — ZERO eSpeak / ZERO piper_phonemize!)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

from hark.audio import RATE
from hark.esp_v4_model import CausalLogMelNorm48, EspV4QueryCompiler, HarkEspV4Encoder
from hark.streaming import SUPPORTED_LANGUAGES, HarkEngine
from hark.v4_runtime import V4_POST_FRAMES, V4_SENSITIVITY_PRESETS, V4_WINDOW_SAMPLES
from hark.v4_whisper_verifier import (
    HarkV4WhisperVerifier,
    WhisperLogMel80,
    encode_utf8_bytes,
    generate_char_foils,
)

ORT_WEB_VERSION = "1.31.1"


def _explicit_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """ONNX opset-17 friendly scaled dot-product attention (`(B, H, Lq, D)` x `(B, H, Lk, D)`)."""
    scale = float(q.shape[-1]) ** -0.5
    scores = torch.matmul(q * scale, k.transpose(-2, -1))
    if key_padding_mask is not None:
        # key_padding_mask: (B, Lk) bool True=masked
        mask = key_padding_mask[:, None, None, :].to(scores.dtype) * (-1e4)
        scores = scores + mask
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def _explicit_mha(
    attn: nn.MultiheadAttention,
    q: torch.Tensor,
    kv: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    B, Lq, dim = q.shape
    Lk = kv.shape[1]
    heads = attn.num_heads
    head_dim = dim // heads
    w_q, w_k, w_v = attn.in_proj_weight.chunk(3, dim=0)
    b_q, b_k, b_v = attn.in_proj_bias.chunk(3, dim=0)
    q_p = F.linear(q, w_q, b_q).reshape(B, Lq, heads, head_dim).transpose(1, 2)
    k_p = F.linear(kv, w_k, b_k).reshape(B, Lk, heads, head_dim).transpose(1, 2)
    v_p = F.linear(kv, w_v, b_v).reshape(B, Lk, heads, head_dim).transpose(1, 2)
    ctx = _explicit_sdpa(q_p, k_p, v_p, key_padding_mask=key_padding_mask)
    ctx = ctx.transpose(1, 2).reshape(B, Lq, dim)
    return F.linear(ctx, attn.out_proj.weight, attn.out_proj.bias)


def _explicit_tx_encoder(
    tx: nn.TransformerEncoder,
    x: torch.Tensor,
    src_key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    for layer in tx.layers:
        # Both CharTextEncoder and cohort_tx use norm_first=True, activation='gelu'
        nx = layer.norm1(x)
        x = x + _explicit_mha(layer.self_attn, nx, nx, key_padding_mask=src_key_padding_mask)
        nx2 = layer.norm2(x)
        x = x + layer.linear2(F.gelu(layer.linear1(nx2)))
    return x


def _explicit_char_text_enc(
    text_enc,
    token_ids: torch.Tensor,
    lengths: torch.Tensor,
):
    N, L = token_ids.shape
    ones_l = torch.ones_like(token_ids[0], dtype=torch.long)
    pos = (torch.cumsum(ones_l, dim=0) - 1).clamp_max(79)
    x = text_enc.emb(token_ids) + text_enc.pos_emb(pos)[None, :, :]
    pos_row = torch.cumsum(ones_l, dim=0) - 1
    pad_mask = pos_row[None, :] >= lengths[:, None]
    valid = (~pad_mask).unsqueeze(-1).to(x.dtype)

    xt = (x * valid).transpose(1, 2)
    c = torch.cat([F.silu(text_enc.conv3(xt)), F.silu(text_enc.conv5(xt))], dim=1).transpose(1, 2)
    x = text_enc.conv_norm(x + c) * valid
    x = text_enc.out_norm(_explicit_tx_encoder(text_enc.tx, x, src_key_padding_mask=pad_mask)) * valid
    q_lat = F.normalize(text_enc.to_lat(x).float(), dim=-1, eps=1e-6)
    sal_logits = text_enc.to_sal(x).squeeze(-1).float().masked_fill(pad_mask, -1e4)
    q_sal = torch.softmax(sal_logits, dim=-1)
    return x, q_lat, q_sal, pad_mask


class Stage1V4Onnx(nn.Module):
    """ONNX wrapper for folded-INT8 `HarkEspV4Encoder` with explicit causal state tensors."""

    def __init__(self, model: HarkEspV4Encoder):
        super().__init__()
        self.model = model

    def forward(
        self,
        features: torch.Tensor,
        stem_hist: torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        b2: torch.Tensor,
        b3: torch.Tensor,
        b4: torch.Tensor,
        b5: torch.Tensor,
        b6: torch.Tensor,
        b7: torch.Tensor,
        b8: torch.Tensor,
        b9: torch.Tensor,
    ):
        state = {"stem": stem_hist, "blocks": [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9]}
        h_lat, fg_logit, next_state = self.model(features, state)
        return (
            h_lat,
            fg_logit,
            next_state["stem"],
            next_state["blocks"][0],
            next_state["blocks"][1],
            next_state["blocks"][2],
            next_state["blocks"][3],
            next_state["blocks"][4],
            next_state["blocks"][5],
            next_state["blocks"][6],
            next_state["blocks"][7],
            next_state["blocks"][8],
            next_state["blocks"][9],
        )


class QueryCompilerV4Onnx(nn.Module):
    """ONNX wrapper for `EspV4QueryCompiler` — compiles any UTF-8 phrase live in the browser."""

    def __init__(self, compiler: EspV4QueryCompiler):
        super().__init__()
        self.compiler = compiler

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor):
        x, _, _, pad_mask = _explicit_char_text_enc(self.compiler.text_enc, token_ids, lengths)
        valid = (~pad_mask).float()
        raw_q = self.compiler.to_esp_lat(x)
        q_lat = F.normalize(raw_q.float(), dim=-1, eps=1e-6) * valid.unsqueeze(-1)
        sal_lg = self.compiler.to_esp_sal(x).squeeze(-1).float().masked_fill(pad_mask, -1e4)
        q_sal = torch.softmax(sal_lg, dim=-1) * valid
        q_sal = q_sal / q_sal.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return q_lat, q_sal


class Stage2V4Onnx(nn.Module):
    """ONNX wrapper for `HarkV4WhisperVerifier` (takes Whisper 80-bin Log-Mel + [target, 8 foils])."""

    def __init__(self, verifier: HarkV4WhisperVerifier):
        super().__init__()
        self.v = verifier

    def _encode_whisper(self, log_mel: torch.Tensor) -> torch.Tensor:
        enc = self.v.encoder
        x = F.gelu(enc.conv1(log_mel))
        x = F.gelu(enc.conv2(x)).transpose(1, 2)  # (1, T_enc=100, 512)
        T = x.shape[1]
        pos = enc.embed_positions.weight[:T].unsqueeze(0)
        x = x + pos
        for layer in enc.layers:
            nx = layer.self_attn_layer_norm(x)
            sa = layer.self_attn
            B, T_s, C = nx.shape
            q = sa.q_proj(nx).reshape(B, T_s, sa.n_heads, sa.head_dim).transpose(1, 2)
            k = sa.k_proj(nx).reshape(B, T_s, sa.n_heads, sa.head_dim).transpose(1, 2)
            v = sa.v_proj(nx).reshape(B, T_s, sa.n_heads, sa.head_dim).transpose(1, 2)
            attn_out = _explicit_sdpa(q, k, v).transpose(1, 2).reshape(B, T_s, C)
            x = x + sa.out_proj(attn_out)
            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
        return enc.layer_norm(x)

    def forward(
        self,
        log_mel: torch.Tensor,   # (1, 80, 200)
        all_ids: torch.Tensor,   # (9, Lmax) int64 — index 0=target, 1..8=foils
        all_lens: torch.Tensor,  # (9,) int64
    ) -> torch.Tensor:
        enc = self._encode_whisper(log_mel)  # (1, 100, 512)
        a_ctx = self.v.aud_ctx(enc)          # (1, 100, 256)
        a_lat = F.normalize(self.v.aud_lat(enc).float(), dim=-1, eps=1e-6)  # (1, 100, 256)
        fg_logit = self.v.fg_gate(enc).squeeze(-1).float()  # (1, 100)

        M = all_ids.shape[0]
        a_ctx_m = a_ctx.expand(M, -1, -1)
        a_lat_m = a_lat.expand(M, -1, -1)

        q_ctx, q_lat, q_sal, q_pad = _explicit_char_text_enc(self.v.text_enc, all_ids, all_lens)
        h = q_ctx
        for blk in self.v.xattn:
            h = h + _explicit_mha(blk.xattn, blk.q_norm(h), blk.kv_norm(a_ctx_m))
            h = h + blk.ffn(blk.ffn_norm(h))
        h_f = h.float()
        tok_sc = self.v.tok_score(h).squeeze(-1).float()

        sim = torch.matmul(q_lat.float(), a_lat_m.float().transpose(-2, -1))  # (M, L, T)
        peak_sim = sim.amax(dim=-1)
        T_len = sim.shape[-1]
        t_grid = torch.linspace(0.0, 1.0, T_len, device=sim.device, dtype=torch.float32)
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
            mean_h,
            max_h,
            sal_tok.unsqueeze(-1),
            soft_min_tok.unsqueeze(-1),
            sal_sim.unsqueeze(-1),
            mono_score.unsqueeze(-1),
        ], dim=-1)
        hyp_vec = self.v.hyp_proj(feats).unsqueeze(0)  # (1, M, D)
        align_sc = (0.60 * sal_sim + 0.25 * mono_score + 0.15 * torch.tanh(sal_tok / 3.0)).unsqueeze(0)

        roles = torch.ones((1, M), dtype=torch.long, device=all_ids.device)
        roles[:, 0] = 0
        c_in = hyp_vec + self.v.role_emb(roles)
        c_out = _explicit_tx_encoder(self.v.cohort_tx, c_in)

        tgt_out = c_out[:, 0].float()
        s_tgt = align_sc[:, 0]
        s_foil_max = align_sc[:, 1:].amax(dim=1)
        s_margin = s_tgt - s_foil_max

        head_in = torch.cat([
            tgt_out,
            s_tgt.unsqueeze(-1),
            s_foil_max.unsqueeze(-1),
            s_margin.unsqueeze(-1),
        ], dim=-1)
        match_logits = self.v.out_head(head_in).squeeze(-1).float()
        fg_win_logit = fg_logit.mean(dim=-1)
        fg_veto = self.v.fg_veto_scale.clamp(0.2, 4.0) * F.logsigmoid(fg_win_logit)
        return match_logits + fg_veto


def _compress_int8_weights(in_path: Path, out_path: Path, min_elems: int = 256) -> None:
    """Weight-only per-channel INT8 compression (keeps activations FP32, <0.05 logit drift, 4x smaller)."""
    model = onnx.load(str(in_path))
    new_inits = []
    deq_nodes = []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.ndim >= 2 and arr.size >= min_elems:
                axes = tuple(range(1, arr.ndim))
                amax = np.maximum(np.abs(arr).max(axis=axes, keepdims=True), 1e-8)
                scale = (amax / 127.0).astype(np.float32)
                q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
                q_name = init.name + "_i8"
                s_name = init.name + "_scale"
                f_name = init.name + "_f32"
                new_inits.append(numpy_helper.from_array(q, name=q_name))
                new_inits.append(numpy_helper.from_array(scale, name=s_name))
                deq_nodes.append(helper.make_node("Cast", inputs=[q_name], outputs=[f_name], to=TensorProto.FLOAT))
                deq_nodes.append(helper.make_node("Mul", inputs=[f_name, s_name], outputs=[init.name]))
                continue
        new_inits.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    merged_nodes = deq_nodes + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(merged_nodes)
    onnx.save(model, str(out_path))


def _b64_f32(arr: np.ndarray) -> dict:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return {
        "shape": list(a.shape),
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def export_models_and_config(models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale legacy v0.3 phoneme model files if present
    for legacy in ("stage1.onnx", "stage2_encoder.onnx", "stage2_scorer.onnx"):
        (models_dir / legacy).unlink(missing_ok=True)

    eng = HarkEngine(device="cpu", threads=1)
    if not eng.is_v4:
        raise RuntimeError("export_web_demo.py requires Hark-v4 checkpoints")

    esp_model: HarkEspV4Encoder = eng.stage1
    compiler: EspV4QueryCompiler = eng.v4_compiler
    verifier: HarkV4WhisperVerifier = eng.verifier
    front_s1: CausalLogMelNorm48 = eng.v4_front
    front_s2: WhisperLogMel80 = verifier.mel_front

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        # 1. Stage-1 Universal ESP-v4 Encoder
        w_s1 = Stage1V4Onnx(esp_model).eval()
        f1 = torch.zeros(1, 8, esp_model.bins)
        stem_h = torch.zeros(1, esp_model.bins, esp_model.stem_ctx)
        blk_hs = [torch.zeros(1, esp_model.hidden, blk.ctx) for blk in esp_model.blocks]
        in_names = ["features", "stem_hist"] + [f"b{i}" for i in range(len(blk_hs))]
        out_names = ["h_lat", "fg_logit", "next_stem_hist"] + [f"next_b{i}" for i in range(len(blk_hs))]
        s1_raw = tmp / "stage1_v4.fp32.onnx"
        torch.onnx.export(
            w_s1,
            (f1, stem_h, *blk_hs),
            str(s1_raw),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes={"features": {1: "T"}, "h_lat": {1: "T"}, "fg_logit": {1: "T"}},
            opset_version=17,
            dynamo=False,
        )
        _compress_int8_weights(s1_raw, models_dir / "stage1_v4.onnx")

        # 2. Query Compiler (UTF-8 -> 128-d embeddings + salience)
        w_qc = QueryCompilerV4Onnx(compiler).eval()
        tok_d = torch.tensor([encode_utf8_bytes("Hey Jarvis")], dtype=torch.long)
        len_d = torch.tensor([tok_d.shape[1]], dtype=torch.long)
        qc_raw = tmp / "query_compiler_v4.fp32.onnx"
        torch.onnx.export(
            w_qc,
            (tok_d, len_d),
            str(qc_raw),
            input_names=["token_ids", "lengths"],
            output_names=["q_lat", "q_sal"],
            dynamic_axes={"token_ids": {1: "L"}, "q_lat": {1: "L"}, "q_sal": {1: "L"}},
            opset_version=17,
            dynamo=False,
        )
        _compress_int8_weights(qc_raw, models_dir / "query_compiler_v4.onnx")

        # 3. Stage-2 Whisper-Base Verifier (2.0 s Log-Mel + [target, 8 foils])
        w_s2 = Stage2V4Onnx(verifier).eval()
        mel_d = torch.zeros(1, 80, 200)
        tgt_tok = encode_utf8_bytes("Hey Jarvis")
        foil_toks = [encode_utf8_bytes(f) for f in generate_char_foils("Hey Jarvis", max_foils=verifier.cohort_size)]
        all_seqs = [tgt_tok] + foil_toks
        Lmax = max(len(s) for s in all_seqs)
        ids_d = torch.zeros((len(all_seqs), Lmax), dtype=torch.long)
        lens_d = torch.zeros(len(all_seqs), dtype=torch.long)
        for i, seq in enumerate(all_seqs):
            ids_d[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            lens_d[i] = len(seq)
        s2_raw = tmp / "stage2_v4.fp32.onnx"
        torch.onnx.export(
            w_s2,
            (mel_d, ids_d, lens_d),
            str(s2_raw),
            input_names=["log_mel", "all_ids", "all_lens"],
            output_names=["logit"],
            dynamic_axes={"all_ids": {1: "Lmax"}},
            opset_version=17,
            dynamo=False,
        )
        _compress_int8_weights(s2_raw, models_dir / "stage2_v4.onnx")

    # 4. Config & exact frontend filterbanks
    cfg = {
        "version": "v0.4.0-alpha",
        "engine": "hark-v4-phonemefree",
        "rate": RATE,
        "languages": list(SUPPORTED_LANGUAGES),
        "stage1": {
            "bins": int(esp_model.bins),
            "hidden": int(esp_model.hidden),
            "lat_dim": int(esp_model.lat_dim),
            "stem_ctx": int(esp_model.stem_ctx),
            "block_ctxs": [int(blk.ctx) for blk in esp_model.blocks],
            "fg_veto_scale": float(esp_model.fg_veto_scale.item()),
            "win_length": int(front_s1.win_length),
            "hop_length": int(front_s1.hop_length),
            "n_fft": int(front_s1.n_fft),
            "agc_alpha": float(front_s1.agc_alpha),
            "target_rms": float(front_s1.target_rms),
            "rms_floor": float(front_s1.rms_floor),
            "max_gain": float(front_s1.max_gain),
            "window": _b64_f32(front_s1.window.cpu().numpy()),
            "fb": _b64_f32(front_s1.fb.cpu().numpy()),
        },
        "stage2": {
            "window_samples": V4_WINDOW_SAMPLES,
            "post_frames": V4_POST_FRAMES,
            "cohort_size": int(verifier.cohort_size),
            "n_mels": int(front_s2.n_mels),
            "n_fft": int(front_s2.n_fft),
            "hop_length": int(front_s2.hop_length),
            "window": _b64_f32(front_s2.window.cpu().numpy()),
            "mel_fb": _b64_f32(front_s2.mel_fb.cpu().numpy()),
            "cooldown_seconds": 1.2,
        },
        "sensitivity_presets": V4_SENSITIVITY_PRESETS,
    }
    (models_dir / "hark_config.json").write_text(json.dumps(cfg, ensure_ascii=False))


def export_vendor_assets(vendor_dir: Path, npm_dir: Path | None = None) -> None:
    vendor_dir.mkdir(parents=True, exist_ok=True)
    # Remove legacy eSpeak/Piper WASM files — Hark-v4 is 100% phoneme-free!
    for legacy in ("piper_phonemize.js", "piper_phonemize.wasm", "piper_phonemize.data"):
        (vendor_dir / legacy).unlink(missing_ok=True)

    # Reuse existing onnxruntime-web files if already present and no npm_dir override
    ort_files = (
        "ort.wasm.min.mjs",
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
    )
    if npm_dir is None and all((vendor_dir / f).is_file() for f in ort_files):
        print("Reusing existing onnxruntime-web WASM assets in demo/vendor/")
        return

    with tempfile.TemporaryDirectory() as tmp_str:
        if npm_dir is not None and (npm_dir / "node_modules").is_dir():
            nm = npm_dir / "node_modules"
        else:
            tmp_npm = Path(tmp_str) / "npm"
            tmp_npm.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "npm",
                    "--prefix",
                    str(tmp_npm),
                    "install",
                    f"onnxruntime-web@{ORT_WEB_VERSION}",
                    "--no-audit",
                    "--no-fund",
                ],
                check=True,
            )
            nm = tmp_npm / "node_modules"

        ort_dist = nm / "onnxruntime-web" / "dist"
        for fname in ort_files:
            shutil.copy2(ort_dist / fname, vendor_dir / fname)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo"), help="Target web demo directory")
    parser.add_argument("--npm-cache-dir", type=Path, default=None, help="Optional directory with node_modules")
    args = parser.parse_args()

    out_root = args.out.resolve()
    models_dir = out_root / "models"
    vendor_dir = out_root / "vendor"

    print(f"Exporting Hark-v4 ONNX models & config to {models_dir} ...")
    export_models_and_config(models_dir)
    print(f"Verifying WASM vendor runtime in {vendor_dir} ...")
    export_vendor_assets(vendor_dir, npm_dir=args.npm_cache_dir)

    total = 0
    for p in sorted(models_dir.iterdir()) + sorted(vendor_dir.iterdir()):
        sz = p.stat().st_size
        total += sz
        print(f"  {p.relative_to(out_root)}: {sz / 1e6:.2f} MB")
    print(f"Total demo asset size: {total / 1e6:.2f} MB (0 MB eSpeak/Piper!)")


if __name__ == "__main__":
    main()
