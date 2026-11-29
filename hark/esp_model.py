"""Selectable Per-Language On-Chip Zero-Shot Micro-Model for ESP32-S3 (`own-hark-esp-micro-v1`).

Designed specifically for TFLite Micro / `esp-nn` INT8 SIMD execution on ESP32-S3:
- User-selectable language micro-model (`en`, `de`, `sv`) — never hardcoded to system language.
- 40-bin causal log-mel frontend (50 Hz frame rate = 20 ms stride -> only 50 forward passes/sec).
- 100% GRU-free: pure causal Depthwise-Separable 1D Convolutions + BatchNorm (foldable into Conv weights for
  deployment) + `ReLU6` activations, which map 1:1 to hardware-accelerated `DEPTHWISE_CONV_2D` and `CONV_2D`
  INT8 kernels in `esp-nn`.
- ~208K parameters (~215 KB INT8 `.tflite`), ~13.2 KB causal ringbuffer SRAM state, ~10.4 MMAC/s (~5% of 1 ESP32-S3 core).
- Supports Quantization-Aware Training (per-channel symmetric INT8 weight fake-quant + per-tensor activation fake-quant).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import TEMPERATURE_KEY, checkpoint_temperature

ESP_MODEL_KIND = "own-hark-esp-micro-v1"


def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 [-127, 127] Straight-Through Estimator (TFLite Conv2D/Depthwise spec)."""
    amax = w.detach().abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp_min(1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (q - w).detach()


def fake_quant_act_per_tensor(x: torch.Tensor, amax_val: float | None = None) -> torch.Tensor:
    """Asymmetric INT8 [0, 255] / [-128, 127] activation STE."""
    lo = float(x.detach().min().item()) if amax_val is None else -amax_val
    hi = float(x.detach().max().item()) if amax_val is None else amax_val
    lo = min(lo, 0.0)
    hi = max(hi, 1e-6)
    scale = max((hi - lo) / 255.0, 1e-8)
    zp = round(-lo / scale)
    q_int = torch.clamp(torch.round(x / scale) + zp, 0.0, 255.0)
    dq = (q_int - zp) * scale
    return x + (dq - x).detach()


class CausalDSConvBlock(nn.Module):
    """ESP32-S3 friendly causal Depthwise-Separable Conv1D + BatchNorm + ReLU6 residual block."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.ctx = (kernel_size - 1) * dilation

        self.dw = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, groups=channels, bias=False)
        self.dw_bn = nn.BatchNorm1d(channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.qat = False

    def _folded_conv(self, x: torch.Tensor, conv: nn.Conv1d, bn: nn.BatchNorm1d, groups: int) -> torch.Tensor:
        if not self.qat:
            return bn(conv(x))
        # Fold BatchNorm into Conv weight/bias for exact TFLite INT8 QAT simulation
        if self.training:
            with torch.no_grad():
                _ = bn(conv(x))
        mean = bn.running_mean
        var = bn.running_var
        inv_std = torch.rsqrt(var + bn.eps)
        w_fold = conv.weight * (bn.weight * inv_std).view(-1, 1, 1)
        b_fold = bn.bias - mean * bn.weight * inv_std
        w_q = fake_quant_weight_per_channel(w_fold)
        return F.conv1d(x, w_q, b_fold, stride=conv.stride, padding=0, dilation=conv.dilation, groups=groups)

    def forward(self, x: torch.Tensor, hist: torch.Tensor | None = None):
        # x: (B, C, T)
        B, C, _ = x.shape
        h_in = hist.to(dtype=x.dtype) if hist is not None else x.new_zeros((B, C, self.ctx))
        joined = torch.cat([h_in, x], dim=-1)
        new_hist = joined[:, :, -self.ctx:].clone() if self.ctx > 0 else x.new_zeros((B, C, 0))

        y = F.relu6(self._folded_conv(joined, self.dw, self.dw_bn, groups=C))
        if self.qat:
            y = fake_quant_act_per_tensor(y, amax_val=6.0)
        y = F.relu6(self._folded_conv(y, self.pw, self.pw_bn, groups=1))
        if self.qat:
            y = fake_quant_act_per_tensor(y, amax_val=6.0)
        out = x + self.drop(y)
        if self.qat:
            out = fake_quant_act_per_tensor(out)
        return out, new_hist


class HarkEspMicroNet(nn.Module):
    def __init__(
        self,
        classes: int,
        hidden: int = 144,
        dilations: tuple[int, ...] = (1, 1, 2, 2, 4, 4, 8, 1),
        bins: int = 40,
        dropout: float = 0.05,
        language: str = "en",
    ):
        super().__init__()
        self.classes = classes
        self.hidden = hidden
        self.dilations = tuple(dilations)
        self.bins = bins
        self.dropout_p = dropout
        self.language = language
        self.posterior_temperature = 1.0
        self.qat = False

        self.stem_ctx = 4  # causal k=5 stem
        self.stem_conv = nn.Conv1d(bins, hidden, kernel_size=5, bias=False)
        self.stem_bn = nn.BatchNorm1d(hidden)
        self.blocks = nn.ModuleList([
            CausalDSConvBlock(hidden, kernel_size=5, dilation=d, dropout=dropout)
            for d in self.dilations
        ])
        self.head = nn.Conv1d(hidden, classes, kernel_size=1, bias=True)

    def enable_qat(self, enabled: bool = True):
        self.qat = enabled
        for blk in self.blocks:
            blk.qat = enabled

    def forward_logits(self, features: torch.Tensor, state: dict | None = None):
        # features: (B, T, bins)
        x = features.transpose(1, 2)  # (B, bins, T)
        if self.qat:
            x = fake_quant_act_per_tensor(x)
        B = x.shape[0]
        s_hist = (
            state["stem"].to(dtype=x.dtype)
            if state is not None
            else x.new_zeros((B, self.bins, self.stem_ctx))
        )
        s_join = torch.cat([s_hist, x], dim=-1)
        new_s_hist = s_join[:, :, -self.stem_ctx:].clone()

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

        hw = fake_quant_weight_per_channel(self.head.weight) if self.qat else self.head.weight
        logits = F.conv1d(h, hw, self.head.bias).transpose(1, 2)  # (B, T, classes)
        if self.posterior_temperature != 1.0:
            logits = logits / self.posterior_temperature
        return logits, {"stem": new_s_hist, "blocks": new_blk_hists}

    def forward(self, features: torch.Tensor, state: dict | None = None):
        logits, new_state = self.forward_logits(features, state)
        return logits.float().log_softmax(-1), new_state

    @torch.no_grad()
    def export_folded_int8_bundle(self) -> dict:
        """Export folded Conv+BN INT8 quantized weights + scales ready for TFLite Micro / C header serialization."""
        self.eval()
        layers = []

        def _fold_and_quant(conv: nn.Conv1d, bn: nn.BatchNorm1d | None, name: str):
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
                "name": name,
                "groups": conv.groups,
                "dilation": conv.dilation[0],
                "kernel_size": conv.kernel_size[0],
                "weight_int8": q_w,
                "weight_scales_fp32": scales.to(torch.float32),
                "bias_fp32": b.cpu().to(torch.float32),
            })

        _fold_and_quant(self.stem_conv, self.stem_bn, "stem")
        for idx, blk in enumerate(self.blocks):
            _fold_and_quant(blk.dw, blk.dw_bn, f"block_{idx}_dw")
            _fold_and_quant(blk.pw, blk.pw_bn, f"block_{idx}_pw")
        _fold_and_quant(self.head, None, "head")
        int8_bytes = sum(x["weight_int8"].numel() + x["bias_fp32"].numel() * 4 + x["weight_scales_fp32"].numel() * 4 for x in layers)
        sram_state_bytes = self.stem_ctx * self.bins + sum(b.ctx * self.hidden for b in self.blocks)
        return {
            "language": self.language,
            "hidden": self.hidden,
            "bins": self.bins,
            "classes": self.classes,
            "dilations": list(self.dilations),
            "total_int8_footprint_bytes": int8_bytes,
            "sram_ringbuffer_state_bytes": sram_state_bytes,
            "layers": layers,
        }


def detach_esp_state(state: dict, keep_mask: torch.Tensor | None = None) -> dict:
    def _m(t):
        t = t.detach().float()
        return t * keep_mask[:, None, None] if keep_mask is not None else t

    return {
        "stem": _m(state["stem"]),
        "blocks": [_m(b) for b in state["blocks"]],
    }


def load_esp_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("model_kind") != ESP_MODEL_KIND:
        raise ValueError(f"Expected {ESP_MODEL_KIND}, got {ck.get('model_kind')}")
    m = HarkEspMicroNet(
        classes=len(ck["vocab"]) + 1,
        hidden=ck.get("hidden", 144),
        dilations=tuple(ck.get("dilations", (1, 1, 2, 2, 4, 4, 8, 1))),
        bins=ck.get("bins", 40),
        dropout=ck.get("dropout", 0.0),
        language=ck.get("language", "en"),
    ).to(device)
    m.enable_qat(bool(ck.get("qat", False)))
    if TEMPERATURE_KEY in ck["model"]:
        m.register_buffer(TEMPERATURE_KEY, torch.zeros(8, dtype=torch.uint8, device=device))
    m.load_state_dict(ck["model"])
    m.posterior_temperature = checkpoint_temperature(ck)
    m.eval()
    return m, ck
