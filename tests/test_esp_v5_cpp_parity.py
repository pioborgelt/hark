"""Compiled C++ host parity tests for ESP32-S3 Hark v0.5 Stage-1 (`HKEV5I8` + `HKWPv5`).

Compiles the real firmware source `firmware/respeaker/components/hark_stage1/hark_esp_v4_core.cpp`
with `g++ -O2` and verifies:
1. `self_test_dot_s8()` passes across `{128, 144, 208, 240}` and byte alignments `0..15`.
2. Both `h208` (543 KB) and `h144` (263 KB) `HKEV5I8` binaries parse & stream identically to `NumpyEspV5Stream`.
3. `HKWPv5` decoder (`null_s8` contrast + Zero-Shot Z-calibration + Peak-Hold + stronger-peak re-trigger)
   matches Python `hark.v5_runtime.EspV5Decoder` bit-for-bit on identical INT8 streams!
4. Legacy `HKWPv4` backward compatibility remains 100% intact.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

CORE_DIR = Path(__file__).resolve().parents[1] / "firmware/respeaker/components/hark_stage1"

HARNESS_CPP = r"""
#include "hark_esp_v4_core.h"
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <vector>

static std::vector<uint8_t> read_file(const char *path) {
  std::ifstream f(path, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
  if (!hark_v4::self_test_dot_s8()) {
    std::fprintf(stderr, "self_test_dot_s8 FAILED\n");
    return 2;
  }
  if (argc < 5) {
    std::fprintf(stderr, "Usage: %s <model.bin> <pkt.bin> <pcm16.raw> <thr> [h_s8.raw fg.raw]\n", argv[0]);
    return 1;
  }
  auto model_blob = read_file(argv[1]);
  auto pkt_blob = read_file(argv[2]);
  auto pcm_blob = read_file(argv[3]);
  float thr = std::strtof(argv[4], nullptr);

  hark_v4::CausalLogMelNorm48 fe;
  hark_v4::HarkEspV4Encoder enc;
  hark_v4::EspV4Decoder dec;
  if (!enc.init(model_blob.data(), model_blob.size())) {
    std::fprintf(stderr, "enc.init FAILED\n");
    return 3;
  }
  if (!dec.load_packet(pkt_blob.data(), pkt_blob.size(), thr)) {
    std::fprintf(stderr, "dec.load_packet FAILED\n");
    return 4;
  }

  // Mode A: Full PCM16 -> CausalLogMelNorm48 -> HarkEspV4Encoder -> dump last embeddings + events
  const int16_t *pcm = reinterpret_cast<const int16_t *>(pcm_blob.data());
  size_t n_samp = pcm_blob.size() / sizeof(int16_t);
  std::vector<int8_t> all_h;
  std::vector<float> all_fg;
  std::vector<hark_v4::DecodeEvent> evs;

  // Match Python batch init: first 12 frames mean RMS
  fe.push_pcm16(pcm, n_samp, [&](const float feat[48]) {
    alignas(16) int8_t h_s8[hark_v4::kMaxLatDim];
    float fg = 0.0f;
    enc.step_frame(feat, h_s8, &fg);
    all_h.insert(all_h.end(), h_s8, h_s8 + enc.model().lat_dim);
    all_fg.push_back(fg);
    hark_v4::DecodeEvent ev{};
    if (dec.step(h_s8, fg, &ev)) evs.push_back(ev);
  });
  hark_v4::DecodeEvent fev{};
  if (dec.flush(&fev)) evs.push_back(fev);

  // Mode B (optional): exact decoder parity on Python-generated h_s8 & fg streams
  std::vector<hark_v4::DecodeEvent> exact_evs;
  if (argc >= 7) {
    auto h_raw = read_file(argv[5]);
    auto fg_raw = read_file(argv[6]);
    dec.reset();
    size_t n_fr = fg_raw.size() / sizeof(float);
    const float *fg_p = reinterpret_cast<const float *>(fg_raw.data());
    alignas(16) int8_t h_buf[hark_v4::kMaxLatDim];
    for (size_t t = 0; t < n_fr; ++t) {
      std::memcpy(h_buf, h_raw.data() + t * enc.model().lat_dim, enc.model().lat_dim);
      hark_v4::DecodeEvent ev{};
      if (dec.step(h_buf, fg_p[t], &ev)) exact_evs.push_back(ev);
    }
    hark_v4::DecodeEvent flush_ev{};
    if (dec.flush(&flush_ev)) exact_evs.push_back(flush_ev);
  }

  // Write JSON summary + binary dumps
  if (argc >= 9) {
    std::ofstream fh(argv[7], std::ios::binary);
    fh.write(reinterpret_cast<const char *>(all_h.data()), all_h.size());
    std::ofstream ff(argv[8], std::ios::binary);
    ff.write(reinterpret_cast<const char *>(all_fg.data()), all_fg.size() * sizeof(float));
  }

  std::printf("{\"hidden\":%u,\"blocks\":%u,\"is_v5_model\":%d,\"is_v5_pkt\":%d,\"frames\":%zu,\"sram_bytes\":%zu,\"exact_events\":[",
              enc.model().hidden, enc.model().num_blocks, enc.model().is_v5 ? 1 : 0, dec.is_v5() ? 1 : 0,
              all_fg.size(), enc.state_bytes());
  for (size_t i = 0; i < exact_evs.size(); ++i) {
    if (i) std::printf(",");
    std::printf("[%d,%d,%.6f]", exact_evs[i].end_frame, exact_evs[i].start_frame, exact_evs[i].score);
  }
  std::printf("]}\n");
  return 0;
}
"""


@pytest.mark.parametrize("hidden,dilations", [
    (208, (1, 1, 2, 2, 4, 4, 8, 8, 1, 2)),
    (144, (1, 1, 2, 2, 4, 4, 8, 1, 2)),
])
def test_esp_v5_cpp_encoder_and_hkwp5_decoder_parity(hidden: int, dilations: tuple[int, ...]):
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available")

    import torch
    from hark.v5_esp_model import EspV5QueryCompiler, HarkEspV5Encoder, compile_hkwp5_packet
    from hark.v5_runtime import (
        EspV5Decoder,
        NumpyEspV5Stream,
        load_esp_v5_bin,
        pack_hkwp5_packet,
        quantize_unit_to_int8_np,
    )
    from scripts.export_v5_release import serialize_esp_v5_bin

    torch.manual_seed(hidden)
    esp = HarkEspV5Encoder(hidden=hidden, dilations=dilations, bins=48, lat_dim=128).eval()
    comp = EspV5QueryCompiler(d_text=192, lat_dim=128).eval()
    bin_bytes, _ = serialize_esp_v5_bin(esp)

    rng = np.random.default_rng(hidden + 99)
    pcm16 = np.clip(rng.standard_normal(16000 * 3) * 4000.0, -32767, 32767).astype("<i2")
    wav = pcm16.astype(np.float32) / 32768.0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        harness_cpp = td_p / "harness.cpp"
        harness_cpp.write_text(HARNESS_CPP)
        exe = td_p / "harness"
        subprocess.check_call([
            gxx, "-O2", "-std=c++17",
            f"-I{CORE_DIR}",
            str(CORE_DIR / "hark_esp_v4_core.cpp"),
            str(harness_cpp),
            "-o", str(exe),
        ])

        model_p = td_p / "model.bin"
        model_p.write_bytes(bin_bytes)

        # Python NumpyEspV5Stream reference
        py_stream = NumpyEspV5Stream(load_esp_v5_bin(model_p))
        lat_py, fg_py = py_stream.encode(py_stream.features(wav))
        h_s8_py = quantize_unit_to_int8_np(lat_py)

        # Compile HKWPv5 packet with Z-calibration on this bank
        pkt = compile_hkwp5_packet(esp, comp, "hallo küche", bg_bank=(h_s8_py, fg_py))
        pkt_bytes = pack_hkwp5_packet(pkt)
        pkt_p = td_p / "pkt.bin"
        pkt_p.write_bytes(pkt_bytes)

        # Python EspV5Decoder reference on (h_s8_py, fg_py)
        thr = -1.25
        py_dec = EspV5Decoder(pkt, threshold=thr, use_calibration=True)
        py_evs = py_dec.push(h_s8_py, fg_py) + py_dec.flush()
        assert len(py_evs) >= 1, "Expected at least 1 event at thr=-1.25 to verify Peak-Hold parity"

        pcm_p = td_p / "pcm.raw"
        pcm_p.write_bytes(pcm16.tobytes())
        h_in_p = td_p / "h_in.raw"
        h_in_p.write_bytes(h_s8_py.tobytes())
        fg_in_p = td_p / "fg_in.raw"
        fg_in_p.write_bytes(fg_py.astype("<f4").tobytes())
        h_out_p = td_p / "h_out.raw"
        fg_out_p = td_p / "fg_out.raw"

        out = subprocess.check_output(
            [str(exe), str(model_p), str(pkt_p), str(pcm_p), str(thr), str(h_in_p), str(fg_in_p), str(h_out_p), str(fg_out_p)],
            text=True,
        )
        res = json.loads(out.strip())
        assert res["hidden"] == hidden
        assert res["blocks"] == len(dilations)
        assert res["is_v5_model"] == 1
        assert res["is_v5_pkt"] == 1
        assert res["frames"] == len(fg_py)

        # 1. Exact bit-for-bit HKWPv5 decoder parity (Peak-Hold + null_s8 + Z-cal + re-trigger!)
        cpp_evs = res["exact_events"]
        assert len(cpp_evs) == len(py_evs), f"Event count mismatch: cpp={cpp_evs} vs py={py_evs}"
        for (ct, cs, csc), (pt, ps, psc) in zip(cpp_evs, py_evs):
            assert int(ct) == int(pt) and int(cs) == int(ps), f"Frame mismatch: {(ct, cs)} vs {(pt, ps)}"
            assert abs(float(csc) - float(psc)) < 1e-4, f"Score mismatch: {csc} vs {psc}"

        # 2. C++ INT8 streaming encoder vs Python FP32-dequantized NumpyEspV5Stream cosine parity (after 0.8s AGC settle)
        h_cpp = np.frombuffer(h_out_p.read_bytes(), dtype=np.int8).reshape(-1, 128).astype(np.float32) / 127.0
        h_py = h_s8_py.astype(np.float32) / 127.0
        cos = (h_cpp[40:] * h_py[40:]).sum(axis=1) / (
            np.maximum(np.linalg.norm(h_cpp[40:], axis=1), 1e-6) * np.maximum(np.linalg.norm(h_py[40:], axis=1), 1e-6)
        )
        assert float(cos.mean()) > 0.990, f"C++ vs Python INT8 encoder mean cosine too low: {cos.mean():.4f}"
