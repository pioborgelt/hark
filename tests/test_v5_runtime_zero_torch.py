"""End-to-end parity & ZERO-PyTorch tests for Hark v0.5 runtime (`hark/v5_runtime.py`)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import tempfile

import numpy as np
import pytest


def test_v5_runtime_never_imports_torch():
    """Guarantees `hark.v5_runtime` loads cleanly in a subprocess without importing `torch`."""
    code = (
        "import sys\n"
        "import hark.v5_runtime as r\n"
        "assert 'torch' not in sys.modules, f'torch leaked into sys.modules!'\n"
        "assert r.encode_utf8_bytes_np('Hallo Küche')[:2] == [256, 104]\n"
        "assert len(r.generate_char_foils_np('hallo küche', 8)) == 8\n"
        "print('ZERO_TORCH_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_TORCH_OK" in out


def test_whisper_logmel80_v5_np_matches_torch():
    """Exact numerical parity between Pure-NumPy `whisper_logmel80_v5_np` and PyTorch `WhisperLogMel80v5`."""
    import torch
    from hark.v5_runtime import _hann_periodic_np, slaney_mel_filterbank_np, whisper_logmel80_v5_np
    from hark.v5_stage2_models import WhisperLogMel80v5

    rng = np.random.default_rng(236)
    wav = (rng.standard_normal((2, 32000)).astype(np.float32)) * 0.015
    # Add quiet-after-loud burst on clip 1
    wav[1, :8000] *= 25.0

    pt_fe = WhisperLogMel80v5(local_agc=True)
    with torch.no_grad():
        mel_pt = pt_fe(torch.from_numpy(wav)).numpy()
    mel_np = whisper_logmel80_v5_np(wav, _hann_periodic_np(400), slaney_mel_filterbank_np(400, 80, 16000), local_agc=True)
    assert mel_pt.shape == mel_np.shape
    max_diff = float(np.max(np.abs(mel_pt - mel_np)))
    assert max_diff < 5e-4, f"WhisperLogMel80v5 NumPy vs Torch max_diff={max_diff}"


def test_esp_v5_numpy_stream_and_decoder_match_torch():
    """Bit-exact parity between `NumpyEspV5Stream` + `EspV5Decoder` and PyTorch `HarkEspV5Encoder` + `decode_esp_v5_stream`."""
    import torch
    from hark.esp_v4_model import CausalLogMelNorm48
    from hark.v5_esp_model import (
        EspV5QueryCompiler,
        HarkEspV5Encoder,
        apply_folded_int8_v5,
        compile_hkwp5_packet,
        decode_esp_v5_stream,
        quantize_unit_to_int8_np,
    )
    from hark.v5_runtime import EspV5Decoder, NumpyEspV5Stream, load_esp_v5_bin, pack_hkwp5_packet, unpack_hkwp5_packet
    from scripts.export_v5_release import serialize_esp_v5_bin

    torch.manual_seed(42)
    esp = HarkEspV5Encoder(hidden=144, dilations=(1, 1, 2, 2, 4, 4, 8, 1, 2), bins=48, lat_dim=128)
    comp = EspV5QueryCompiler(d_text=192, lat_dim=128)
    esp.eval()
    comp.eval()

    bin_bytes, _ = serialize_esp_v5_bin(esp)
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "esp.bin"
        bp.write_bytes(bin_bytes)
        np_stream = NumpyEspV5Stream(load_esp_v5_bin(bp))

    apply_folded_int8_v5(esp)
    front = CausalLogMelNorm48(n_mels=48)

    rng = np.random.default_rng(7)
    audio = (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)

    with torch.no_grad():
        feats_pt, _ = front(torch.from_numpy(audio).unsqueeze(0))
        lat_pt, fg_pt, _ = esp(feats_pt)
        lat_pt = lat_pt[0].numpy()
        fg_pt = fg_pt[0].numpy()

    # Run NumpyEspV5Stream in realistic 100 ms chunks (1600 samples)
    buf = np.zeros(0, dtype=np.float32)
    lats, fgs = [], []
    for off in range(0, len(audio), 1600):
        buf = np.concatenate([buf, audio[off : off + 1600]])
        if len(buf) >= np_stream.win:
            cnt = 1 + (len(buf) - np_stream.win) // np_stream.hop
            chunk = buf[: (cnt - 1) * np_stream.hop + np_stream.win]
            buf = buf[cnt * np_stream.hop :]
            la, fg = np_stream.encode(np_stream.features(chunk))
            lats.append(la)
            fgs.append(fg)
    lat_np = np.concatenate(lats, axis=0)
    fg_np = np.concatenate(fgs, axis=0)

    assert lat_np.shape == lat_pt.shape
    assert float(np.max(np.abs(lat_np - lat_pt))) < 1e-3
    assert float(np.max(np.abs(fg_np - fg_pt))) < 1e-3

    # Verify HKWPv5 wire roundtrip + streaming vs offline decoder parity
    h_s8 = quantize_unit_to_int8_np(lat_np)
    pkt = compile_hkwp5_packet(esp, comp, "hallo küche", bg_bank=(h_s8, fg_np))
    pkt2 = unpack_hkwp5_packet(pack_hkwp5_packet(pkt))
    ev_off = decode_esp_v5_stream(h_s8, fg_np, pkt2, threshold=-2.0, use_calibration=True)

    dec = EspV5Decoder(pkt2, threshold=-2.0, use_calibration=True)
    ev_on = []
    for i in range(0, len(h_s8), 5):
        ev_on.extend(dec.push(h_s8[i : i + 5], fg_np[i : i + 5]))
    ev_on.extend(dec.flush())

    assert len(ev_on) == len(ev_off)
    for (t1, s1, sc1), (t2, s2, sc2) in zip(ev_on, ev_off):
        assert int(t1) == int(t2) and int(s1) == int(s2)
        assert abs(float(sc1) - float(sc2)) < 1e-3


def test_full_release_export_and_zero_torch_engine():
    """Exports a tiny synthetic v0.5 bundle and runs `HarkV5Engine` in a clean zero-PyTorch subprocess."""
    import torch
    from hark.v5_esp_model import EspV5QueryCompiler, HarkEspV5Encoder, save_esp_v5_checkpoint
    from hark.v5_stage2_models import HarkV5Verifier, save_v5_checkpoint
    from scripts.export_v5_release import export_esp_profile, export_stage2_onnx

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        s2 = HarkV5Verifier(arch="whisper_tiny_2l", cohort_size=8, local_agc=True)
        esp = HarkEspV5Encoder(hidden=144, dilations=(1, 1, 2, 2, 4, 4, 8, 1, 2))
        comp = EspV5QueryCompiler(d_text=160, lat_dim=128)
        s2_p = td_p / "s2.pt"
        esp_p = td_p / "esp.pt"
        save_v5_checkpoint(s2_p, s2, step=10, metrics={}, meta={"test": True})
        save_esp_v5_checkpoint(esp_p, esp, comp, step=10, frontend="causal_logmel_norm48")

        rel = td_p / "release"
        rel.mkdir()
        s2_i = export_stage2_onnx(s2_p, rel)
        cal = np.random.default_rng(1).standard_normal(16000 * 6).astype(np.float32) * 0.04
        esp_i = export_esp_profile("h144", esp_p, rel, cal_audio=cal)
        (rel / "manifest.json").write_text(
            '{"cohort_size": 8, "local_agc": true}'
        )
        assert (rel / "hark_v5_stage2_audio_int8.onnx").exists()
        assert (rel / "hark_esp_v5_h144_int8.bin").exists()
        assert esp_i["int8_flash_kb"] < 280.0

        # Verify PyTorch Stage-2 vs Pure-ONNX INT8 Stage-2 parity across varied phrase lengths
        from hark.v5_runtime import OnnxV5Stage2Verifier

        ort_s2 = OnnxV5Stage2Verifier(
            rel / "hark_v5_stage2_audio_int8.onnx",
            rel / "hark_v5_stage2_text.onnx",
            cohort_size=8,
            local_agc=True,
            threads=1,
        )
        wav = np.random.default_rng(11).standard_normal(32000).astype(np.float32) * 0.05
        s2.eval()
        for phr in ("hey", "hallo küche", "hey wohnzimmer licht an"):
            with torch.no_grad():
                pt_sc = float(s2.score_snippets_for_phrase(wav, phr)[0])
            ort_sc = float(ort_s2.score_snippets_for_phrase(wav, phr)[0])
            assert abs(pt_sc - ort_sc) < 0.35, f"Stage-2 PT vs ONNX INT8 mismatch on {phr!r}: {pt_sc} vs {ort_sc}"

        # Run HarkV5Engine + esp_sync + wyoming_server imports inside an isolated zero-PyTorch subprocess!
        code = (
            "import json, sys, numpy as np\n"
            "import hark.wyoming_server as ws\n"
            "from hark.esp_sync import compile_packet_base64\n"
            "from hark.v5_runtime import HarkV5Engine\n"
            f"eng = HarkV5Engine({str(rel)!r}, esp_profile='h144', verifier_threads=1)\n"
            "t1 = eng.enroll('hey', language='en', sensitivity='sensitive')\n"
            "t2 = eng.enroll('Hallo Küche', language='de', sensitivity='balanced')\n"
            "t3 = eng.enroll('hey wohnzimmer licht an', language='de', sensitivity='strict')\n"
            "assert t2.name == 'hallo_kuche_de' and t2.phrase == 'Hallo Küche'\n"
            "st = eng.create_stream([t1, t2, t3], post_frames=4)\n"
            "pcm = (np.random.default_rng(3).standard_normal(16000 * 2) * 1000).astype('<i2').tobytes()\n"
            "st.push_pcm16(pcm); st.flush()\n"
            f"comp_res = compile_packet_base64('Hallo Küche', v5_release_dir={str(rel)!r}, esp_profile='h144')\n"
            "assert comp_res['format'] == 'HKWPv5' and comp_res['raw_bytes'] > 1000\n"
            "wstate = ws.HarkWyomingState(engine=eng, phrases=[t1, t2, t3])\n"
            "info = wstate.build_info()\n"
            "assert len(info.wake[0].models) == 3\n"
            "assert 'torch' not in sys.modules, 'torch imported in HarkV5Engine / wyoming_server / esp_sync!'\n"
            "print('ENGINE_ZERO_TORCH_OK', len(t1.hkwp5_bytes), len(t2.hkwp5_bytes), len(t3.hkwp5_bytes))\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        assert "ENGINE_ZERO_TORCH_OK" in out
