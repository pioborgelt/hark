"""Verify syntax and numerical parity of the static Hark v0.5 WebAssembly demo (`demo/`)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hark.app import read_audio
from hark.v5_runtime import HarkV5Engine, resolve_v5_release_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "demo"


def test_demo_js_syntax():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    for js_name in ("app.js", "bg.js", "worker.js", "s2-worker.js", "hark-dsp.js", "hark-stream.js", "audio-worklet.js"):
        js_path = DEMO_DIR / js_name
        assert js_path.is_file(), f"Missing {js_path}"
        subprocess.run([node, "--check", str(js_path)], check=True)


def test_demo_v5_wasm_parity_against_python(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    required = [
        DEMO_DIR / "models" / "stage1_v5.bin",
        DEMO_DIR / "models" / "bg_bank_v5.bin",
        DEMO_DIR / "models" / "query_compiler_v5.onnx",
        DEMO_DIR / "models" / "stage2_text_v5.onnx",
        DEMO_DIR / "models" / "stage2_audio_v5.onnx",
        DEMO_DIR / "models" / "hark_config.json",
        DEMO_DIR / "vendor" / "ort-wasm-simd-threaded.wasm",
    ]
    if not all(p.is_file() for p in required):
        pytest.skip("Run scripts/export_web_demo.py first")

    wav_candidates = [
        REPO_ROOT / "artifacts" / "round4-interim-reference" / "dev_okay_pai_padded.wav",
        REPO_ROOT.parent / "hark-ww" / "artifacts" / "round4-interim-reference" / "dev_okay_pai_padded.wav",
    ]
    wav_path = next((p for p in wav_candidates if p.is_file()), None)
    if wav_path is None:
        pytest.skip("Sample WAV clip not present locally")

    audio = np.concatenate([read_audio(str(wav_path)), np.zeros(8000, dtype=np.float32)])
    raw_f32 = tmp_path / "sample.f32"
    audio.tofile(raw_f32)

    rdir = resolve_v5_release_dir(download=False)
    eng = HarkV5Engine(rdir, esp_profile="h208", verifier_threads=2)
    enr = eng.enroll("Okay PAI", language="en", sensitivity="balanced")
    py_stream = eng.create_stream([enr])
    py_dets = []
    for i in range(0, len(audio), 1600):
        py_dets.extend(py_stream.push(audio[i : i + 1600]))
    py_dets.extend(py_stream.flush())
    assert len(py_dets) == 1

    js_runner = f"""
import fs from "fs";
import path from "path";
import * as ort from {json.dumps(str(DEMO_DIR / "vendor" / "ort.wasm.min.mjs"))};
import {{ enrollPhraseV5, parseEspV5Bin, parseBgBankV5, WhisperLogMel80Frontend }} from {json.dumps(str(DEMO_DIR / "hark-dsp.js"))};
import {{ HarkWebStream }} from {json.dumps(str(DEMO_DIR / "hark-stream.js"))};

const vendorDir = {json.dumps(str(DEMO_DIR / "vendor"))};
const modelsDir = {json.dumps(str(DEMO_DIR / "models"))};

ort.env.wasm.wasmBinary = fs.readFileSync(path.join(vendorDir, "ort-wasm-simd-threaded.wasm"));
ort.env.wasm.numThreads = 1;
const config = JSON.parse(fs.readFileSync(path.join(modelsDir, "hark_config.json"), "utf8"));
const espBin = parseEspV5Bin(fs.readFileSync(path.join(modelsDir, "stage1_v5.bin")));
const bgBank = parseBgBankV5(fs.readFileSync(path.join(modelsDir, "bg_bank_v5.bin")));
const qcSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "query_compiler_v5.onnx")), {{ executionProviders: ["wasm"] }});
const s2TextSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "stage2_text_v5.onnx")), {{ executionProviders: ["wasm"] }});
const s2AudioSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "stage2_audio_v5.onnx")), {{ executionProviders: ["wasm"] }});
const front = new WhisperLogMel80Frontend(config.stage2);

const assets = {{ qcSession, s2TextSession, espBin, bgBank }};
const tEnroll = performance.now();
const target = await enrollPhraseV5("Okay PAI", "en", config, ort, assets, "balanced");
const enrollMs = performance.now() - tEnroll;

const multiTargets = [];
for (const [p, l] of [["Hallo Kühlschrank", "de"], ["Hej Hem", "sv"], ["Bonjour Maison", "fr"], ["Hola Casa", "es"], ["Ciao Casa", "it"], ["Hallo Huis", "nl"], ["Cześć Domu", "pl"]]) {{
  const t = await enrollPhraseV5(p, l, config, ort, assets, "balanced");
  multiTargets.push({{ phrase: t.phrase, lang: t.language, L: t.L, foils: t.foils.length, calScale: t.calScale }});
}}

const verify = async (win, tgt) => {{
  const tMel = performance.now();
  const mel = front.compute(win);
  const tRun = performance.now();
  const st = tgt.s2Text;
  const out = await s2AudioSession.run({{
    log_mel: new ort.Tensor("float32", mel.data, mel.shape),
    q_ctx: new ort.Tensor("float32", st.q_ctx.data, st.q_ctx.dims),
    q_lat: new ort.Tensor("float32", st.q_lat.data, st.q_lat.dims),
    q_sal: new ort.Tensor("float32", st.q_sal.data, st.q_sal.dims),
    q_pad: new ort.Tensor("bool", st.q_pad.data, st.q_pad.dims),
  }});
  return {{
    s2Logit: out[s2AudioSession.outputNames[0]].data[0],
    melMs: tRun - tMel,
    s2Ms: performance.now() - tRun,
  }};
}};

const buf = fs.readFileSync({json.dumps(str(raw_f32))});
const audio = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const stream = new HarkWebStream({{ espBin, config, target, verify }});
const dets = [];
const tStream = performance.now();
for (let i = 0; i < audio.length; i += 1600) {{
  const r = await stream.push(audio.subarray(i, i + 1600));
  dets.push(...r.detections);
}}
dets.push(...(await stream.flush()).detections);
const streamMs = performance.now() - tStream;
console.log(JSON.stringify({{ dets, multiTargets, enrollMs, streamMs, perf: stream.perf, calOffset: target.calOffset, calScale: target.calScale }}));
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js_runner],
        check=True,
        capture_output=True,
        text=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(res["dets"]) == 1
    assert len(res["multiTargets"]) == 7
    assert all(m["foils"] == 8 and m["L"] >= 4 and m["calScale"] >= 0.035 for m in res["multiTargets"])

    js_det = res["dets"][0]
    py_det = py_dets[0]

    assert abs(js_det["time"] - py_det["time"]) <= 0.04
    assert abs(js_det["s1_score"] - py_det["s1_score"]) <= 0.15
    # On deep-tail positive logits (> +10, p > 99.995%), x86 AVX2 vs WASM SIMD INT8 MatMulInteger
    # rounding can differ by ~1-3 logits while both strongly fire; check both fire well above threshold.
    assert py_det["s2_logit"] > 6.0 and js_det["s2_logit"] > 6.0
    assert py_det["combined_score"] > 5.0 and js_det["combined_score"] > 5.0

    # Also verify exact Stage-2 parity on a negative noise clip near/below the decision boundary.
    rng = np.random.default_rng(42)
    noise = (rng.standard_normal(32000) * 0.05).astype(np.float32)
    py_noise = float(eng.verifier.score_snippets_for_phrase(noise[None], "Okay PAI")[0])
    noise_f32 = tmp_path / "noise.f32"
    noise.tofile(noise_f32)
    noise_runner = f"""
import fs from "fs";
import path from "path";
import * as ort from {json.dumps(str(DEMO_DIR / "vendor" / "ort.wasm.min.mjs"))};
import {{ enrollPhraseV5, parseEspV5Bin, parseBgBankV5, WhisperLogMel80Frontend }} from {json.dumps(str(DEMO_DIR / "hark-dsp.js"))};
const vendorDir = {json.dumps(str(DEMO_DIR / "vendor"))};
const modelsDir = {json.dumps(str(DEMO_DIR / "models"))};
ort.env.wasm.wasmBinary = fs.readFileSync(path.join(vendorDir, "ort-wasm-simd-threaded.wasm"));
ort.env.wasm.numThreads = 1;
const config = JSON.parse(fs.readFileSync(path.join(modelsDir, "hark_config.json"), "utf8"));
const espBin = parseEspV5Bin(fs.readFileSync(path.join(modelsDir, "stage1_v5.bin")));
const bgBank = parseBgBankV5(fs.readFileSync(path.join(modelsDir, "bg_bank_v5.bin")));
const qcSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "query_compiler_v5.onnx")), {{ executionProviders: ["wasm"] }});
const s2TextSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "stage2_text_v5.onnx")), {{ executionProviders: ["wasm"] }});
const s2AudioSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "stage2_audio_v5.onnx")), {{ executionProviders: ["wasm"] }});
const target = await enrollPhraseV5("Okay PAI", "en", config, ort, {{ qcSession, s2TextSession, espBin, bgBank }}, "balanced");
const front = new WhisperLogMel80Frontend(config.stage2);
const b = fs.readFileSync({json.dumps(str(noise_f32))});
const mel = front.compute(new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4));
const st = target.s2Text;
const out = await s2AudioSession.run({{
  log_mel: new ort.Tensor("float32", mel.data, mel.shape),
  q_ctx: new ort.Tensor("float32", st.q_ctx.data, st.q_ctx.dims),
  q_lat: new ort.Tensor("float32", st.q_lat.data, st.q_lat.dims),
  q_sal: new ort.Tensor("float32", st.q_sal.data, st.q_sal.dims),
  q_pad: new ort.Tensor("bool", st.q_pad.data, st.q_pad.dims),
}});
console.log(JSON.stringify({{ noiseLogit: out[s2AudioSession.outputNames[0]].data[0] }}));
"""
    noise_proc = subprocess.run([node, "--input-type=module", "-e", noise_runner], check=True, capture_output=True, text=True)
    js_noise = float(json.loads(noise_proc.stdout.strip().splitlines()[-1])["noiseLogit"])
    assert abs(js_noise - py_noise) <= 0.25
