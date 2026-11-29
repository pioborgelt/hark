"""Verify syntax and numerical parity of the static Hark-v4 WebAssembly demo (`demo/`)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hark.audio import read_audio
from hark.streaming import HarkEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "demo"


def test_demo_js_syntax():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    for js_name in ("app.js", "worker.js", "hark-dsp.js", "hark-stream.js", "audio-worklet.js"):
        js_path = DEMO_DIR / js_name
        assert js_path.is_file(), f"Missing {js_path}"
        subprocess.run([node, "--check", str(js_path)], check=True)


def test_demo_v4_wasm_parity_against_pytorch(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    required = [
        DEMO_DIR / "models" / "stage1_v4.onnx",
        DEMO_DIR / "models" / "query_compiler_v4.onnx",
        DEMO_DIR / "models" / "stage2_v4.onnx",
        DEMO_DIR / "models" / "hark_config.json",
        DEMO_DIR / "vendor" / "ort-wasm-simd-threaded.wasm",
    ]
    if not all(p.is_file() for p in required):
        pytest.skip("Run scripts/export_web_demo.py first")

    wav_path = REPO_ROOT / "artifacts" / "round4-interim-reference" / "dev_okay_pai_padded.wav"
    if not wav_path.is_file():
        pytest.skip("Sample WAV clip not present locally")

    audio = np.concatenate([read_audio(str(wav_path)), np.zeros(8000, dtype=np.float32)])
    raw_f32 = tmp_path / "sample.f32"
    audio.tofile(raw_f32)

    eng = HarkEngine(threads=2)
    assert eng.is_v4
    enr = eng.enroll("Okay PAI", "en")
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
import {{ enrollPhraseV4 }} from {json.dumps(str(DEMO_DIR / "hark-dsp.js"))};
import {{ HarkWebStream }} from {json.dumps(str(DEMO_DIR / "hark-stream.js"))};

const vendorDir = {json.dumps(str(DEMO_DIR / "vendor"))};
const modelsDir = {json.dumps(str(DEMO_DIR / "models"))};

ort.env.wasm.wasmBinary = fs.readFileSync(path.join(vendorDir, "ort-wasm-simd-threaded.wasm"));
ort.env.wasm.numThreads = 1;
const config = JSON.parse(fs.readFileSync(path.join(modelsDir, "hark_config.json"), "utf8"));
const s1Session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "stage1_v4.onnx")), {{ executionProviders: ["wasm"] }});
const qcSession = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "query_compiler_v4.onnx")), {{ executionProviders: ["wasm"] }});
const s2Session = await ort.InferenceSession.create(fs.readFileSync(path.join(modelsDir, "stage2_v4.onnx")), {{ executionProviders: ["wasm"] }});

const buf = fs.readFileSync({json.dumps(str(raw_f32))});
const audio = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const target = await enrollPhraseV4("Okay PAI", "en", config, ort, qcSession, "balanced");
const multiTargets = [];
for (const [p, l] of [["Hallo Kühlschrank", "de"], ["Hej Hem", "sv"], ["Bonjour Maison", "fr"], ["Hola Casa", "es"], ["Ciao Casa", "it"], ["Hallo Huis", "nl"], ["Cześć Domu", "pl"]]) {{
  const t = await enrollPhraseV4(p, l, config, ort, qcSession, "balanced");
  multiTargets.push({{ phrase: t.phrase, lang: t.language, L: t.L, foils: t.foils.length }});
}}
const stream = new HarkWebStream({{ ort, s1Session, s2Session, config, target }});
const dets = [];
for (let i = 0; i < audio.length; i += 1600) {{
  const r = await stream.push(audio.subarray(i, i + 1600));
  dets.push(...r.detections);
}}
dets.push(...(await stream.flush()).detections);
console.log(JSON.stringify({{ dets, multiTargets }}));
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
    assert all(m["foils"] == 8 and m["L"] >= 4 for m in res["multiTargets"])

    js_det = res["dets"][0]
    py_det = py_dets[0]

    assert abs(js_det["time"] - py_det["time"]) <= 0.04
    assert abs(js_det["s1_score"] - py_det["s1_score"]) <= 0.015
    assert abs(js_det["s2_logit"] - py_det["s2_logit"]) <= 0.15
    assert abs(js_det["combined_score"] - py_det["combined_score"]) <= 0.10
