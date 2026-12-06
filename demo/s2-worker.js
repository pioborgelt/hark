// Stage-2 verifier (Hark v0.5 Dynamic-INT8 Whisper-Base audio verifier) in its own worker.
//
// Stage 2 is the heaviest step. Running it here keeps the Stage-1 worker streaming
// in real time so the UI and wake-word switching stay responsive on every device.
// Text cohort tensors (`q_ctx, q_lat, q_sal, q_pad`) are encoded once at enroll time
// and cached here, so verification only runs the audio encoder + cross-attention.

let port = null;
let session = null;
let front = null;
let ort = null;
let cachedText = null;
let queue = Promise.resolve();

async function setup({ ortWasm, s2Bytes, s2Cfg }) {
  const [ortMod, dsp] = await Promise.all([
    import("./vendor/ort.wasm.min.mjs"),
    import("./hark-dsp.js?v=6"),
  ]);
  ort = ortMod;
  ort.env.wasm.wasmPaths = new URL("./vendor/", self.location.href).href;
  ort.env.wasm.wasmBinary = ortWasm;
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(new Uint8Array(s2Bytes), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  front = new dsp.WhisperLogMel80Frontend(s2Cfg);
}

function setTargetText({ s2Text }) {
  if (!s2Text) {
    cachedText = null;
    return;
  }
  const padBool = new Uint8Array(s2Text.q_pad.data);
  cachedText = {
    q_ctx: new ort.Tensor("float32", new Float32Array(s2Text.q_ctx.data), s2Text.q_ctx.dims),
    q_lat: new ort.Tensor("float32", new Float32Array(s2Text.q_lat.data), s2Text.q_lat.dims),
    q_sal: new ort.Tensor("float32", new Float32Array(s2Text.q_sal.data), s2Text.q_sal.dims),
    q_pad: new ort.Tensor("bool", padBool, s2Text.q_pad.dims),
  };
}

async function verify({ id, win }) {
  if (!cachedText) {
    throw new Error("No active Stage-2 target");
  }
  const tMel = performance.now();
  const mel = front.compute(win);
  const tRun = performance.now();
  const out = await session.run({
    log_mel: new ort.Tensor("float32", mel.data, mel.shape),
    ...cachedText,
  });
  const outName = session.outputNames[0];
  port.postMessage({
    type: "verified",
    id,
    s2Logit: out[outName].data[0],
    melMs: tRun - tMel,
    s2Ms: performance.now() - tRun,
  });
}

function onPortMessage(ev) {
  const msg = ev.data;
  if (!msg) return;
  if (msg.type === "setup") {
    queue = queue.then(async () => {
      try {
        await setup(msg);
        port.postMessage({ type: "ready" });
      } catch (err) {
        port.postMessage({ type: "setup_error", message: err?.message || String(err) });
      }
    });
  } else if (msg.type === "set_target") {
    queue = queue.then(() => {
      setTargetText(msg);
    });
  } else if (msg.type === "verify") {
    queue = queue.then(() =>
      verify(msg).catch((err) =>
        port.postMessage({ type: "verify_error", id: msg.id, message: err?.message || String(err) })
      )
    );
  }
}

self.onmessage = (ev) => {
  if (ev.data?.type === "port") {
    port = ev.ports[0];
    port.onmessage = onPortMessage;
  }
};
