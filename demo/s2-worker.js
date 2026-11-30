// Stage-2 verifier (Whisper-Base audio-text model) in its own worker.
//
// Stage 2 is by far the heaviest step. Running it here keeps the Stage-1 worker
// streaming in real time, so the UI and wake-word switching stay responsive even
// on devices where one verification takes seconds (e.g. no JIT on iOS Lockdown Mode).
//
// The Stage-1 worker owns the decision logic; this worker only scores 2 s windows.
// It receives the ONNX runtime wasm and model bytes over a MessagePort from the
// Stage-1 worker, so nothing is downloaded twice.

let port = null;
let session = null;
let front = null;
let ort = null;
let queue = Promise.resolve();

async function setup({ ortWasm, s2Bytes, s2Cfg }) {
  const [ortMod, dsp] = await Promise.all([
    import("./vendor/ort.wasm.min.mjs"),
    import("./hark-dsp.js?v=5"),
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

async function verify({ id, win, allIds, allLens, rows, lmax }) {
  const tMel = performance.now();
  const mel = front.compute(win);
  const tRun = performance.now();
  const out = await session.run({
    log_mel: new ort.Tensor("float32", mel.data, mel.shape),
    all_ids: new ort.Tensor("int64", allIds, [rows, lmax]),
    all_lens: new ort.Tensor("int64", allLens, [rows]),
  });
  port.postMessage({
    type: "verified",
    id,
    s2Logit: out.logit.data[0],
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
