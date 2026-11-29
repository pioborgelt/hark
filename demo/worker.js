let ort = null;
let dsp = null;
let HarkWebStream = null;

let config = null;
let sessions = null;
let stream = null;
let currentTarget = null;
let currentSensitivity = "balanced";
let latestEnrollReqId = 0;
let appliedEnrollReqId = 0;
let streamEpoch = 0;

// Serialize all ONNX session & stream operations so WASM calls never overlap.
let opQueue = Promise.resolve();
function enqueue(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

async function fetchBytesWithProgress(url, onChunk) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to load ${url} (${resp.status})`);
  }
  if (!resp.body) {
    const ab = await resp.arrayBuffer();
    onChunk(ab.byteLength);
    return new Uint8Array(ab);
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
    onChunk(value.byteLength);
  }
  const merged = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return merged;
}

function publicTargetSummary(t) {
  return {
    name: t.name,
    phrase: t.phrase,
    normalizedPhrase: t.normalizedPhrase,
    language: t.language,
    displayChars: t.displayChars,
    L: t.L,
    packetBytes: t.packetBytes,
    foils: t.foils,
    s1Threshold: t.s1Threshold,
    vWeight: t.vWeight,
    combinedThreshold: t.combinedThreshold,
  };
}

async function initialize({ phrase = "Hey Jarvis", language = "en", sensitivity = "balanced" }) {
  self.postMessage({ type: "status", phase: "loading", label: "Loading runtime…", progress: 0.02 });

  [ort, dsp, { HarkWebStream }] = await Promise.all([
    import("./vendor/ort.wasm.min.mjs"),
    import("./hark-dsp.js?v=5"),
    import("./hark-stream.js?v=5"),
  ]);

  // Approximate uncompressed total (~43.5 MB across ORT WASM + Hark-v4 INT8 models)
  const expectedTotal = 43_500_000;
  let loadedBytes = 0;
  const onBytes = (delta, label) => {
    loadedBytes += delta;
    const progress = Math.min(0.92, loadedBytes / expectedTotal);
    self.postMessage({ type: "status", phase: "loading", label, progress });
  };

  const cfgResp = await fetch("./models/hark_config.json?v=4");
  if (!cfgResp.ok) throw new Error(`Failed to load hark_config.json (${cfgResp.status})`);
  config = await cfgResp.json();

  const [ortWasm, s1Bytes, qcBytes, s2Bytes] = await Promise.all([
    fetchBytesWithProgress("./vendor/ort-wasm-simd-threaded.wasm", (d) => onBytes(d, "Loading engine…")),
    fetchBytesWithProgress("./models/stage1_v4.onnx", (d) => onBytes(d, "Loading models…")),
    fetchBytesWithProgress("./models/query_compiler_v4.onnx", (d) => onBytes(d, "Loading models…")),
    fetchBytesWithProgress("./models/stage2_v4.onnx", (d) => onBytes(d, "Loading models…")),
  ]);

  self.postMessage({ type: "status", phase: "compiling", label: "Almost ready…", progress: 0.95 });

  ort.env.wasm.wasmPaths = new URL("./vendor/", self.location.href).href;
  ort.env.wasm.wasmBinary = ortWasm;
  ort.env.wasm.numThreads = 1;

  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const [s1Session, qcSession, s2Session] = await Promise.all([
    ort.InferenceSession.create(s1Bytes, opts),
    ort.InferenceSession.create(qcBytes, opts),
    ort.InferenceSession.create(s2Bytes, opts),
  ]);
  sessions = { s1Session, qcSession, s2Session };

  currentSensitivity = sensitivity;
  currentTarget = await dsp.enrollPhraseV4(phrase, language, config, ort, qcSession, currentSensitivity);
  stream = new HarkWebStream({
    ort,
    s1Session,
    s2Session,
    config,
    target: currentTarget,
  });

  self.postMessage({
    type: "ready",
    target: publicTargetSummary(currentTarget),
    version: config.version,
  });
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (!msg || !msg.type) return;

  if (msg.type === "init") {
    enqueue(async () => {
      try {
        await initialize(msg);
      } catch (err) {
        self.postMessage({ type: "error", message: err?.message || String(err) });
      }
    });
    return;
  }

  if (msg.type === "enroll") {
    latestEnrollReqId = msg.requestId || latestEnrollReqId + 1;
    enqueue(async () => {
      if (!config || !stream || !sessions) return;
      // Skip superseded enroll requests if the user kept typing
      if (msg.requestId && msg.requestId < latestEnrollReqId) return;
      try {
        if (msg.sensitivity) currentSensitivity = msg.sensitivity;
        currentTarget = await dsp.enrollPhraseV4(
          msg.phrase,
          msg.language || "en",
          config,
          ort,
          sessions.qcSession,
          currentSensitivity
        );
        stream.setTarget(currentTarget);
        streamEpoch += 1;
        appliedEnrollReqId = latestEnrollReqId;
        self.postMessage({
          type: "enrolled",
          requestId: msg.requestId,
          epoch: streamEpoch,
          target: publicTargetSummary(currentTarget),
        });
      } catch (err) {
        // Clear active target so stale audio cannot trigger on the previous phrase
        currentTarget = null;
        stream.setTarget(null);
        streamEpoch += 1;
        appliedEnrollReqId = latestEnrollReqId;
        self.postMessage({
          type: "enroll_error",
          requestId: msg.requestId,
          epoch: streamEpoch,
          message: err?.message || String(err),
        });
      }
    });
    return;
  }

  if (msg.type === "reset") {
    enqueue(async () => {
      if (stream) {
        stream.reset();
        streamEpoch += 1;
      }
    });
    return;
  }

  if (msg.type === "audio") {
    const reqAtArrival = latestEnrollReqId;
    enqueue(async () => {
      if (!stream) return;
      // Drop audio chunks queued before a pending wake-word change finishes
      if (latestEnrollReqId !== appliedEnrollReqId || reqAtArrival < latestEnrollReqId) {
        return;
      }
      const samples = msg.samples instanceof Float32Array ? msg.samples : new Float32Array(msg.samples);
      const res = await stream.push(samples);
      self.postMessage({
        type: "telemetry",
        epoch: streamEpoch,
        rmsDbfs: res.rmsDbfs,
        frontierChars: res.frontierChars,
        bestS1Score: res.bestS1Score,
        pendingStage2: res.pendingStage2,
        detections: res.detections,
        nearMisses: res.nearMisses,
      });
    });
    return;
  }

  if (msg.type === "test_clip") {
    enqueue(async () => {
      if (!stream || !sessions || !currentTarget) return;
      try {
        const samples = msg.samples instanceof Float32Array ? msg.samples : new Float32Array(msg.samples);
        const padded = new Float32Array(samples.length + 8000);
        padded.set(samples, 0);

        const clipStream = new HarkWebStream({
          ort,
          s1Session: sessions.s1Session,
          s2Session: sessions.s2Session,
          config,
          target: currentTarget,
        });
        const detections = [];
        const nearMisses = [];
        let peakFrontier = 0;
        for (let i = 0; i < padded.length; i += 1600) {
          const r = await clipStream.push(padded.subarray(i, i + 1600));
          if (r.frontierChars > peakFrontier) peakFrontier = r.frontierChars;
          detections.push(...r.detections);
          nearMisses.push(...r.nearMisses);
        }
        const fl = await clipStream.flush();
        detections.push(...fl.detections);
        nearMisses.push(...fl.nearMisses);

        self.postMessage({
          type: "clip_result",
          fileName: msg.fileName || "audio clip",
          durationSec: Math.round((samples.length / 16000) * 100) / 100,
          peakFrontier,
          detections,
          nearMisses,
        });
      } catch (err) {
        self.postMessage({ type: "error", message: err?.message || String(err) });
      }
    });
  }
};
