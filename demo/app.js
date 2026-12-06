const phraseField = document.getElementById("phraseField");
const phraseInput = document.getElementById("phraseInput");
const alignmentDisplay = document.getElementById("alignmentDisplay");
const editPhraseBtn = document.getElementById("editPhraseBtn");
const editPhraseLabel = document.getElementById("editPhraseLabel");
const presetBtns = Array.from(document.querySelectorAll(".preset-btn"));
const enrollError = document.getElementById("enrollError");

const dropOverlay = document.getElementById("dropOverlay");
const audioPill = document.getElementById("audioPill");
const statePill = document.getElementById("statePill");
const streamStateLabel = document.getElementById("streamStateLabel");
const scopeCanvas = document.getElementById("scopeCanvas");
const scopeCtx = scopeCanvas.getContext("2d");

const micBtn = document.getElementById("micBtn");
const micBtnLabel = document.getElementById("micBtnLabel");
const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const sensitivityBtns = Array.from(document.querySelectorAll(".opt-btn"));

const statusBar = document.getElementById("statusBar");
const triggerState = document.getElementById("triggerState");
const inspectorToggle = document.getElementById("inspectorToggle");
const inspectorDrawer = document.getElementById("inspectorDrawer");

const rmsVal = document.getElementById("rmsVal");
const rmsBar = document.getElementById("rmsBar");
const s1Val = document.getElementById("s1Val");
const s1Bar = document.getElementById("s1Bar");
const s2Val = document.getElementById("s2Val");
const s2Bar = document.getElementById("s2Bar");
const thresholdReadout = document.getElementById("thresholdReadout");
const variantMeta = document.getElementById("variantMeta");

const logEmpty = document.getElementById("logEmpty");
const logList = document.getElementById("logList");
const clearLogBtn = document.getElementById("clearLogBtn");

const VALID_LANGS = new Set(["en", "de", "sv", "fr", "es", "it", "nl", "pl"]);
const VALID_SENS = new Set(["strict", "balanced", "sensitive"]);
const params = new URLSearchParams(window.location.search);

let activeLang = VALID_LANGS.has(params.get("lang")) ? params.get("lang") : "en";
let activeSensitivity = VALID_SENS.has(params.get("sensitivity")) ? params.get("sensitivity") : "balanced";
const bootSensitivity = activeSensitivity;
let chimeEnabled = true;

if (params.get("phrase")) {
  phraseInput.value = params.get("phrase");
}

function syncSensitivityUI() {
  for (const btn of sensitivityBtns) {
    const isActive = btn.dataset.sensitivity === activeSensitivity;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-checked", isActive ? "true" : "false");
  }
}

function syncPresetsUI() {
  const cur = phraseInput.value.trim().toLowerCase();
  for (const btn of presetBtns) {
    btn.classList.toggle("active", btn.dataset.phrase.toLowerCase() === cur);
  }
}

syncSensitivityUI();
syncPresetsUI();

let engineReady = false;
let bootProgress = 0.02;
let currentTarget = null;
let enrollReqId = 0;
let pendingEnroll = false;
let activeStreamEpoch = 0;
let debounceTimer = null;

let isListening = false;
let audioCtx = null;
let micStream = null;
let workletNode = null;
let analyser = null;
let waveBuf = null;

let totalHits = 0;
let charSpanEls = [];
let displayedFrontier = 0;
let frontierHoldUntil = 0;
let triggerHighlightUntil = 0;
let triggerPulseAt = -1e9;
let verifyingActive = false;
let flashTimeout = null;
let statePillResetTimeout = null;
let clipAlignUntil = 0;

// --- Clean Silk Waveform Inside Pill ---
const WAVE_POINTS = 56;
const smoothWave = new Float32Array(WAVE_POINTS);
let waveW = 480;
let waveH = 44;
let smoothRms = 0;

// Cobalt signal RGB (#6894FF)
const SIG_R = 104;
const SIG_G = 148;
const SIG_B = 255;

const worker = new Worker("./worker.js?v=13");
// Stage 2 gets its own worker so a slow verification never stalls Stage 1 or the UI.
// The two workers talk directly over a MessageChannel.
const s2Worker = new Worker("./s2-worker.js?v=2");
{
  const channel = new MessageChannel();
  s2Worker.postMessage({ type: "port" }, [channel.port2]);
  worker.postMessage({ type: "s2_port" }, [channel.port1]);
}

function playTriggerChime() {
  if (!chimeEnabled) return;
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = audioCtx && audioCtx.state === "running" ? audioCtx : new Ctx();
    const now = ctx.currentTime;

    const notes = [
      { freq: 783.99, start: 0.0, dur: 0.16, peak: 0.045 },
      { freq: 1174.66, start: 0.055, dur: 0.24, peak: 0.04 },
    ];
    for (const n of notes) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(n.freq, now + n.start);
      gain.gain.setValueAtTime(0.0001, now + n.start);
      gain.gain.exponentialRampToValueAtTime(n.peak, now + n.start + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + n.start + n.dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + n.start);
      osc.stop(now + n.start + n.dur + 0.01);
    }

    if (ctx !== audioCtx) {
      setTimeout(() => ctx.close().catch(() => {}), 420);
    }
  } catch {
    // Ignore audio output errors
  }
}

function showError(message) {
  enrollError.textContent = message;
  enrollError.classList.add("visible");
}

function clearError() {
  enrollError.textContent = "";
  enrollError.classList.remove("visible");
}

function setStatePill(mode, text) {
  statePill.className = `pill-status ${mode}`;
  streamStateLabel.textContent = text;
}

function syncAlignMode() {
  const inputFocused = document.activeElement === phraseInput;
  const hasText = phraseInput.value.trim().length > 0;
  const hasError = enrollError.classList.contains("visible");
  const showAlign =
    (isListening || performance.now() < clipAlignUntil) &&
    !inputFocused &&
    hasText &&
    !hasError &&
    charSpanEls.length > 0;
  phraseField.classList.toggle("align-mode", showAlign);
  phraseField.classList.toggle("is-editing", inputFocused);
  editPhraseLabel.textContent = inputFocused ? "Clear" : "Edit";
  editPhraseBtn.setAttribute("aria-label", inputFocused ? "Clear wake phrase" : "Edit wake phrase");
  editPhraseBtn.title = inputFocused ? "Clear wake phrase" : "Edit wake phrase";
}

function renderTarget(target) {
  currentTarget = target;
  clearError();

  thresholdReadout.textContent = `s1 ≥ ${target.s1Threshold.toFixed(2)} · comb ≥ ${target.combinedThreshold.toFixed(2)}`;
  const foilsPreview = (target.foils || []).slice(0, 3).join(", ");
  variantMeta.textContent = `${(target.packetBytes / 1024).toFixed(1)} KB · foils: ${foilsPreview}`;

  alignmentDisplay.innerHTML = "";
  const chars = target.displayChars || [];
  const rawPhrase = target.phrase || chars.join("");
  const rawChars = Array.from(rawPhrase);
  const useRawCase = rawChars.length === chars.length;

  charSpanEls = new Array(chars.length);
  let wordEl = null;

  for (let i = 0; i < chars.length; i++) {
    const ch = useRawCase ? rawChars[i] : chars[i];
    if (chars[i] === " ") {
      wordEl = null;
      const spaceMarker = document.createElement("span");
      spaceMarker.style.display = "none";
      charSpanEls[i] = spaceMarker;
      continue;
    }
    if (!wordEl) {
      wordEl = document.createElement("span");
      wordEl.className = "align-word";
      alignmentDisplay.appendChild(wordEl);
    }
    const span = document.createElement("span");
    span.className = "align-char";
    span.textContent = ch;
    wordEl.appendChild(span);
    charSpanEls[i] = span;
  }

  displayedFrontier = 0;
  syncPresetsUI();
  syncAlignMode();
}

function updateCharAlignment(frontierCount, isTriggered = false) {
  const now = performance.now();
  if (isTriggered) {
    triggerHighlightUntil = now + 900;
  }
  if (now < triggerHighlightUntil) {
    for (const el of charSpanEls) {
      if (!el) continue;
      el.classList.remove("lit");
      el.classList.add("triggered");
    }
    return;
  }

  if (frontierCount >= displayedFrontier) {
    displayedFrontier = frontierCount;
    if (frontierCount > 0) frontierHoldUntil = now + 240;
  } else if (now > frontierHoldUntil) {
    displayedFrontier = frontierCount;
  }

  for (let i = 0; i < charSpanEls.length; i++) {
    const el = charSpanEls[i];
    if (!el) continue;
    el.classList.remove("triggered");
    el.classList.toggle("lit", i < displayedFrontier);
  }
}

function appendLogEvent(ev, isHit, sourceLabel = null) {
  logEmpty.style.display = "none";
  const row = document.createElement("div");
  row.className = `log-item ${isHit ? "hit" : "miss"}`;

  const timeStr = new Date().toLocaleTimeString([], {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const srcPrefix = sourceLabel ? `${sourceLabel} @ ${ev.time.toFixed(2)}s` : timeStr;

  const left = document.createElement("div");
  left.className = "log-left";

  const badge = document.createElement("span");
  badge.className = `log-badge ${isHit ? "hit" : "miss"}`;
  badge.textContent = isHit ? "detected" : "rejected";

  const phraseSpan = document.createElement("span");
  phraseSpan.className = "log-phrase";
  phraseSpan.textContent = ev.phrase;

  left.append(badge, phraseSpan);

  const right = document.createElement("div");
  right.className = "log-scores";
  right.textContent = `${srcPrefix} · s1 ${ev.s1_score.toFixed(2)} · s2 ${ev.s2_logit.toFixed(2)} · comb ${ev.combined_score.toFixed(2)} / ${ev.threshold.toFixed(2)}`;

  row.append(left, right);
  logList.prepend(row);
  while (logList.children.length > 30) {
    logList.removeChild(logList.lastChild);
  }
}

function handleDetectionsAndMisses(detections, nearMisses, sourceLabel = null) {
  for (const det of detections) {
    totalHits += 1;

    s2Val.textContent = `${det.s2_logit >= 0 ? "+" : ""}${det.s2_logit.toFixed(2)}`;
    const s2Pct = Math.max(5, Math.min(100, ((det.s2_logit + 2.0) / 14.0) * 100));
    s2Bar.style.width = `${s2Pct}%`;

    statusBar.classList.remove("rejected");
    statusBar.classList.add("hit");
    triggerState.textContent = sourceLabel
      ? `Detected in ${sourceLabel} · score ${det.combined_score.toFixed(2)}`
      : `Detected "${det.phrase}" · score ${det.combined_score.toFixed(2)}`;

    audioPill.classList.add("detected-flash");
    setStatePill("triggered", "Detected");
    triggerPulseAt = performance.now();
    verifyingActive = false;

    clearTimeout(flashTimeout);
    flashTimeout = setTimeout(() => {
      audioPill.classList.remove("detected-flash");
    }, 900);

    clearTimeout(statePillResetTimeout);
    statePillResetTimeout = setTimeout(() => {
      if (isListening) {
        setStatePill("listening", "Listening");
      } else if (engineReady) {
        setStatePill("ready", "Ready");
      }
    }, 1150);

    if (sourceLabel && !isListening) {
      clipAlignUntil = performance.now() + 1400;
      syncAlignMode();
      setTimeout(syncAlignMode, 1450);
    }

    updateCharAlignment(charSpanEls.length, true);
    playTriggerChime();
    appendLogEvent(det, true, sourceLabel);
  }

  for (const miss of nearMisses) {
    s2Val.textContent = `rej ${miss.s2_logit.toFixed(2)}`;
    s2Bar.style.width = `${Math.max(4, Math.min(100, ((miss.s2_logit + 6.0) / 14.0) * 100))}%`;
    verifyingActive = false;
    if (detections.length === 0) {
      statusBar.classList.remove("hit");
      statusBar.classList.add("rejected");
      triggerState.textContent = `Near-miss rejected (${miss.combined_score.toFixed(2)} < ${miss.threshold.toFixed(2)})`;
    }
    appendLogEvent(miss, false, sourceLabel);
  }
}

// --- Clean Silk Wave Canvas Renderer ---
function resizeWave() {
  const rect = scopeCanvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  waveW = rect.width;
  waveH = rect.height;
  scopeCanvas.width = Math.round(rect.width * dpr);
  scopeCanvas.height = Math.round(rect.height * dpr);
  scopeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

const waveResizeObserver = new ResizeObserver(resizeWave);
waveResizeObserver.observe(scopeCanvas);
resizeWave();

function lerpCobalt(t, alpha) {
  const r = Math.round(237 + (SIG_R - 237) * t);
  const g = Math.round(240 + (SIG_G - 240) * t);
  const b = Math.round(243 + (SIG_B - 243) * t);
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}

function strokeWaveCurve(ctx, w, midY, ampArr, scaleY, phaseShift, strokeStyle, lineWidth) {
  const N = ampArr.length;
  ctx.beginPath();
  for (let i = 0; i < N; i++) {
    const u = i / (N - 1);
    const x = u * w;
    // Smooth raised-cosine taper so wave meets center cleanly at both pill ends
    const env = Math.pow(Math.sin(u * Math.PI), 1.35);
    const idx = Math.min(N - 1, Math.max(0, Math.round(i + phaseShift)));
    const y = midY + ampArr[idx] * scaleY * env;
    if (i === 0) {
      ctx.moveTo(x, y);
    } else {
      const prevU = (i - 1) / (N - 1);
      const prevX = prevU * w;
      const prevEnv = Math.pow(Math.sin(prevU * Math.PI), 1.35);
      const prevIdx = Math.min(N - 1, Math.max(0, Math.round(i - 1 + phaseShift)));
      const prevY = midY + ampArr[prevIdx] * scaleY * prevEnv;
      const mx = (prevX + x) * 0.5;
      const my = (prevY + y) * 0.5;
      ctx.quadraticCurveTo(prevX, prevY, mx, my);
    }
  }
  ctx.lineTo(w, midY);
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  ctx.stroke();
}

function renderWave(now) {
  const ctx = scopeCtx;
  const w = waveW;
  const h = waveH;
  const midY = h * 0.5;
  const tSec = now * 0.001;

  ctx.clearRect(0, 0, w, h);

  // Loading progress along the center line
  if (!engineReady) {
    ctx.strokeStyle = "rgba(237, 240, 243, 0.10)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    const progW = Math.max(8, w * Math.min(1, bootProgress));
    ctx.strokeStyle = "rgba(237, 240, 243, 0.85)";
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(progW, midY);
    ctx.stroke();

    requestAnimationFrame(renderWave);
    return;
  }

  // Trigger pulse timing (0..1 over 950ms)
  const hitAge = now - triggerPulseAt;
  const hitActive = hitAge >= 0 && hitAge < 950;
  const hitT = hitActive ? hitAge / 950 : 1;
  const colorMix = hitActive ? Math.pow(1 - hitT, 1.5) : 0;

  let rms = 0;
  if (isListening && analyser && waveBuf) {
    analyser.getFloatTimeDomainData(waveBuf);
    let sumSq = 0;
    for (let i = 0; i < waveBuf.length; i++) sumSq += waveBuf[i] * waveBuf[i];
    rms = Math.min(1, Math.sqrt(sumSq / waveBuf.length) * 6.0);

    const step = waveBuf.length / WAVE_POINTS;
    for (let i = 0; i < WAVE_POINTS; i++) {
      const idx = Math.min(waveBuf.length - 1, Math.floor(i * step));
      // Blend real sample with subtle living carrier so quiet silence stays gently alive
      const quietBreath = 0.045 * Math.sin(tSec * 2.6 + i * 0.24);
      const liveSample = Math.max(-1, Math.min(1, waveBuf[idx] * 4.2));
      const target = Math.abs(liveSample) > 0.03 ? liveSample : quietBreath;
      smoothWave[i] += (target - smoothWave[i]) * 0.34;
    }
  } else {
    for (let i = 0; i < WAVE_POINTS; i++) {
      const target = hitActive
        ? Math.sin(i * 0.35 - tSec * 12) * Math.pow(1 - hitT, 1.8) * 0.65
        : 0;
      smoothWave[i] += (target - smoothWave[i]) * 0.16;
    }
  }
  smoothRms += (rms - smoothRms) * (rms > smoothRms ? 0.35 : 0.14);

  // Subtle center reference line when idle
  if (!isListening && !hitActive) {
    ctx.strokeStyle = "rgba(237, 240, 243, 0.13)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();
  } else {
    const maxAmp = h * 0.44;
    const boost = hitActive ? 1 + (1 - hitT) * 0.35 : 1;

    // Subtle secondary echo curve
    strokeWaveCurve(
      ctx,
      w,
      midY,
      smoothWave,
      maxAmp * 0.62 * boost,
      -2,
      lerpCobalt(colorMix, 0.18 + smoothRms * 0.16 + colorMix * 0.24),
      1.2
    );

    // Primary crisp silk curve
    strokeWaveCurve(
      ctx,
      w,
      midY,
      smoothWave,
      maxAmp * boost,
      0,
      lerpCobalt(colorMix, 0.42 + smoothRms * 0.54 + colorMix * 0.55),
      1.75
    );
  }

  // Subtle cobalt glint gliding across the line while Stage-2 verifies
  if (verifyingActive && isListening) {
    const sweepX = ((now * 0.38) % (w + 100)) - 50;
    const grad = ctx.createLinearGradient(sweepX - 45, 0, sweepX + 45, 0);
    grad.addColorStop(0, "rgba(104, 148, 255, 0)");
    grad.addColorStop(0.5, "rgba(136, 174, 255, 0.72)");
    grad.addColorStop(1, "rgba(104, 148, 255, 0)");
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();
  }

  // Expire alignment highlight cleanly between audio frames
  if (triggerHighlightUntil > 0 && now >= triggerHighlightUntil) {
    triggerHighlightUntil = 0;
    updateCharAlignment(0, false);
  }

  requestAnimationFrame(renderWave);
}

requestAnimationFrame(renderWave);

// --- Timing readout in Details (for diagnosing slow devices) ---
const perfMeta = document.getElementById("perfMeta");
const jitMeta = document.getElementById("jitMeta");
function jitProbe() {
  // plain float arithmetic: ~30 ms with a JIT, ~500 ms or more in an interpreter
  const t = performance.now();
  let x = 0.5;
  let y = 1.5;
  for (let i = 0; i < 20_000_000; i++) {
    x = x * 0.9999999 + y;
    y = y * 0.5 + 0.25;
  }
  return { ms: performance.now() - t, x };
}
let jitMainMs = null;
setTimeout(() => {
  jitMainMs = jitProbe().ms;
  worker.postMessage({ type: "jit_probe" });
}, 300);
const SLOW_JS_MS = 200;
const SLOW_STAGE2_MS = 3000;
const slowHint = document.getElementById("slowHint");
function showSlowHint() {
  slowHint.hidden = false;
}

function renderPerf(p) {
  if (p.s2Ms !== null && p.s2Ms > SLOW_STAGE2_MS) showSlowHint();
  const ms = (v) => (v === null || v === undefined ? "—" : `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`);
  perfMeta.textContent =
    `stage 1 ${ms(p.s1Ms)} per 80 ms · mel ${ms(p.melMs)} · stage 2 ${ms(p.s2Ms)} (${p.s2Runs} runs)` +
    ` · lag ${ms(p.queueLagMs)}`;
}

// --- Worker Messages ---
worker.onmessage = (e) => {
  const msg = e.data;
  if (!msg) return;

  if (msg.type === "jit_probe") {
    jitMeta.textContent = `js speed test: page ${Math.round(jitMainMs)} ms · worker ${Math.round(msg.ms)} ms`;
    // ~30 ms with a JIT, ~500 ms without; anything this slow means interpreted code
    if (msg.ms > SLOW_JS_MS) showSlowHint();
    return;
  }

  if (msg.type === "verdict") {
    if (typeof msg.epoch === "number" && msg.epoch < activeStreamEpoch) return;
    handleDetectionsAndMisses(msg.detections || [], msg.nearMisses || []);
    return;
  }

  if (msg.type === "status") {
    bootProgress = Math.max(bootProgress, msg.progress || 0);
    const pct = Math.round(bootProgress * 100);
    micBtnLabel.textContent = `Loading · ${pct}%`;
    setStatePill("loading", `${pct}%`);
    triggerState.textContent = msg.label || "Loading…";
    return;
  }

  if (msg.type === "ready") {
    engineReady = true;
    bootProgress = 1;
    micBtn.disabled = false;
    uploadBtn.disabled = false;
    micBtnLabel.textContent = "Start listening";
    setStatePill("ready", "Ready");
    renderTarget(msg.target);
    triggerState.textContent = "";

    const curPhrase = phraseInput.value.trim();
    if (
      (curPhrase && curPhrase !== msg.target.phrase) ||
      activeSensitivity !== bootSensitivity
    ) {
      requestEnroll();
    }
    return;
  }

  if (msg.type === "enrolled") {
    if (msg.requestId === enrollReqId) {
      pendingEnroll = false;
      if (typeof msg.epoch === "number") activeStreamEpoch = msg.epoch;
      renderTarget(msg.target);
      if (isListening) {
        verifyingActive = false;
        s1Val.textContent = "listening";
        s1Bar.style.width = "0%";
        s2Val.textContent = "standby";
        s2Bar.style.width = "0%";
        setStatePill("listening", "Listening");
        statusBar.classList.remove("hit", "rejected");
        triggerState.textContent = `Listening for "${msg.target.phrase}"`;
      }
    }
    return;
  }

  if (msg.type === "enroll_error") {
    if (msg.requestId === enrollReqId) {
      pendingEnroll = false;
      if (typeof msg.epoch === "number") activeStreamEpoch = msg.epoch;
      currentTarget = null;
      showError(msg.message);
      if (isListening) {
        verifyingActive = false;
        setStatePill("ready", "Paused");
        statusBar.classList.remove("hit", "rejected");
        triggerState.textContent = "Type a valid wake phrase to resume";
      }
      syncAlignMode();
    }
    return;
  }

  if (msg.type === "telemetry") {
    if (msg.perf) renderPerf(msg.perf);
    if (pendingEnroll || (typeof msg.epoch === "number" && msg.epoch < activeStreamEpoch)) {
      return;
    }

    if (typeof msg.rmsDbfs === "number") {
      rmsVal.textContent = `${msg.rmsDbfs.toFixed(1)} dB`;
      const levelPct = Math.max(0, Math.min(100, ((msg.rmsDbfs + 60) / 55) * 100));
      rmsBar.style.width = `${levelPct}%`;
    }

    if (msg.bestS1Score !== null && Number.isFinite(msg.bestS1Score)) {
      s1Val.textContent = msg.bestS1Score.toFixed(2);
      const s1Pct = Math.max(0, Math.min(100, ((msg.bestS1Score + 4.0) / 8.0) * 100));
      s1Bar.style.width = `${s1Pct}%`;
    } else {
      s1Val.textContent = "listening";
      s1Bar.style.width = "0%";
    }

    verifyingActive = Boolean(msg.pendingStage2);
    if (verifyingActive) {
      s2Val.textContent = "verifying…";
      if (performance.now() - triggerPulseAt > 950) {
        setStatePill("verifying", "Verifying");
      }
    } else if (isListening && performance.now() - triggerPulseAt > 1150) {
      setStatePill("listening", "Listening");
    }

    updateCharAlignment(msg.frontierChars || 0, false);
    handleDetectionsAndMisses(msg.detections || [], msg.nearMisses || []);
    return;
  }

  if (msg.type === "clip_result") {
    uploadBtn.disabled = false;
    setStatePill(isListening ? "listening" : "ready", isListening ? "Listening" : "Ready");
    const hasDet = (msg.detections || []).length > 0;
    updateCharAlignment(msg.peakFrontier || 0, hasDet);
    handleDetectionsAndMisses(msg.detections || [], msg.nearMisses || [], msg.fileName);
    if (!hasDet && (msg.nearMisses || []).length === 0) {
      statusBar.classList.remove("hit", "rejected");
      triggerState.textContent = `No match in "${msg.fileName}" (${msg.durationSec}s)`;
    }
    return;
  }

  if (msg.type === "error") {
    showError(msg.message || "Engine error");
    setStatePill("loading", "Error");
    triggerState.textContent = msg.message || "Engine error";
  }
};

// --- Enrollment & Controls ---
function requestEnroll() {
  if (!engineReady) return;
  enrollReqId += 1;
  pendingEnroll = true;
  if (isListening) {
    verifyingActive = false;
    displayedFrontier = 0;
    triggerHighlightUntil = 0;
    updateCharAlignment(0, false);
    statusBar.classList.remove("hit", "rejected");
    setStatePill("verifying", "Updating");
    triggerState.textContent = "Switching wake word…";
  }
  worker.postMessage({
    type: "enroll",
    requestId: enrollReqId,
    phrase: phraseInput.value,
    language: activeLang,
    sensitivity: activeSensitivity,
  });
}

phraseInput.addEventListener("input", () => {
  syncPresetsUI();
  if (engineReady && isListening) {
    pendingEnroll = true;
  }
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(requestEnroll, 180);
});

phraseInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    clearTimeout(debounceTimer);
    requestEnroll();
    if (isListening) phraseInput.blur();
  } else if (e.key === "Escape") {
    phraseInput.blur();
  }
});

phraseInput.addEventListener("focus", syncAlignMode);
phraseInput.addEventListener("blur", syncAlignMode);

function focusPhraseEditor(selectAll = false) {
  phraseField.classList.remove("align-mode");
  phraseInput.focus();
  if (selectAll) {
    phraseInput.select();
  } else {
    const len = phraseInput.value.length;
    phraseInput.setSelectionRange(len, len);
  }
  syncAlignMode();
}

alignmentDisplay.addEventListener("click", () => focusPhraseEditor(false));
alignmentDisplay.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    focusPhraseEditor(false);
  }
});

editPhraseBtn.addEventListener("mousedown", (e) => {
  // Keep focus intact when clicking Clear while editing
  if (document.activeElement === phraseInput) {
    e.preventDefault();
  }
});

editPhraseBtn.addEventListener("click", () => {
  if (document.activeElement === phraseInput) {
    phraseInput.value = "";
    syncPresetsUI();
    if (engineReady && isListening) {
      pendingEnroll = true;
    }
    clearTimeout(debounceTimer);
    requestEnroll();
    phraseInput.focus();
  } else {
    focusPhraseEditor(true);
  }
});

for (const btn of sensitivityBtns) {
  btn.addEventListener("click", () => {
    activeSensitivity = btn.dataset.sensitivity;
    syncSensitivityUI();
    clearTimeout(debounceTimer);
    requestEnroll();
  });
}

for (const btn of presetBtns) {
  btn.addEventListener("click", () => {
    phraseInput.value = btn.dataset.phrase;
    activeLang = btn.dataset.lang || "en";
    syncPresetsUI();
    clearTimeout(debounceTimer);
    requestEnroll();
  });
}


inspectorToggle.addEventListener("click", () => {
  const expanded = inspectorToggle.getAttribute("aria-expanded") === "true";
  inspectorToggle.setAttribute("aria-expanded", expanded ? "false" : "true");
  inspectorDrawer.hidden = expanded;
});

clearLogBtn.addEventListener("click", () => {
  logList.innerHTML = "";
  logEmpty.style.display = "block";
});

// --- Microphone Streaming ---
async function startMicrophone() {
  clearError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Microphone access requires HTTPS or localhost.");
    return;
  }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: true,
      },
    });
    const Ctx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctx();
    await audioCtx.audioWorklet.addModule("./audio-worklet.js?v=5");
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }

    worker.postMessage({ type: "reset" });
    const source = audioCtx.createMediaStreamSource(micStream);

    // Lightweight read-only analyser for smooth waveform ribbon
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.5;
    waveBuf = new Float32Array(analyser.fftSize);
    source.connect(analyser);

    workletNode = new AudioWorkletNode(audioCtx, "hark-mic-processor");
    workletNode.port.onmessage = (ev) => {
      const chunk = ev.data;
      worker.postMessage({ type: "audio", samples: chunk, sentAt: Date.now() }, [chunk.buffer]);
    };
    source.connect(workletNode);

    isListening = true;
    audioPill.classList.add("listening");
    micBtn.classList.add("listening");
    micBtnLabel.textContent = "Stop listening";
    setStatePill("listening", "Listening");
    statusBar.classList.remove("hit", "rejected");
    triggerState.textContent = `Listening for "${currentTarget?.phrase || phraseInput.value}"`;

    if (document.activeElement === phraseInput) {
      phraseInput.blur();
    }
    syncAlignMode();
  } catch (err) {
    showError(`Microphone error: ${err?.message || err}`);
    stopMicrophone();
  }
}

function stopMicrophone() {
  if (workletNode) {
    workletNode.port.onmessage = null;
    workletNode.disconnect();
    workletNode = null;
  }
  if (analyser) {
    analyser.disconnect();
    analyser = null;
    waveBuf = null;
  }
  if (micStream) {
    for (const track of micStream.getTracks()) track.stop();
    micStream = null;
  }
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
  isListening = false;
  verifyingActive = false;
  audioPill.classList.remove("listening");
  micBtn.classList.remove("listening");
  micBtnLabel.textContent = engineReady ? "Start listening" : "Loading…";
  setStatePill(engineReady ? "ready" : "loading", engineReady ? "Ready" : "Loading");
  rmsVal.textContent = "— dB";
  rmsBar.style.width = "0%";
  s1Val.textContent = "idle";
  s1Bar.style.width = "0%";
  updateCharAlignment(0, false);
  syncAlignMode();
  if (engineReady) {
    statusBar.classList.remove("hit", "rejected");
    triggerState.textContent = "";
  }
}

micBtn.addEventListener("click", () => {
  if (isListening) {
    stopMicrophone();
  } else {
    startMicrophone();
  }
});

// --- Audio File Upload & Full-Page Drag-and-Drop ---
async function testAudioFile(file) {
  if (!file || !engineReady) return;
  clearError();
  uploadBtn.disabled = true;
  setStatePill("verifying", "Analyzing");
  triggerState.textContent = `Analyzing "${file.name}"…`;
  try {
    const ab = await file.arrayBuffer();
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const decodeCtx = new Ctx();
    const decoded = await decodeCtx.decodeAudioData(ab);
    await decodeCtx.close().catch(() => {});

    const targetLen = Math.max(1, Math.ceil(decoded.duration * 16000));
    const offline = new OfflineAudioContext(1, targetLen, 16000);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    const mono16k = new Float32Array(rendered.getChannelData(0));

    worker.postMessage(
      {
        type: "test_clip",
        fileName: file.name,
        samples: mono16k,
      },
      [mono16k.buffer]
    );
  } catch (err) {
    uploadBtn.disabled = false;
    setStatePill(isListening ? "listening" : "ready", isListening ? "Listening" : "Ready");
    showError(`Could not decode audio file: ${err?.message || err}`);
  }
}

uploadBtn.addEventListener("click", () => {
  fileInput.value = "";
  fileInput.click();
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) testAudioFile(file);
});

let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  if (!engineReady) return;
  e.preventDefault();
  dragDepth += 1;
  dropOverlay.classList.add("visible");
});

window.addEventListener("dragover", (e) => {
  if (!engineReady) return;
  e.preventDefault();
});

window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) {
    dropOverlay.classList.remove("visible");
  }
});

window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.remove("visible");
  const file = e.dataTransfer?.files?.[0];
  if (file && engineReady) {
    testAudioFile(file);
  }
});

// Boot worker
worker.postMessage({
  type: "init",
  phrase: phraseInput.value,
  language: activeLang,
  sensitivity: activeSensitivity,
});
