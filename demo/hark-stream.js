import { CausalLogMelNorm48Stream, EspV4Decoder, quantizeUnitToInt8 } from "./hark-dsp.js";

const FRAME_SAMPLES = 320; // 20 ms @ 16 kHz
const MAX_VERIFY_QUEUE = 3;

/**
 * Stateful Hark-v4 two-stage streaming wake-word session matching `hark.v4_runtime.HarkV4Stream`.
 * - Stage 1: Causal 543 KB INT8-folded `HarkEspV4Encoder` + `EspV4Decoder` (all 8 languages).
 * - Stage 2: 2.0 s Whisper-Base audio-text verifier (`stage2_v4.onnx`) with 8 deterministic foils.
 */
export class HarkWebStream {
  /**
   * `verify(window, target)` runs Stage 2 and resolves to `{ s2Logit, melMs, s2Ms }`.
   * With `asyncVerify` the stream does not wait for it: Stage 1 keeps running while
   * Stage 2 works in its own worker, and verdicts arrive later through `onVerdict`.
   * Without it (clip tests) `push`/`flush` wait and return the verdicts directly.
   */
  constructor({ ort, s1Session, config, target, verify, asyncVerify = false, onVerdict = null }) {
    this.perf = { melMs: null, s2Ms: null, s2Runs: 0 };
    this.ort = ort;
    this.s1 = s1Session;
    this.verify = verify;
    this.asyncVerify = asyncVerify;
    this.onVerdict = onVerdict;
    this.epoch = 0;
    this.verifyQueue = [];
    this.verifyInFlight = false;
    this.config = config;
    this.s1Cfg = config.stage1;
    this.s2Cfg = config.stage2;
    this.windowSamples = this.s2Cfg.window_samples || 32000;
    this.postFrames = this.s2Cfg.post_frames || 14;
    this.cooldownFrames = Math.max(1, Math.round((this.s2Cfg.cooldown_seconds ?? 1.2) / 0.02));
    this.maxAudioSamples = Math.max(16000 * 6, this.windowSamples * 3);
    this.target = target;
    this.reset();
  }

  setTarget(target) {
    this.target = target;
    this.reset();
  }

  _rebuildDecoder() {
    if (!this.target) {
      this.decoder = null;
      return;
    }
    this.decoder = new EspV4Decoder(
      this.target.qS8,
      this.target.sal,
      this.target.L,
      this.target.latDim,
      this.s1Cfg.fg_veto_scale,
      this.target.s1Threshold
    );
  }

  reset() {
    const { Tensor } = this.ort;
    this.frontend = new CausalLogMelNorm48Stream(this.s1Cfg);
    this.s1State = {
      stem_hist: new Tensor(
        "float32",
        new Float32Array(this.s1Cfg.bins * this.s1Cfg.stem_ctx),
        [1, this.s1Cfg.bins, this.s1Cfg.stem_ctx]
      ),
    };
    this.s1Cfg.block_ctxs.forEach((ctx, i) => {
      this.s1State[`b${i}`] = new Tensor(
        "float32",
        new Float32Array(this.s1Cfg.hidden * ctx),
        [1, this.s1Cfg.hidden, ctx]
      );
    });
    this.audioRing = new Float32Array(0);
    this.audioBase = 0;
    this.globalFrame = 0;
    this.pending = [];
    this.lastEmittedFrame = -100000;
    // drop queued Stage-2 work; a result still in flight is ignored via the epoch
    this.epoch += 1;
    this.verifyQueue = [];
    this._rebuildDecoder();
  }

  async push(samples) {
    if (!samples || samples.length === 0 || !this.target || !this.decoder) {
      return {
        detections: [],
        nearMisses: [],
        frontierChars: 0,
        bestS1Score: null,
        pendingStage2: false,
        rmsDbfs: -100,
      };
    }

    let sumSq = 0.0;
    for (let i = 0; i < samples.length; i++) sumSq += samples[i] * samples[i];
    const rms = Math.sqrt(sumSq / samples.length + 1e-12);
    const rmsDbfs = Math.round(20.0 * Math.log10(Math.max(rms, 1e-6)) * 10) / 10;

    // Append raw 16 kHz audio to ringbuffer for Stage-2 2.0 s Whisper window
    const mergedAudio = new Float32Array(this.audioRing.length + samples.length);
    mergedAudio.set(this.audioRing, 0);
    mergedAudio.set(samples, this.audioRing.length);
    this.audioRing = mergedAudio;

    const { feats, frames: T } = this.frontend.push(samples);
    let bestS1Score = null;
    let frontierChars = 0;

    if (T > 0) {
      const { Tensor } = this.ort;
      const feeds = {
        features: new Tensor("float32", feats, [1, T, this.s1Cfg.bins]),
        ...this.s1State,
      };
      const out = await this.s1.run(feeds);
      this.s1State = { stem_hist: out.next_stem_hist };
      for (let i = 0; i < this.s1Cfg.block_ctxs.length; i++) {
        this.s1State[`b${i}`] = out[`next_b${i}`];
      }

      const hS8 = quantizeUnitToInt8(out.h_lat.data, T, this.s1Cfg.lat_dim);
      const fgLogit = out.fg_logit.data;
      const decRes = this.decoder.push(hS8, fgLogit, T);
      for (const ev of decRes.events) {
        this.pending.push({
          target: this.target,
          endFrame: ev.endFrame,
          startFrame: ev.startFrame,
          s1Score: ev.score,
          rmsDbfs,
        });
      }
      if (Number.isFinite(decRes.bestScore)) {
        bestS1Score = Math.round(decRes.bestScore * 1000) / 1000;
      }
      const displayLen = this.target.displayChars.length;
      frontierChars = Math.min(displayLen, Math.round((decRes.frontier / this.target.L) * displayLen));
      this.globalFrame += T;
    }

    const { detections, nearMisses } = await this._evaluateReady(false);
    return {
      detections,
      nearMisses,
      frontierChars,
      bestS1Score,
      pendingStage2: this.pending.length > 0 || this.verifyQueue.length > 0 || this.verifyInFlight,
      rmsDbfs,
    };
  }

  async flush() {
    return this._evaluateReady(true);
  }

  async _evaluateReady(force = false) {
    const detections = [];
    const nearMisses = [];
    if (this.pending.length === 0) {
      this._trimAudio();
      return { detections, nearMisses };
    }

    const audioEnd = this.audioBase + this.audioRing.length;
    const remaining = [];
    const ready = [];
    for (const cand of this.pending) {
      const stop = (cand.endFrame + this.postFrames) * FRAME_SAMPLES;
      if (!force && audioEnd < stop) {
        remaining.push(cand);
        continue;
      }
      const expired = stop - this.windowSamples < this.audioBase && this.audioBase > 0;
      if (expired || cand.endFrame - this.lastEmittedFrame <= this.cooldownFrames) {
        continue;
      }
      ready.push({ cand, stop: Math.min(stop, audioEnd) });
    }
    this.pending = remaining;

    for (const { cand, stop } of ready) {
      const startRel = Math.max(0, stop - this.windowSamples - this.audioBase);
      const endRel = Math.max(startRel, stop - this.audioBase);
      const slice = this.audioRing.subarray(startRel, endRel);
      const win = new Float32Array(this.windowSamples);
      if (slice.length >= this.windowSamples) {
        win.set(slice.subarray(slice.length - this.windowSamples), 0);
      } else {
        win.set(slice, this.windowSamples - slice.length);
      }

      if (this.asyncVerify) {
        this.verifyQueue.push({ cand, win });
        // on a slow device keep only the newest few instead of building a backlog
        while (this.verifyQueue.length > MAX_VERIFY_QUEUE) this.verifyQueue.shift();
        continue;
      }

      const res = await this.verify(win, cand.target);
      this._recordPerf(res);
      const info = this._verdict(cand, res.s2Logit);
      if (info.detected) detections.push(info.info);
      else nearMisses.push(info.info);
    }

    if (this.asyncVerify) this._pumpVerify();
    this._trimAudio();
    return { detections, nearMisses };
  }

  _pumpVerify() {
    if (this.verifyInFlight) return;
    while (this.verifyQueue.length > 0) {
      const { cand, win } = this.verifyQueue.shift();
      // a detection that came back meanwhile may have put this one into cooldown
      if (cand.endFrame - this.lastEmittedFrame <= this.cooldownFrames) continue;
      const epoch = this.epoch;
      this.verifyInFlight = true;
      this.verify(win, cand.target).then(
        (res) => {
          this.verifyInFlight = false;
          if (epoch === this.epoch) {
            this._recordPerf(res);
            const v = this._verdict(cand, res.s2Logit);
            if (this.onVerdict) {
              this.onVerdict({
                detections: v.detected ? [v.info] : [],
                nearMisses: v.detected ? [] : [v.info],
              });
            }
          }
          this._pumpVerify();
        },
        (err) => {
          this.verifyInFlight = false;
          console.error("Stage 2 failed", err);
          this._pumpVerify();
        }
      );
      return;
    }
  }

  _recordPerf(res) {
    this.perf.melMs = res.melMs;
    this.perf.s2Ms = res.s2Ms;
    this.perf.s2Runs += 1;
  }

  _verdict(cand, s2Logit) {
    const t = cand.target;
    const vw = t.vWeight;
    const combined = (1.0 - vw) * cand.s1Score + vw * s2Logit;
    const info = {
      name: t.name,
      phrase: t.phrase,
      language: t.language,
      time: Math.round((0.025 + cand.endFrame * 0.02) * 1000) / 1000,
      start: Math.round(cand.startFrame * 0.02 * 1000) / 1000,
      s1_score: Math.round(cand.s1Score * 1000) / 1000,
      s2_logit: Math.round(s2Logit * 1000) / 1000,
      combined_score: Math.round(combined * 1000) / 1000,
      threshold: t.combinedThreshold,
      rms_dbfs: cand.rmsDbfs,
    };
    const detected = combined >= t.combinedThreshold;
    if (detected) this.lastEmittedFrame = cand.endFrame;
    return { detected, info };
  }

  _trimAudio() {
    if (this.audioRing.length > this.maxAudioSamples) {
      const trim = this.audioRing.length - this.maxAudioSamples;
      this.audioRing = this.audioRing.slice(trim);
      this.audioBase += trim;
    }
  }
}
