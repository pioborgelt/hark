import {
  CausalLogMelNorm48Stream,
  EspV4Decoder,
  WhisperLogMel80Frontend,
  quantizeUnitToInt8,
} from "./hark-dsp.js";

const FRAME_SAMPLES = 320; // 20 ms @ 16 kHz

/**
 * Stateful Hark-v4 two-stage streaming wake-word session matching `hark.v4_runtime.HarkV4Stream`.
 * - Stage 1: Causal 543 KB INT8-folded `HarkEspV4Encoder` + `EspV4Decoder` (all 8 languages).
 * - Stage 2: 2.0 s Whisper-Base audio-text verifier (`stage2_v4.onnx`) with 8 deterministic foils.
 */
export class HarkWebStream {
  constructor({ ort, s1Session, s2Session, config, target }) {
    this.ort = ort;
    this.s1 = s1Session;
    this.s2 = s2Session;
    this.config = config;
    this.s1Cfg = config.stage1;
    this.s2Cfg = config.stage2;
    this.windowSamples = this.s2Cfg.window_samples || 32000;
    this.postFrames = this.s2Cfg.post_frames || 14;
    this.cooldownFrames = Math.max(1, Math.round((this.s2Cfg.cooldown_seconds ?? 1.2) / 0.02));
    this.maxAudioSamples = Math.max(16000 * 6, this.windowSamples * 3);
    this.whisperFront = new WhisperLogMel80Frontend(this.s2Cfg);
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
      pendingStage2: this.pending.length > 0,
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

    const { Tensor } = this.ort;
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

      const mel = this.whisperFront.compute(win);
      const t = cand.target;
      const s2Out = await this.s2.run({
        log_mel: new Tensor("float32", mel.data, mel.shape),
        all_ids: new Tensor("int64", t.allIds, [t.cohortRows, t.cohortLmax]),
        all_lens: new Tensor("int64", t.allLens, [t.cohortRows]),
      });
      const s2Logit = s2Out.logit.data[0];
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
      if (combined >= t.combinedThreshold) {
        this.lastEmittedFrame = cand.endFrame;
        detections.push(info);
      } else {
        nearMisses.push(info);
      }
    }

    this._trimAudio();
    return { detections, nearMisses };
  }

  _trimAudio() {
    if (this.audioRing.length > this.maxAudioSamples) {
      const trim = this.audioRing.length - this.maxAudioSamples;
      this.audioRing = this.audioRing.slice(trim);
      this.audioBase += trim;
    }
  }
}
