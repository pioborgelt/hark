/**
 * Exact JavaScript port of Hark-v4 (100% phoneme-free) signal processing:
 * - CausalLogMelNorm48 (Stage-1 causal 50 Hz 48-bin Log-Mel + 1-pole RMS-AGC)
 * - WhisperLogMel80 (Stage-2 exact OpenAI Whisper 80-bin Slaney Log-Mel @ 2.0 s)
 * - UTF-8 byte encoding & deterministic character foil generator
 * - EspV4Decoder (monotonic character-embedding Viterbi + on-chip Reels gate)
 */

export const BOS_ID = 256;
export const EOS_ID = 257;

export function decodeB64Float32(spec) {
  const bin = atob(spec.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

/** Precomputed radix-2 512-point FFT for Stage-1 causal 50 Hz Log-Mel frames. */
class FFT512 {
  constructor() {
    const N = 512;
    this.N = N;
    this.rev = new Uint16Array(N);
    for (let i = 0; i < N; i++) {
      let x = i;
      let r = 0;
      for (let b = 0; b < 9; b++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      this.rev[i] = r;
    }
    this.cos = new Float64Array(N / 2);
    this.sin = new Float64Array(N / 2);
    for (let k = 0; k < N / 2; k++) {
      const ang = (-2.0 * Math.PI * k) / N;
      this.cos[k] = Math.cos(ang);
      this.sin[k] = Math.sin(ang);
    }
    this.re = new Float64Array(N);
    this.im = new Float64Array(N);
  }

  powerSpectrum257(windowed400, out257) {
    const { N, rev, cos, sin, re, im } = this;
    for (let i = 0; i < N; i++) {
      const src = rev[i];
      re[i] = src < 400 ? windowed400[src] : 0.0;
      im[i] = 0.0;
    }
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1;
      const step = N / size;
      for (let i = 0; i < N; i += size) {
        let tw = 0;
        for (let j = i; j < i + half; j++) {
          const l = j + half;
          const wr = cos[tw];
          const wi = sin[tw];
          const tr = wr * re[l] - wi * im[l];
          const ti = wr * im[l] + wi * re[l];
          re[l] = re[j] - tr;
          im[l] = im[j] - ti;
          re[j] += tr;
          im[j] += ti;
          tw += step;
        }
      }
    }
    for (let f = 0; f <= 256; f++) {
      out257[f] = re[f] * re[f] + im[f] * im[f];
    }
  }
}

/**
 * Exact 400-point real DFT (`400 = 16 x 25` Cooley-Tukey) for OpenAI Whisper STFT.
 * Runs 200 frames in ~2 ms in JS with <1e-5 error vs `torch.stft(..., n_fft=400)`.
 */
class FFT400 {
  constructor() {
    this.N1 = 16;
    this.N2 = 25;
    // Precompute 25-pt DFT twiddles
    this.c25 = new Float64Array(25 * 25);
    this.s25 = new Float64Array(25 * 25);
    for (let k = 0; k < 25; k++) {
      for (let n = 0; n < 25; n++) {
        const ang = (-2.0 * Math.PI * k * n) / 25;
        this.c25[k * 25 + n] = Math.cos(ang);
        this.s25[k * 25 + n] = Math.sin(ang);
      }
    }
    // Precompute 16-pt DFT twiddles (radix-2 bit-rev)
    this.rev16 = new Uint8Array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]);
    this.c16 = new Float64Array(8);
    this.s16 = new Float64Array(8);
    for (let k = 0; k < 8; k++) {
      const ang = (-2.0 * Math.PI * k) / 16;
      this.c16[k] = Math.cos(ang);
      this.s16[k] = Math.sin(ang);
    }
    // Twiddle factors W_400^(n1 * k2) for n1 in 0..15, k2 in 0..24
    this.twC = new Float64Array(16 * 25);
    this.twS = new Float64Array(16 * 25);
    for (let n1 = 0; n1 < 16; n1++) {
      for (let k2 = 0; k2 < 25; k2++) {
        const ang = (-2.0 * Math.PI * n1 * k2) / 400;
        this.twC[n1 * 25 + k2] = Math.cos(ang);
        this.twS[n1 * 25 + k2] = Math.sin(ang);
      }
    }
    this.tmpRe = new Float64Array(400);
    this.tmpIm = new Float64Array(400);
    this.r16 = new Float64Array(16);
    this.i16 = new Float64Array(16);
  }

  powerSpectrum201(windowed400, out201) {
    const { c25, s25, rev16, c16, s16, twC, twS, tmpRe, tmpIm, r16, i16 } = this;
    // Step 1: 16 DFTs of length 25 (input is real: x[n1 + 16*n2])
    for (let n1 = 0; n1 < 16; n1++) {
      const twBase = n1 * 25;
      for (let k2 = 0; k2 < 25; k2++) {
        let sr = 0.0;
        let si = 0.0;
        const cBase = k2 * 25;
        for (let n2 = 0; n2 < 25; n2++) {
          const x = windowed400[n1 + (n2 << 4)];
          sr += x * c25[cBase + n2];
          si += x * s25[cBase + n2];
        }
        const wr = twC[twBase + k2];
        const wi = twS[twBase + k2];
        const idx = k2 * 16 + n1;
        tmpRe[idx] = sr * wr - si * wi;
        tmpIm[idx] = sr * wi + si * wr;
      }
    }
    // Step 2: 25 radix-2 FFTs of length 16; output index k = k2 + 25*k1
    for (let k2 = 0; k2 < 25; k2++) {
      const base = k2 * 16;
      for (let i = 0; i < 16; i++) {
        const src = rev16[i];
        r16[i] = tmpRe[base + src];
        i16[i] = tmpIm[base + src];
      }
      for (let size = 2; size <= 16; size <<= 1) {
        const half = size >> 1;
        const step = 16 / size;
        for (let i = 0; i < 16; i += size) {
          let tw = 0;
          for (let j = i; j < i + half; j++) {
            const l = j + half;
            const wr = c16[tw];
            const wi = s16[tw];
            const tr = wr * r16[l] - wi * i16[l];
            const ti = wr * i16[l] + wi * r16[l];
            r16[l] = r16[j] - tr;
            i16[l] = i16[j] - ti;
            r16[j] += tr;
            i16[j] += ti;
            tw += step;
          }
        }
      }
      for (let k1 = 0; k1 < 16; k1++) {
        const k = k2 + 25 * k1;
        if (k <= 200) {
          out201[k] = r16[k1] * r16[k1] + i16[k1] * i16[k1];
        }
      }
    }
  }
}

/** Exact streaming port of `hark.esp_v4_model.CausalLogMelNorm48`. */
export class CausalLogMelNorm48Stream {
  constructor(cfg) {
    this.bins = cfg.bins;
    this.win = cfg.win_length;
    this.hop = cfg.hop_length;
    this.nFft = cfg.n_fft;
    this.alpha = cfg.agc_alpha;
    this.targetRms = cfg.target_rms;
    this.rmsFloor = cfg.rms_floor;
    this.maxGain = cfg.max_gain;
    this.window = decodeB64Float32(cfg.window);
    this.fb = decodeB64Float32(cfg.fb); // (48, 257) row-major
    this.fft = new FFT512();
    this._winBuf = new Float64Array(this.win);
    this._powBuf = new Float64Array(257);
    this._melBuf = new Float64Array(this.bins);
    this.reset();
  }

  reset() {
    this.pending = new Float32Array(0);
    this.agc = null;
  }

  push(samples) {
    if (!samples || samples.length === 0) {
      return { feats: new Float32Array(0), frames: 0 };
    }
    const merged = new Float32Array(this.pending.length + samples.length);
    merged.set(this.pending, 0);
    merged.set(samples, this.pending.length);
    this.pending = merged;

    if (this.pending.length < this.win) {
      return { feats: new Float32Array(0), frames: 0 };
    }

    const count = 1 + Math.floor((this.pending.length - this.win) / this.hop);
    const rmsArr = new Float32Array(count);
    for (let t = 0; t < count; t++) {
      const base = t * this.hop;
      let sumSq = 0.0;
      for (let k = 0; k < this.win; k++) {
        const v = this.pending[base + k];
        sumSq += v * v;
      }
      rmsArr[t] = Math.sqrt(sumSq / this.win + 1e-12);
    }

    let r;
    if (this.agc === null) {
      const nInit = Math.min(count, 12);
      let s = 0.0;
      for (let i = 0; i < nInit; i++) s += rmsArr[i];
      r = Math.max(s / nInit, this.rmsFloor);
    } else {
      r = this.agc;
    }

    const keep = 1.0 - this.alpha;
    const out = new Float32Array(count * this.bins);
    for (let t = 0; t < count; t++) {
      r = keep * r + this.alpha * rmsArr[t];
      const gain = Math.min(this.targetRms / Math.max(r, this.rmsFloor), this.maxGain);
      const base = t * this.hop;
      for (let k = 0; k < this.win; k++) {
        this._winBuf[k] = this.pending[base + k] * gain * this.window[k];
      }
      this.fft.powerSpectrum257(this._winBuf, this._powBuf);

      let sum = 0.0;
      for (let b = 0; b < this.bins; b++) {
        const off = b * 257;
        let e = 0.0;
        for (let f = 0; f < 257; f++) {
          e += this._powBuf[f] * this.fb[off + f];
        }
        const lm = Math.log(Math.max(1e-7, e));
        this._melBuf[b] = lm;
        sum += lm;
      }
      const mean = sum / this.bins;
      let sq = 0.0;
      for (let b = 0; b < this.bins; b++) {
        const d = this._melBuf[b] - mean;
        sq += d * d;
      }
      const std = Math.max(0.1, Math.sqrt(sq / Math.max(1, this.bins - 1)));
      const dst = t * this.bins;
      for (let b = 0; b < this.bins; b++) {
        const v = (this._melBuf[b] - mean) / std;
        out[dst + b] = v < -4.0 ? -4.0 : v > 4.0 ? 4.0 : v;
      }
    }
    this.agc = r;
    this.pending = this.pending.slice(count * this.hop);
    return { feats: out, frames: count };
  }
}

/** Exact port of `hark.v4_whisper_verifier.WhisperLogMel80` for a 2.0 s (32,000-sample) clip. */
export class WhisperLogMel80Frontend {
  constructor(cfg) {
    this.nMels = cfg.n_mels;
    this.nFft = cfg.n_fft;
    this.hop = cfg.hop_length;
    this.window = decodeB64Float32(cfg.window);
    this.melFb = decodeB64Float32(cfg.mel_fb); // (80, 201) row-major
    this.fft = new FFT400();
    this._winBuf = new Float64Array(this.nFft);
    this._powBuf = new Float64Array(201);
  }

  compute(audio32k) {
    const S = audio32k.length;
    let sumSq = 0.0;
    for (let i = 0; i < S; i++) sumSq += audio32k[i] * audio32k[i];
    const rms = Math.sqrt(sumSq / S + 1e-10);
    const scale = Math.min(25.0, 0.1 / Math.max(rms, 1e-3));

    // Reflect-pad by pad = nFft / 2 = 200 on both ends (matching torch.stft(center=True))
    const pad = this.nFft >> 1;
    const padded = new Float32Array(S + 2 * pad);
    for (let i = 0; i < S; i++) {
      let v = audio32k[i] * scale;
      if (v < -1.0) v = -1.0;
      else if (v > 1.0) v = 1.0;
      padded[pad + i] = v;
    }
    for (let i = 0; i < pad; i++) {
      padded[pad - 1 - i] = padded[pad + 1 + i];
      padded[pad + S + i] = padded[pad + S - 2 - i];
    }

    const totalFrames = 1 + Math.floor((padded.length - this.nFft) / this.hop);
    const T = Math.max(1, totalFrames - 1); // stft[..., :-1] -> 200 frames for 32000 samples
    const logSpec = new Float32Array(this.nMels * T);
    let maxVal = -Infinity;

    for (let t = 0; t < T; t++) {
      const base = t * this.hop;
      for (let k = 0; k < this.nFft; k++) {
        this._winBuf[k] = padded[base + k] * this.window[k];
      }
      this.fft.powerSpectrum201(this._winBuf, this._powBuf);
      for (let m = 0; m < this.nMels; m++) {
        const fbOff = m * 201;
        let energy = 0.0;
        for (let f = 0; f < 201; f++) {
          energy += this.melFb[fbOff + f] * this._powBuf[f];
        }
        const lv = Math.log10(Math.max(1e-10, energy));
        logSpec[m * T + t] = lv;
        if (lv > maxVal) maxVal = lv;
      }
    }

    const floor = maxVal - 8.0;
    for (let i = 0; i < logSpec.length; i++) {
      const v = logSpec[i] < floor ? floor : logSpec[i];
      logSpec[i] = (v + 4.0) / 4.0;
    }
    return { data: logSpec, shape: [1, this.nMels, T] };
  }
}

const UTF8_ENCODER = new TextEncoder();

export function normalizePhraseV4(text) {
  return text
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_\s']/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function encodeUtf8Bytes(text, maxLen = 64) {
  const norm = normalizePhraseV4(text);
  const raw = Array.from(UTF8_ENCODER.encode(norm))
    .filter((b) => b >= 1 && b <= 255)
    .slice(0, maxLen - 2);
  return [BOS_ID, ...raw, EOS_ID];
}

const CONSONANTS = "bcdfghjklmnpqrstvwxz";
const VOWELS = "aeiouyäöüå";
const CLOSE_CONS = {
  p: "btdk", b: "pdgv", t: "dkps", d: "tbgn", k: "gptc", g: "kdbv",
  m: "nblp", n: "mldr", s: "ztxf", z: "svdj", f: "vpst", v: "fbwz",
  r: "lnst", l: "rnmt", c: "tsgm", h: "mfkg", j: "gzvb", w: "bmtf",
};
const VOWEL_SWAPS = {
  a: "ou", e: "io", i: "ae", o: "au", u: "oi", y: "ao",
  ä: "ou", ö: "ae", ü: "ao", å: "ei",
};

/** Exact JS port of `hark.v4_whisper_verifier.generate_char_foils`. */
export function generateCharFoils(text, maxFoils = 8) {
  const norm = normalizePhraseV4(text);
  if (!norm) return Array(maxFoils).fill("x");
  const foils = [];
  const seen = new Set([norm]);

  const add = (cand) => {
    const c = normalizePhraseV4(cand);
    if (c.length >= 2 && !seen.has(c) && foils.length < maxFoils) {
      seen.add(c);
      foils.push(c);
    }
  };

  const words = norm.split(" ");
  const chars = Array.from(norm);

  if (words.length >= 2) {
    add([...words].reverse().join(" "));
    add(words[words.length - 1]);
    add(words[0]);
    if (words.length >= 3) {
      add(words.slice(1).join(" "));
      add(words.slice(0, -1).join(" "));
    }
  }

  for (let wi = 0; wi < words.length; wi++) {
    const w = words[wi];
    if (w.length >= 3) {
      const c0 = w[0];
      const repl = CONSONANTS.includes(c0) ? (CLOSE_CONS[c0] || "mkst")[0] : "t";
      const w2 = repl + w.slice(1);
      add([...words.slice(0, wi), w2, ...words.slice(wi + 1)].join(" "));
    }
  }

  const consPos = [];
  for (let i = 1; i < chars.length - 1; i++) {
    if (CONSONANTS.includes(chars[i])) consPos.push(i);
  }
  if (consPos.length > 0) {
    const picks = [consPos[Math.floor(consPos.length / 2)], consPos[0], consPos[consPos.length - 1]];
    for (const idx of picks) {
      const ch = chars[idx];
      const alts = CLOSE_CONS[ch] || "tnsr";
      for (const alt of alts.slice(0, 2)) {
        if (alt !== ch) {
          add([...chars.slice(0, idx), alt, ...chars.slice(idx + 1)].join(""));
          break;
        }
      }
    }
  }

  for (const suf of ["s", "n", "er", "t"]) {
    if (!norm.endsWith(suf)) {
      add(norm + suf);
      break;
    }
  }

  if (chars.length >= 5) {
    const mid = Math.floor(chars.length / 2);
    if (chars[mid] !== " ") {
      add([...chars.slice(0, mid), ...chars.slice(mid + 1)].join(""));
    }
  }

  if (norm.length >= 6) {
    add(norm.slice(0, -2));
    add(norm.slice(2));
  }

  const vowPos = [];
  for (let i = 0; i < chars.length; i++) {
    if (VOWELS.includes(chars[i])) vowPos.push(i);
  }
  if (vowPos.length > 0) {
    const idx = vowPos[Math.floor(vowPos.length / 2)];
    const alt = (VOWEL_SWAPS[chars[idx]] || "a")[0];
    add([...chars.slice(0, idx), alt, ...chars.slice(idx + 1)].join(""));
  }

  for (let i = 0; i < chars.length - 1 && foils.length < maxFoils; i++) {
    if (chars[i] !== chars[i + 1] && chars[i] !== " " && chars[i + 1] !== " ") {
      const sw = [...chars];
      [sw[i], sw[i + 1]] = [sw[i + 1], sw[i]];
      add(sw.join(""));
    }
  }
  for (const padC of ["k", "m", "t", "s", "p", "r", "n", "l"]) {
    if (foils.length >= maxFoils) break;
    add(norm.length > 2 ? padC + norm.slice(1) : norm + padC);
  }
  while (foils.length < maxFoils) {
    foils.push(foils.length ? foils[foils.length - 1] : "xx");
  }
  return foils.slice(0, maxFoils);
}

export function quantizeUnitToInt8(vec, rows, dim) {
  const out = new Int8Array(rows * dim);
  for (let r = 0; r < rows; r++) {
    const off = r * dim;
    let sq = 0.0;
    for (let d = 0; d < dim; d++) sq += vec[off + d] * vec[off + d];
    const inv = 127.0 / Math.max(Math.sqrt(sq), 1e-6);
    for (let d = 0; d < dim; d++) {
      let q = Math.round(vec[off + d] * inv);
      if (q < -127) q = -127;
      else if (q > 127) q = 127;
      out[off + d] = q;
    }
  }
  return out;
}

/** Exact streaming port of `hark.v4_runtime.EspV4Decoder`. */
export class EspV4Decoder {
  constructor(qS8, sal, L, dim, fgWeight, threshold, { refractoryFrames = 40, skipPenalty = 0.25 } = {}) {
    this.qS8 = qS8; // Int8Array(L * dim)
    this.sal = sal; // Float32Array(L)
    this.L = L;
    this.dim = dim;
    this.fgWeight = fgWeight;
    this.threshold = threshold;
    this.maxWin = Math.max(45, Math.min(115, Math.round(L * 6.5) + 25));
    this.refractory = refractoryFrames;
    this.skip = skipPenalty;
    this.reset();
  }

  reset() {
    this.val = new Float64Array(this.L).fill(-1e9);
    this.start = new Int32Array(this.L);
    this.best = new Float64Array(this.L).fill(-1e9);
    this.cooldown = 0;
    this.fgEma = 0.0;
    this.t = 0;
    this.lastFinalScore = -Infinity;
  }

  push(hS8, fgLogit, T) {
    const { L, dim, qS8, sal, skip, maxWin } = this;
    const invQ2 = 1.0 / (127.0 * 127.0);
    const events = [];
    let bestFrameScore = -Infinity;
    let bestFrontier = 0;

    for (let fi = 0; fi < T; fi++) {
      const t = this.t;
      this.t += 1;
      const hOff = fi * dim;
      this.fgEma = 0.92 * this.fgEma + 0.08 * fgLogit[fi];
      const e = this.fgEma;
      const fgLogsig = e >= 0.0 ? -Math.log1p(Math.exp(-e)) : e - Math.log1p(Math.exp(e));

      const nval = new Float64Array(L);
      const nstart = new Int32Array(L);
      const nbest = new Float64Array(L);

      // Compute dot product for l = 0
      let dot0 = 0;
      for (let d = 0; d < dim; d++) dot0 += hS8[hOff + d] * qS8[d];
      const s0 = dot0 * invQ2;
      const w0 = sal[0];
      const fresh0 = w0 * s0;
      if (this.val[0] > -5e8 && t - this.start[0] <= maxWin) {
        const nb0 = s0 > this.best[0] ? s0 : this.best[0];
        if (w0 * nb0 >= fresh0) {
          nval[0] = w0 * nb0;
          nstart[0] = this.start[0];
          nbest[0] = nb0;
        } else {
          nval[0] = fresh0;
          nstart[0] = t;
          nbest[0] = s0;
        }
      } else {
        nval[0] = fresh0;
        nstart[0] = t;
        nbest[0] = s0;
      }

      let curFrontier = s0 > 0.28 ? 1 : 0;
      for (let l = 1; l < L; l++) {
        let dot = 0;
        const qOff = l * dim;
        for (let d = 0; d < dim; d++) dot += hS8[hOff + d] * qS8[qOff + d];
        const sl = dot * invQ2;
        const wl = sal[l];
        let bv = -1e9;
        let bs = t;
        let bb = sl;

        if (this.val[l] > -5e8 && t - this.start[l] <= maxWin) {
          let cv, cb;
          if (sl > this.best[l]) {
            cv = this.val[l] + wl * (sl - this.best[l]);
            cb = sl;
          } else {
            cv = this.val[l];
            cb = this.best[l];
          }
          if (cv > bv) {
            bv = cv;
            bs = this.start[l];
            bb = cb;
          }
        }
        if (this.val[l - 1] > -5e8 && t - this.start[l - 1] <= maxWin) {
          const cv = this.val[l - 1] + wl * sl;
          if (cv > bv) {
            bv = cv;
            bs = this.start[l - 1];
            bb = sl;
          }
        }
        if (l >= 2 && this.val[l - 2] > -5e8 && t - this.start[l - 2] <= maxWin) {
          const cv = this.val[l - 2] + wl * sl - sal[l - 1] * skip;
          if (cv > bv) {
            bv = cv;
            bs = this.start[l - 2];
            bb = sl;
          }
        }
        if (l === 1) {
          const cv = wl * sl - sal[0] * skip;
          if (cv > bv) {
            bv = cv;
            bs = t;
            bb = sl;
          }
        }
        nval[l] = bv;
        nstart[l] = bs;
        nbest[l] = bb;
        if (bv > 0.12 && sl > 0.22) {
          curFrontier = l + 1;
        }
      }

      this.val = nval;
      this.start = nstart;
      this.best = nbest;

      let endSc = nval[L - 1];
      let endSt = nstart[L - 1];
      if (L >= 3) {
        const alt = nval[L - 2] - sal[L - 1] * skip;
        if (alt > endSc) {
          endSc = alt;
          endSt = nstart[L - 2];
        }
      }
      const finalSc = endSc + this.fgWeight * fgLogsig;
      this.lastFinalScore = finalSc;
      if (finalSc > bestFrameScore) bestFrameScore = finalSc;
      if (curFrontier > bestFrontier) bestFrontier = curFrontier;

      if (this.cooldown > 0) {
        this.cooldown -= 1;
        continue;
      }
      if (finalSc >= this.threshold && t - endSt >= Math.max(4, Math.floor(L / 2))) {
        events.push({ endFrame: t, startFrame: endSt, score: finalSc });
        bestFrontier = L;
        this.cooldown = this.refractory;
      }
    }
    return { events, bestScore: bestFrameScore, frontier: bestFrontier };
  }
}

export function resolveV4Sensitivity(presets, sensitivity = "balanced") {
  if (typeof sensitivity === "string" && presets[sensitivity]) {
    return { ...presets[sensitivity] };
  }
  const val = Math.max(0.0, Math.min(1.0, Number(sensitivity) || 0.5));
  return {
    s1_threshold: 0.35 - 0.03 * val,
    v_weight: 0.5,
    combined_threshold: 3.1 - 1.5 * val,
    short_phrase_bonus: 0.25 - 0.1 * val,
  };
}

/**
 * Compile any UTF-8 phrase into a Hark-v4 enrollment target using `query_compiler_v4.onnx`
 * (zero eSpeak, zero phonemes, all 8 languages natively!).
 */
export async function enrollPhraseV4(phrase, language, config, ort, queryCompilerSession, sensitivity = "balanced") {
  const clean = phrase.trim().replace(/\s+/g, " ");
  if (!clean) {
    throw new Error("Enter a wake phrase first.");
  }
  if (!/\p{L}/u.test(clean)) {
    throw new Error("Wake phrase must contain letters.");
  }
  const norm = normalizePhraseV4(clean);
  const fullToks = encodeUtf8Bytes(clean);
  if (fullToks.length < 4) {
    throw new Error("Wake phrase is too short (use at least 2 characters).");
  }

  const { Tensor } = ort;
  const tokInt64 = BigInt64Array.from(fullToks, (x) => BigInt(x));
  const out = await queryCompilerSession.run({
    token_ids: new Tensor("int64", tokInt64, [1, fullToks.length]),
    lengths: new Tensor("int64", BigInt64Array.from([BigInt(fullToks.length)]), [1]),
  });

  const latDim = config.stage1.lat_dim;
  const fullLat = out.q_lat.data;
  const fullSal = out.q_sal.data;

  // Match hark.esp_v4_model.compile_hkwp4_packet exactly (keeps full token sequence).
  const hasLegacyBosEos = fullToks.length >= 4 && fullToks[0] === 1 && fullToks[fullToks.length - 1] === 2;
  const startIdx = hasLegacyBosEos ? 1 : 0;
  const endIdx = hasLegacyBosEos ? fullToks.length - 1 : fullToks.length;
  const L = endIdx - startIdx;

  const qUse = fullLat.subarray(startIdx * latDim, endIdx * latDim);
  const sUse = new Float32Array(L);
  let salSum = 0.0;
  for (let i = 0; i < L; i++) {
    sUse[i] = fullSal[startIdx + i];
    salSum += sUse[i];
  }
  const normDen = Math.max(salSum, 1e-6);
  for (let i = 0; i < L; i++) sUse[i] /= normDen;

  const qS8 = quantizeUnitToInt8(qUse, L, latDim);
  const foils = generateCharFoils(clean, config.stage2.cohort_size);
  const allSeqs = [fullToks, ...foils.map((f) => encodeUtf8Bytes(f))];
  const Lmax = Math.max(...allSeqs.map((s) => s.length));
  const allIds = new BigInt64Array(allSeqs.length * Lmax);
  const allLens = new BigInt64Array(allSeqs.length);
  for (let i = 0; i < allSeqs.length; i++) {
    allLens[i] = BigInt(allSeqs[i].length);
    for (let j = 0; j < allSeqs[i].length; j++) {
      allIds[i * Lmax + j] = BigInt(allSeqs[i][j]);
    }
  }

  const sensCfg = resolveV4Sensitivity(config.sensitivity_presets, sensitivity);
  const shortGuard = L <= 6 ? sensCfg.short_phrase_bonus : 0.0;
  const slug =
    clean
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "") || "wake";

  // Visual characters for UI alignment strip (grapheme-like display chars from normalized text)
  const displayChars = Array.from(norm);

  return {
    name: `${slug}_${language}`,
    phrase: clean,
    normalizedPhrase: norm,
    language,
    displayChars,
    L,
    latDim,
    qS8,
    sal: sUse,
    packetBytes: 18 + 2 * L + ((16 - ((18 + 2 * L) % 16)) % 16) + L * latDim,
    foils,
    allIds,
    allLens,
    cohortRows: allSeqs.length,
    cohortLmax: Lmax,
    s1Threshold: sensCfg.s1_threshold,
    vWeight: sensCfg.v_weight,
    combinedThreshold: Math.round((sensCfg.combined_threshold + shortGuard) * 10000) / 10000,
  };
}
