/**
 * Exact JavaScript port of Hark v0.5 (Zero-PyTorch, 100% phoneme-free, 8 languages) DSP & Stage 1:
 * - CausalLogMelNorm48Stream (Stage-1 causal 50 Hz 48-bin Log-Mel + 1-pole RMS-AGC)
 * - JsEspV5Encoder (direct native JS runner for 543 KB folded-INT8 `HKEV5I8` Stage-1 binary)
 * - EspV5Decoder (Gap-Viterbi + background-contrastive `null_s8` + Z-Calibration + Peak-Hold)
 * - WhisperLogMel80Frontend (Stage-2 Whisper 80-bin Slaney Log-Mel with 0.32 s local-RMS AGC)
 * - UTF-8 byte encoding & deterministic character foil generator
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
 * Runs 200 frames in ~2 ms in JS with <1e-5 error vs `np.fft.rfft(..., n=400)`.
 */
class FFT400 {
  constructor() {
    this.c25 = new Float64Array(25 * 25);
    this.s25 = new Float64Array(25 * 25);
    for (let k = 0; k < 25; k++) {
      for (let n = 0; n < 25; n++) {
        const ang = (-2.0 * Math.PI * k * n) / 25;
        this.c25[k * 25 + n] = Math.cos(ang);
        this.s25[k * 25 + n] = Math.sin(ang);
      }
    }
    this.rev16 = new Uint8Array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]);
    this.c16 = new Float64Array(8);
    this.s16 = new Float64Array(8);
    for (let k = 0; k < 8; k++) {
      const ang = (-2.0 * Math.PI * k) / 16;
      this.c16[k] = Math.cos(ang);
      this.s16[k] = Math.sin(ang);
    }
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

/** Exact streaming port of `hark.v5_runtime.NumpyEspV5Stream.features`. */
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

/** Parse a Hark v0.5 folded-INT8 `HKEV5I8` Stage-1 binary (543 KB h208 or 263 KB h144). */
export function parseEspV5Bin(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3], u8[4], u8[5], u8[6], u8[7]);
  if (magic !== "HKEV5I8\0") {
    throw new Error(`Invalid HKEV5I8 magic: ${JSON.stringify(magic)}`);
  }
  const version = dv.getUint16(8, true);
  const bins = dv.getUint16(10, true);
  const hidden = dv.getUint16(12, true);
  const latDim = dv.getUint16(14, true);
  const nLayers = dv.getUint16(16, true);
  const fgVetoScale = dv.getFloat32(18, true);
  const nullWeight = dv.getFloat32(22, true);
  let pos = 26;

  const nullS8 = new Int8Array(latDim);
  for (let i = 0; i < latDim; i++) {
    nullS8[i] = dv.getInt8(pos + i);
  }
  pos += latDim;
  pos = (pos + 3) & ~3;

  const layers = [];
  for (let li = 0; li < nLayers; li++) {
    const cOut = dv.getUint16(pos, true);
    const cIn = dv.getUint16(pos + 2, true);
    const kSz = dv.getUint16(pos + 4, true);
    const groups = dv.getUint16(pos + 6, true);
    const dilation = dv.getUint16(pos + 8, true);
    const kChk = dv.getUint16(pos + 10, true);
    pos += 12;

    const nW = cOut * cIn * kSz;
    const wOff = pos;
    pos += nW;
    pos = (pos + 3) & ~3;

    const scales = new Float32Array(cOut);
    for (let o = 0; o < cOut; o++) {
      scales[o] = dv.getFloat32(pos + o * 4, true);
    }
    pos += cOut * 4;

    const bias = new Float32Array(cOut);
    for (let o = 0; o < cOut; o++) {
      bias[o] = dv.getFloat32(pos + o * 4, true);
    }
    pos += cOut * 4;

    const weight = new Float32Array(nW);
    const strideO = cIn * kSz;
    for (let o = 0; o < cOut; o++) {
      const sc = scales[o];
      const base = o * strideO;
      for (let j = 0; j < strideO; j++) {
        weight[base + j] = dv.getInt8(wOff + base + j) * sc;
      }
    }
    layers.push({ cOut, cIn, kSz, groups, dilation, kChk, weight, bias });
  }

  return { version, bins, hidden, latDim, fgVetoScale, nullWeight, nullS8, layers };
}

/**
 * Pure-JS streaming `HarkEspV5Encoder` running directly from the 543 KB `HKEV5I8` binary.
 * Bit-exact with `hark.v5_runtime.NumpyEspV5Stream.encode` and the ESP32-S3 C++ engine!
 */
export class JsEspV5Encoder {
  constructor(espBin) {
    this.bins = espBin.bins;
    this.hidden = espBin.hidden;
    this.latDim = espBin.latDim;
    const layers = espBin.layers;

    const stem = layers[0];
    this.stemK = stem.kSz;
    this.stemCtx = stem.kSz - 1;
    // Reorder stem weight from [cOut, bins, K] -> [cOut, K * bins] for tight inner loops
    this.stemW = new Float32Array(stem.cOut * stem.kSz * stem.cIn);
    for (let o = 0; o < stem.cOut; o++) {
      for (let k = 0; k < stem.kSz; k++) {
        for (let i = 0; i < stem.cIn; i++) {
          this.stemW[(o * stem.kSz + k) * stem.cIn + i] =
            stem.weight[(o * stem.cIn + i) * stem.kSz + k];
        }
      }
    }
    this.stemB = stem.bias;

    this.blocks = [];
    for (let idx = 1; idx < layers.length - 2; idx += 2) {
      const dw = layers[idx];
      const pw = layers[idx + 1];
      const kSz = dw.kSz;
      const dil = dw.dilation;
      const ctx = (kSz - 1) * dil;
      // dw.weight is [C, 1, K] -> transpose to [K, C] for contiguous SIMD-like inner loop
      const dwKC = new Float32Array(kSz * this.hidden);
      for (let c = 0; c < this.hidden; c++) {
        for (let k = 0; k < kSz; k++) {
          dwKC[k * this.hidden + c] = dw.weight[c * kSz + k];
        }
      }
      this.blocks.push({
        kSz,
        dil,
        ctx,
        dwKC,
        dwB: dw.bias,
        pwW: pw.weight, // [hidden, hidden] row-major
        pwB: pw.bias,
      });
    }

    this.latW = layers[layers.length - 2].weight; // [latDim, hidden]
    this.latB = layers[layers.length - 2].bias;
    this.fgW = layers[layers.length - 1].weight; // [1, hidden]
    this.fgB = layers[layers.length - 1].bias[0];

    this._hFrame = new Float32Array(this.hidden);
    this._yFrame = new Float32Array(this.hidden);
    this._zFrame = new Float32Array(this.hidden);
    this._stemIn = new Float32Array(this.stemK * this.bins);
    this._latFrame = new Float32Array(this.latDim);
    this.reset();
  }

  reset() {
    this.stemHist = new Float32Array(this.stemCtx * this.bins);
    this.hists = this.blocks.map((b) => ({
      buf: new Float32Array((b.ctx + 1) * this.hidden),
      pos: 0,
      len: b.ctx + 1,
    }));
  }

  encode(feats, T) {
    const { bins, hidden, latDim, stemK, stemCtx, stemW, stemB, blocks, latW, latB, fgW, fgB } = this;
    const hS8 = new Int8Array(T * latDim);
    const fgOut = new Float32Array(T);
    const h = this._hFrame;
    const y = this._yFrame;
    const z = this._zFrame;
    const stemIn = this._stemIn;
    const lat = this._latFrame;
    const stemInLen = stemK * bins;

    for (let t = 0; t < T; t++) {
      // Build stem input window [stemHist (stemCtx frames), current frame]
      if (stemCtx > 0) {
        stemIn.set(this.stemHist, 0);
      }
      const fOff = t * bins;
      for (let i = 0; i < bins; i++) {
        stemIn[stemCtx * bins + i] = feats[fOff + i];
      }
      // Advance stem history
      if (stemCtx > 1) {
        this.stemHist.copyWithin(0, bins);
      }
      if (stemCtx > 0) {
        this.stemHist.set(feats.subarray(fOff, fOff + bins), (stemCtx - 1) * bins);
      }

      // Stem conv1d + ReLU6
      for (let o = 0; o < hidden; o++) {
        let acc = stemB[o];
        const wOff = o * stemInLen;
        for (let j = 0; j < stemInLen; j++) {
          acc += stemIn[j] * stemW[wOff + j];
        }
        h[o] = acc <= 0.0 ? 0.0 : acc >= 6.0 ? 6.0 : acc;
      }

      // Residual depthwise-separable dilated causal blocks
      for (let bi = 0; bi < blocks.length; bi++) {
        const blk = blocks[bi];
        const hist = this.hists[bi];
        const hLen = hist.len;
        const curPos = hist.pos;
        hist.buf.set(h, curPos * hidden);

        // Depthwise causal conv + ReLU6
        const dwB = blk.dwB;
        const dwKC = blk.dwKC;
        const kSz = blk.kSz;
        const dil = blk.dil;
        for (let c = 0; c < hidden; c++) y[c] = dwB[c];
        for (let k = 0; k < kSz; k++) {
          const back = (kSz - 1 - k) * dil;
          let slot = curPos - back;
          if (slot < 0) slot += hLen;
          const xOff = slot * hidden;
          const wOff = k * hidden;
          for (let c = 0; c < hidden; c++) {
            y[c] += hist.buf[xOff + c] * dwKC[wOff + c];
          }
        }
        for (let c = 0; c < hidden; c++) {
          const v = y[c];
          y[c] = v <= 0.0 ? 0.0 : v >= 6.0 ? 6.0 : v;
        }
        hist.pos = curPos + 1 === hLen ? 0 : curPos + 1;

        // Pointwise 1x1 conv + ReLU6 + residual add
        const pwW = blk.pwW;
        const pwB = blk.pwB;
        for (let o = 0; o < hidden; o++) {
          let acc = pwB[o];
          const wOff = o * hidden;
          for (let c = 0; c < hidden; c++) {
            acc += y[c] * pwW[wOff + c];
          }
          z[o] = acc <= 0.0 ? 0.0 : acc >= 6.0 ? 6.0 : acc;
        }
        for (let o = 0; o < hidden; o++) {
          h[o] += z[o];
        }
      }

      // Latent head + L2 norm + INT8 quantization
      let normSq = 0.0;
      for (let d = 0; d < latDim; d++) {
        let acc = latB[d];
        const wOff = d * hidden;
        for (let c = 0; c < hidden; c++) {
          acc += h[c] * latW[wOff + c];
        }
        lat[d] = acc;
        normSq += acc * acc;
      }
      const inv = 127.0 / Math.max(Math.sqrt(normSq), 1e-6);
      const dstOff = t * latDim;
      for (let d = 0; d < latDim; d++) {
        let q = Math.round(lat[d] * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        hS8[dstOff + d] = q;
      }

      // Foreground-speech logit
      let fg = fgB;
      for (let c = 0; c < hidden; c++) {
        fg += h[c] * fgW[c];
      }
      fgOut[t] = fg;
    }
    return { hS8, fgLogit: fgOut };
  }
}

/** Parse flat `bg_bank_v5.bin` (`<II` T, D + int8[T*D] + float32[T]). */
export function parseBgBankV5(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const T = dv.getUint32(0, true);
  const D = dv.getUint32(4, true);
  const hBytes = T * D;
  const hS8 = new Int8Array(u8.buffer, u8.byteOffset + 8, hBytes);
  const fg = new Float32Array(u8.buffer, u8.byteOffset + 8 + hBytes, T);
  return { T, D, hS8, fg };
}

/** Exact port of `hark.v5_runtime.whisper_logmel80_v5_np` (with `local_agc=true` 0.32 s envelope AGC). */
export class WhisperLogMel80Frontend {
  constructor(cfg) {
    this.nMels = cfg.n_mels;
    this.nFft = cfg.n_fft;
    this.hop = cfg.hop_length;
    this.localAgc = cfg.local_agc !== false;
    this.window = decodeB64Float32(cfg.window);
    this.melFb = decodeB64Float32(cfg.mel_fb); // (80, 201) row-major
    this.fft = new FFT400();
    this._winBuf = new Float64Array(this.nFft);
    this._powBuf = new Float64Array(201);
  }

  compute(audio32k) {
    const S = audio32k.length;
    const pad = this.nFft >> 1;
    const padded = new Float32Array(S + 2 * pad);

    if (this.localAgc) {
      const k = Math.min(5120, Math.max(320, S));
      const pL = k >> 1;
      const pR = k - 1 - pL;
      const sqLen = S + pL + pR;
      const cs = new Float64Array(sqLen + 1);
      const useReflect = S > Math.max(pL, pR);
      for (let i = 0; i < sqLen; i++) {
        let src;
        if (i < pL) {
          src = useReflect ? pL - i : 0;
        } else if (i < pL + S) {
          src = i - pL;
        } else {
          const over = i - (pL + S);
          src = useReflect ? S - 2 - over : S - 1;
        }
        const v = audio32k[src];
        cs[i + 1] = cs[i] + v * v;
      }
      const M = Math.floor((sqLen - k) / 320) + 1;
      const gainLow = new Float32Array(M);
      for (let m = 0; m < M; m++) {
        const st = m * 320;
        const envRms = Math.sqrt((cs[st + k] - cs[st]) / k + 1e-10);
        gainLow[m] = Math.min(0.1 / Math.max(envRms, 3.5e-4), 64.0);
      }
      const ratio = M / S;
      for (let i = 0; i < S; i++) {
        let g;
        if (M === 1) {
          g = gainLow[0];
        } else {
          let x = (i + 0.5) * ratio - 0.5;
          if (x <= 0.0) {
            g = gainLow[0];
          } else if (x >= M - 1) {
            g = gainLow[M - 1];
          } else {
            const idx = Math.floor(x);
            const frac = x - idx;
            g = gainLow[idx] + (gainLow[idx + 1] - gainLow[idx]) * frac;
          }
        }
        let v = audio32k[i] * g;
        if (v < -1.0) v = -1.0;
        else if (v > 1.0) v = 1.0;
        padded[pad + i] = v;
      }
    } else {
      let sumSq = 0.0;
      for (let i = 0; i < S; i++) sumSq += audio32k[i] * audio32k[i];
      const rms = Math.sqrt(sumSq / S + 1e-10);
      const scale = Math.min(25.0, 0.1 / Math.max(rms, 1e-3));
      for (let i = 0; i < S; i++) {
        let v = audio32k[i] * scale;
        if (v < -1.0) v = -1.0;
        else if (v > 1.0) v = 1.0;
        padded[pad + i] = v;
      }
    }

    // Reflect-pad by pad = nFft / 2 = 200 on both ends
    for (let i = 0; i < pad; i++) {
      padded[pad - 1 - i] = padded[pad + 1 + i];
      padded[pad + S + i] = padded[pad + S - 2 - i];
    }

    const totalFrames = 1 + Math.floor((padded.length - this.nFft) / this.hop);
    const T = Math.max(1, totalFrames - 1); // 200 frames for 32000 samples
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

export function normalizeUtf8Phrase(text) {
  const s = text.normalize("NFKC").toLowerCase().trim();
  let out = "";
  for (const ch of s) {
    if (/[\p{L}\p{N}']/u.test(ch)) {
      out += ch;
    } else if (ch === "-" || /\s/.test(ch)) {
      out += " ";
    }
  }
  return out.trim().replace(/\s+/g, " ");
}

export function encodeUtf8Bytes(text, maxLen = 64) {
  const norm = normalizeUtf8Phrase(text);
  const raw = Array.from(UTF8_ENCODER.encode(norm)).slice(0, maxLen - 2);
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

/** Exact JS port of `hark.v5_runtime.generate_char_foils_np`. */
export function generateCharFoils(text, maxFoils = 8) {
  const norm = normalizeUtf8Phrase(text);
  if (!norm) return Array(maxFoils).fill("x");
  const foils = [];
  const seen = new Set([norm]);

  const add = (cand) => {
    const c = normalizeUtf8Phrase(cand);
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

/** Exact streaming port of `hark.v5_runtime.EspV5Decoder` (Gap-Viterbi + null + Z-cal + Peak-Hold). */
export class EspV5Decoder {
  constructor(
    { qS8, sal, L, latDim, fgVetoScale, nullWeight = 0.0, nullS8 = null, calOffset = 0.0, calScale = 1.0, holdFrames = 4 },
    { threshold = 0.0, useCalibration = true, refractoryFrames = 40, skipPenalty = 0.25 } = {}
  ) {
    this.qS8 = qS8;
    this.sal = sal;
    this.L = L;
    this.dim = latDim;
    this.fgWeight = fgVetoScale;
    this.nullWeight = nullWeight;
    this.nullS8 = nullS8;
    this.calOffset = calOffset;
    this.calScale = Math.max(calScale, 1e-4);
    this.useCalibration = Boolean(useCalibration);
    this.minDur = Math.max(4, Math.floor(L / 2));
    this.threshold = threshold;
    this.refractory = refractoryFrames;
    this.skip = skipPenalty;
    this.holdFrames = holdFrames;
    this.retriggerMargin = this.useCalibration ? 0.4 : 0.08;
    this.ringSize = 15;
    this.reset();
  }

  reset() {
    const G = this.ringSize;
    this.ring = new Float64Array(this.L * G).fill(-1e9);
    this.ringSt = new Int32Array(this.L * G);
    this.fgEma = 0.0;
    this.t = 0;
    this.cooldown = 0;
    this.lastFireScore = -1e9;
    this.holding = false;
    this.holdLeft = 0;
    this.peakT = 0;
    this.peakStart = 0;
    this.peakScore = -1e9;
  }

  scoreTrace(hS8, fgLogit, T) {
    const { L, dim, qS8, sal, skip, ringSize: G, ring, ringSt, nullWeight, nullS8 } = this;
    const invQ2 = 1.0 / (127.0 * 127.0);
    const scores = new Float32Array(T);
    scores.fill(-1e9);
    const starts = new Int32Array(T);
    const useNull = nullWeight > 0.0 && nullS8 !== null;
    let bestFrontier = 0;

    for (let fi = 0; fi < T; fi++) {
      const t = this.t;
      this.t += 1;
      const hOff = fi * dim;
      this.fgEma = 0.92 * this.fgEma + 0.08 * fgLogit[fi];
      const e = this.fgEma;
      const fgLogsig = e >= 0.0 ? -Math.log1p(Math.exp(-e)) : e - Math.log1p(Math.exp(e));
      const pos = t % G;

      let nullTerm = 0.0;
      if (useNull) {
        let nd = 0;
        for (let d = 0; d < dim; d++) nd += hS8[hOff + d] * nullS8[d];
        nullTerm = nullWeight * (nd * invQ2);
      }

      let dot0 = 0;
      for (let d = 0; d < dim; d++) dot0 += hS8[hOff + d] * qS8[d];
      const s0 = dot0 * invQ2 - nullTerm;
      ring[pos] = sal[0] * s0;
      ringSt[pos] = t;

      let curFrontier = s0 > 0.22 ? 1 : 0;

      for (let l = 1; l < L; l++) {
        let dot = 0;
        const qOff = l * dim;
        for (let d = 0; d < dim; d++) dot += hS8[hOff + d] * qS8[qOff + d];
        const sl = dot * invQ2 - nullTerm;
        const wl = sal[l];

        const prevOff = (l - 1) * G;
        let bv = -1e9;
        let bs = t;
        for (let k = 0; k < G; k++) {
          const v = ring[prevOff + k];
          if (v > bv) {
            bv = v;
            bs = ringSt[prevOff + k];
          }
        }
        let bestVal = bv > -5e8 ? bv + wl * sl : -1e9;
        let bestSt = bs;

        if (l >= 2) {
          const prev2Off = (l - 2) * G;
          let bv2 = -1e9;
          let bs2 = t;
          for (let k = 0; k < G; k++) {
            const v = ring[prev2Off + k];
            if (v > bv2) {
              bv2 = v;
              bs2 = ringSt[prev2Off + k];
            }
          }
          if (bv2 > -5e8) {
            const cand2 = bv2 + wl * sl - sal[l - 1] * skip;
            if (cand2 > bestVal) {
              bestVal = cand2;
              bestSt = bs2;
            }
          }
        } else if (l === 1) {
          const cand1 = wl * sl - sal[0] * skip;
          if (cand1 > bestVal) {
            bestVal = cand1;
            bestSt = t;
          }
        }

        ring[l * G + pos] = bestVal;
        ringSt[l * G + pos] = bestSt;
        if (bestVal > 0.08 && sl > 0.18) {
          curFrontier = l + 1;
        }
      }

      if (curFrontier > bestFrontier) bestFrontier = curFrontier;

      let endSc = ring[(L - 1) * G + pos];
      let endSt = ringSt[(L - 1) * G + pos];
      if (L >= 3) {
        const alt = ring[(L - 2) * G + pos] - sal[L - 1] * skip;
        if (alt > endSc) {
          endSc = alt;
          endSt = ringSt[(L - 2) * G + pos];
        }
      }
      if (endSc > -5e8 && t - endSt >= this.minDur) {
        const rawSc = endSc + this.fgWeight * fgLogsig;
        scores[fi] = this.useCalibration ? (rawSc - this.calOffset) / this.calScale : rawSc;
        starts[fi] = endSt;
      }
    }
    return { scores, starts, bestFrontier };
  }

  push(hS8, fgLogit, T) {
    const t0 = this.t;
    const { scores, starts, bestFrontier: rawFrontier } = this.scoreTrace(hS8, fgLogit, T);
    const events = [];
    let bestScore = -Infinity;
    let bestFrontier = rawFrontier;

    for (let i = 0; i < T; i++) {
      const t = t0 + i;
      const sc = scores[i];
      const st = starts[i];
      if (sc > -1e5 && sc > bestScore) bestScore = sc;

      if (this.holding) {
        if (sc > this.peakScore) {
          this.peakScore = sc;
          this.peakT = t;
          this.peakStart = st;
          this.holdLeft = this.holdFrames;
        } else {
          this.holdLeft -= 1;
        }
        if (this.holdLeft <= 0) {
          events.push({ endFrame: this.peakT, startFrame: this.peakStart, score: this.peakScore });
          bestFrontier = this.L;
          this.lastFireScore = this.peakScore;
          this.cooldown = this.refractory;
          this.holding = false;
        }
        continue;
      }

      if (this.cooldown > 0) {
        this.cooldown -= 1;
        if (sc >= this.threshold && sc >= this.lastFireScore + this.retriggerMargin) {
          this.holding = true;
          this.holdLeft = this.holdFrames;
          this.peakScore = sc;
          this.peakT = t;
          this.peakStart = st;
        }
        continue;
      }

      if (sc >= this.threshold) {
        if (this.holdFrames <= 0) {
          events.push({ endFrame: t, startFrame: st, score: sc });
          bestFrontier = this.L;
          this.lastFireScore = sc;
          this.cooldown = this.refractory;
        } else {
          this.holding = true;
          this.holdLeft = this.holdFrames;
          this.peakScore = sc;
          this.peakT = t;
          this.peakStart = st;
        }
      }
    }
    return { events, bestScore, frontier: bestFrontier };
  }

  flush() {
    if (this.holding) {
      const ev = { endFrame: this.peakT, startFrame: this.peakStart, score: this.peakScore };
      this.lastFireScore = this.peakScore;
      this.cooldown = this.refractory;
      this.holding = false;
      return [ev];
    }
    return [];
  }
}

function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return 0.0;
  const pos = q * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

export function resolveV5Sensitivity(presets, sensitivity = "balanced") {
  if (typeof sensitivity === "string" && presets[sensitivity]) {
    return { ...presets[sensitivity] };
  }
  const val = Math.max(0.0, Math.min(1.0, Number(sensitivity) || 0.5));
  const [lo, hi, t] =
    val <= 0.5 ? ["strict", "balanced", val / 0.5] : ["balanced", "sensitive", (val - 0.5) / 0.5];
  const a = presets[lo];
  const b = presets[hi];
  const out = {};
  for (const k of Object.keys(a)) {
    out[k] = a[k] + (b[k] - a[k]) * t;
  }
  return out;
}

/**
 * Compile any UTF-8 phrase into a Hark v0.5 enrollment target:
 * - Stage-1 `HKWPv5` query vectors + zero-shot background Z-calibration (`calOffset`, `calScale`)
 * - Memoized Stage-2 cohort text encodings (`q_ctx, q_lat, q_sal, q_pad`) via `stage2_text_v5.onnx`
 */
export async function enrollPhraseV5(
  phrase,
  language,
  config,
  ort,
  { qcSession, s2TextSession, espBin, bgBank },
  sensitivity = "balanced"
) {
  const clean = phrase.trim().replace(/\s+/g, " ");
  if (!clean) {
    throw new Error("Enter a wake phrase first.");
  }
  if (!/\p{L}/u.test(clean)) {
    throw new Error("Wake phrase must contain letters.");
  }
  const norm = normalizeUtf8Phrase(clean);
  const fullToks = encodeUtf8Bytes(clean);
  if (fullToks.length < 4) {
    throw new Error("Wake phrase is too short (use at least 2 characters).");
  }

  const { Tensor } = ort;
  const tokInt64 = BigInt64Array.from(fullToks, (x) => BigInt(x));
  const qcOut = await qcSession.run({
    token_ids: new Tensor("int64", tokInt64, [1, fullToks.length]),
    lengths: new Tensor("int64", BigInt64Array.from([BigInt(fullToks.length)]), [1]),
  });

  const latDim = config.stage1.lat_dim;
  const fullLat = qcOut.q_lat.data;
  const fullSal = qcOut.q_sal.data;

  // Exact BOS=256 / EOS=257 stripping matching `OnnxEspV5Compiler.compile`
  const hasBosEos = fullToks.length >= 4 && fullToks[0] === BOS_ID && fullToks[fullToks.length - 1] === EOS_ID;
  const startIdx = hasBosEos ? 1 : 0;
  const endIdx = hasBosEos ? fullToks.length - 1 : fullToks.length;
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

  // Zero-Shot Background Z-Calibration matching `OnnxEspV5Compiler.compile`
  let calOffset = 0.0;
  let calScale = 1.0;
  if (bgBank && bgBank.T > 0) {
    const calDec = new EspV5Decoder(
      {
        qS8,
        sal: sUse,
        L,
        latDim,
        fgVetoScale: espBin.fgVetoScale,
        nullWeight: espBin.nullWeight,
        nullS8: espBin.nullS8,
        calOffset: 0.0,
        calScale: 1.0,
        holdFrames: config.stage1.hold_frames ?? 4,
      },
      { threshold: 0.0, useCalibration: false }
    );
    const { scores } = calDec.scoreTrace(bgBank.hS8, bgBank.fg, bgBank.T);
    const valid = [];
    for (let i = 0; i < scores.length; i++) {
      if (scores[i] > -1e5) valid.push(scores[i]);
    }
    if (valid.length >= 100) {
      valid.sort((a, b) => a - b);
      const qAnchor = valid.length >= 15000 ? 0.99 : 0.995;
      const q95 = quantileSorted(valid, 0.95);
      const qHi = quantileSorted(valid, qAnchor);
      const q995 = quantileSorted(valid, 0.995);
      calOffset = qHi;
      calScale = Math.max(q995 - q95, 0.035);
    }
  }

  // Stage-2 cohort text encoding (computed once on enroll & cached!)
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
  const s2TextOut = await s2TextSession.run({
    token_ids: new Tensor("int64", allIds, [allSeqs.length, Lmax]),
    lengths: new Tensor("int64", allLens, [allSeqs.length]),
  });

  const sensCfg = resolveV5Sensitivity(config.sensitivity_presets, sensitivity);
  const shortGuard = norm.length <= 7 ? sensCfg.short_phrase_bonus : 0.0;
  const slug =
    clean
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "") || "wake";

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
    nullS8: espBin.nullS8,
    nullWeight: espBin.nullWeight,
    fgVetoScale: espBin.fgVetoScale,
    calOffset,
    calScale,
    holdFrames: config.stage1.hold_frames ?? 4,
    packetBytes: 32 + latDim + 4 * L + L * latDim,
    foils,
    s2Text: {
      q_ctx: { data: new Float32Array(s2TextOut.q_ctx.data), dims: Array.from(s2TextOut.q_ctx.dims) },
      q_lat: { data: new Float32Array(s2TextOut.q_lat.data), dims: Array.from(s2TextOut.q_lat.dims) },
      q_sal: { data: new Float32Array(s2TextOut.q_sal.data), dims: Array.from(s2TextOut.q_sal.dims) },
      q_pad: { data: Uint8Array.from(s2TextOut.q_pad.data, (v) => (v ? 1 : 0)), dims: Array.from(s2TextOut.q_pad.dims) },
    },
    s1Threshold: sensCfg.s1_threshold,
    vWeight: sensCfg.v_weight,
    combinedThreshold: Math.round((sensCfg.combined_threshold + shortGuard) * 10000) / 10000,
  };
}
