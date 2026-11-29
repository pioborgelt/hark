/**
 * Exact WebAudio port of `hark.microphone.StreamResampler`:
 * 63-tap Hamming-windowed sinc anti-alias FIR filter (cutoff = 7200 Hz)
 * plus continuous-phase linear rate conversion to 16 kHz mono, emitting 80 ms (1280-sample) chunks.
 */
function buildFir63(sourceRate, targetRate = 16000) {
  const taps = 63;
  const mid = (taps - 1) / 2; // 31
  const cutoffHz = 0.9 * (Math.min(sourceRate, targetRate) / 2); // 7200 Hz
  const fc = cutoffHz / sourceRate;
  const h = new Float64Array(taps);
  let sum = 0.0;
  for (let n = 0; n < taps; n++) {
    const m = n - mid;
    const sinc = m === 0 ? 2.0 * fc : Math.sin(2.0 * Math.PI * fc * m) / (Math.PI * m);
    const hamming = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * n) / (taps - 1));
    const val = sinc * hamming;
    h[n] = val;
    sum += val;
  }
  const out = new Float32Array(taps);
  for (let n = 0; n < taps; n++) {
    out[n] = h[n] / sum;
  }
  return out;
}

class HarkMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSize = 1280; // 80 ms at 16 kHz
    this.outBuf = new Float32Array(this.chunkSize);
    this.outFill = 0;

    if (sampleRate !== this.targetRate) {
      this.fir = buildFir63(sampleRate, this.targetRate);
      this.hist = new Float32Array(62);
      this.inputCount = 0;
      this.outputCount = 0;
      this.hasLast = false;
      this.lastSample = 0.0;
    }
  }

  _emitSample(s) {
    this.outBuf[this.outFill++] = s;
    if (this.outFill >= this.chunkSize) {
      const msg = this.outBuf;
      this.port.postMessage(msg, [msg.buffer]);
      this.outBuf = new Float32Array(this.chunkSize);
      this.outFill = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) return true;

    const len = ch0.length;
    let mono = ch0;
    if (input.length > 1 && input[1] && input[1].length === len) {
      mono = new Float32Array(len);
      const nCh = input.length;
      for (let i = 0; i < len; i++) {
        let s = 0.0;
        for (let c = 0; c < nCh; c++) s += input[c][i];
        mono[i] = s / nCh;
      }
    }

    if (sampleRate === this.targetRate) {
      for (let i = 0; i < len; i++) {
        this._emitSample(mono[i]);
      }
      return true;
    }

    // 1. Causal 63-tap FIR low-pass filter across block boundaries
    const fir = this.fir;
    const hist = this.hist;
    const filtered = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      let acc = fir[0] * mono[i];
      for (let k = 1; k < 63; k++) {
        const sample = i - k >= 0 ? mono[i - k] : hist[62 + (i - k)];
        acc += fir[k] * sample;
      }
      filtered[i] = acc;
    }
    if (len >= 62) {
      hist.set(mono.subarray(len - 62, len), 0);
    } else {
      hist.copyWithin(0, len);
      hist.set(mono, 62 - len);
    }

    // 2. Continuous-phase linear interpolation matching hark.microphone.StreamResampler
    const lastLen = this.hasLast ? 1 : 0;
    const start = this.inputCount - lastLen;
    this.inputCount += len;
    const stop = Math.floor(((this.inputCount - 1) * this.targetRate) / sampleRate) + 1;
    const dataLen = lastLen + len;

    for (let outIdx = this.outputCount; outIdx < stop; outIdx++) {
      const pos = (outIdx * sampleRate) / this.targetRate - start;
      const i0 = Math.max(0, Math.min(dataLen - 1, Math.floor(pos)));
      const i1 = Math.min(dataLen - 1, i0 + 1);
      const frac = pos - i0;
      const v0 = this.hasLast ? (i0 === 0 ? this.lastSample : filtered[i0 - 1]) : filtered[i0];
      const v1 = this.hasLast ? (i1 === 0 ? this.lastSample : filtered[i1 - 1]) : filtered[i1];
      this._emitSample(v0 + (v1 - v0) * frac);
    }
    this.outputCount = stop;
    this.lastSample = filtered[len - 1];
    this.hasLast = true;
    return true;
  }
}

registerProcessor("hark-mic-processor", HarkMicProcessor);
