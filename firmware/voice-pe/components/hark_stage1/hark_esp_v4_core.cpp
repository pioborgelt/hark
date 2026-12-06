#include "hark_esp_v4_core.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
#define HARK_USE_ESP32S3_PIE 1
#else
#define HARK_USE_ESP32S3_PIE 0
#endif

namespace hark_v4 {

namespace {

static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kAgcAlpha = 0.05f;
static constexpr float kTargetRms = 0.10f;
static constexpr float kRmsFloor = 1e-4f;
static constexpr float kMaxGain = 64.0f;

inline uint16_t read_u16_le(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline float read_f32_le(const uint8_t *p) {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(float));
  return v;
}

// IEEE-754 binary16 -> float32 (exact for all normal/subnormal/zero values).
inline float f16_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline int8_t quantize_round_clamp_s8(float x) {
  int v = static_cast<int>(std::lrintf(x));
  if (v > 127) return 127;
  if (v < -127) return -127;
  return static_cast<int8_t>(v);
}

inline float quantize_sym_s8(const float *src, int len, int8_t *dst_aligned16, float fixed_amax = 0.0f) {
  float amax = fixed_amax;
  if (amax <= 0.0f) {
    amax = 1e-6f;
    for (int i = 0; i < len; ++i) {
      float a = std::fabs(src[i]);
      if (a > amax) amax = a;
    }
  }
  const float inv_scale = 127.0f / amax;
  for (int i = 0; i < len; ++i) {
    dst_aligned16[i] = quantize_round_clamp_s8(src[i] * inv_scale);
  }
  return amax * (1.0f / 127.0f);
}

inline float relu6(float x) {
  if (x <= 0.0f) return 0.0f;
  if (x >= 6.0f) return 6.0f;
  return x;
}

}  // namespace

// ============================================================================
// ESP32-S3 PIE 128-bit INT8 SIMD Dot Product (16 MACs / loop iteration)
// ============================================================================
int32_t dot_s8_16x(const int8_t *a_aligned16, const int8_t *b_any, int len_mul16) {
#if HARK_USE_ESP32S3_PIE
  const int32_t n_blocks = len_mul16 >> 4;
  int32_t acc = 0;
  const int32_t shift = 0;
  const int8_t *pa = a_aligned16;
  const int8_t *pb = b_any;

  if ((reinterpret_cast<uintptr_t>(pb) & 15u) == 0u) {
    int32_t cnt = n_blocks;
    asm volatile(
        "ee.zero.accx\n\t"
        "loopgtz %[cnt], 1f\n\t"
        "ee.vld.128.ip q0, %[pa], 16\n\t"
        "ee.vld.128.ip q1, %[pb], 16\n\t"
        "ee.vmulas.s8.accx q0, q1\n\t"
        "1:\n\t"
        "ee.srs.accx %[acc], %[shift], 0\n\t"
        : [pa] "+r"(pa), [pb] "+r"(pb), [cnt] "+r"(cnt), [acc] "=r"(acc)
        : [shift] "r"(shift)
        : "memory");
    return acc;
  } else {
    // Unaligned `pb`: load first aligned 16-byte word & capture misalignment into SAR_BYTE.
    // Because len_mul16 > 0 is a multiple of 16 and (pb & 15) != 0, pb[len_mul16 - 1]
    // strictly lies inside the (n_blocks + 1)-th 16-byte aligned word (zero OOB reads).
    int32_t cnt = n_blocks;
    asm volatile(
        "ee.zero.accx\n\t"
        "ee.ld.128.usar.ip q2, %[pb], 16\n\t"
        "loopgtz %[cnt], 2f\n\t"
        "ee.vld.128.ip q0, %[pa], 16\n\t"
        "ee.vld.128.ip q3, %[pb], 16\n\t"
        "ee.src.q q1, q2, q3\n\t"
        "ee.orq q2, q3, q3\n\t"
        "ee.vmulas.s8.accx q0, q1\n\t"
        "2:\n\t"
        "ee.srs.accx %[acc], %[shift], 0\n\t"
        : [pa] "+r"(pa), [pb] "+r"(pb), [cnt] "+r"(cnt), [acc] "=r"(acc)
        : [shift] "r"(shift)
        : "memory");
    return acc;
  }
#else
  int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  for (int i = 0; i < len_mul16; i += 4) {
    acc0 += static_cast<int32_t>(a_aligned16[i + 0]) * static_cast<int32_t>(b_any[i + 0]);
    acc1 += static_cast<int32_t>(a_aligned16[i + 1]) * static_cast<int32_t>(b_any[i + 1]);
    acc2 += static_cast<int32_t>(a_aligned16[i + 2]) * static_cast<int32_t>(b_any[i + 2]);
    acc3 += static_cast<int32_t>(a_aligned16[i + 3]) * static_cast<int32_t>(b_any[i + 3]);
  }
  return (acc0 + acc1) + (acc2 + acc3);
#endif
}

bool self_test_dot_s8() {
  alignas(16) int8_t a[240];
  alignas(16) int8_t b_buf[256];
  for (int i = 0; i < 240; ++i) a[i] = static_cast<int8_t>(((i * 37) % 251) - 125);
  for (int i = 0; i < 256; ++i) b_buf[i] = static_cast<int8_t>(((i * 53 + 11) % 251) - 125);
  const int lengths[4] = {128, 144, 208, 240};
  for (int li = 0; li < 4; ++li) {
    const int len = lengths[li];
    for (int off = 0; off < 16; ++off) {
      int32_t ref = 0;
      for (int i = 0; i < len; ++i) {
        ref += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b_buf[off + i]);
      }
      if (dot_s8_16x(a, b_buf + off, len) != ref) {
        return false;
      }
    }
  }
  return true;
}

// ============================================================================
// 1. CausalLogMelNorm48 Implementation
// ============================================================================
CausalLogMelNorm48::CausalLogMelNorm48() {
  this->init_tables_();
  this->reset();
}

void CausalLogMelNorm48::reset() {
  std::memset(this->pcm_win_, 0, sizeof(this->pcm_win_));
  this->pcm_fill_ = 0;
  this->rms_ema_ = 0.01f;
  this->agc_initialized_ = false;
}

void CausalLogMelNorm48::init_tables_() {
  // Periodic Hann window matching torch.hann_window(400)
  for (int n = 0; n < kWinLength; ++n) {
    this->window_[n] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) / static_cast<float>(kWinLength)));
  }

  // Radix-2 FFT twiddle factors & bit-reversal table for N=512 (log2=9)
  for (int i = 0; i < kFftSize / 2; ++i) {
    float angle = -2.0f * kPi * static_cast<float>(i) / static_cast<float>(kFftSize);
    this->twiddle_re_[i] = std::cos(angle);
    this->twiddle_im_[i] = std::sin(angle);
  }
  for (int i = 0; i < kFftSize; ++i) {
    uint16_t r = 0;
    int v = i;
    for (int b = 0; b < 9; ++b) {
      r = static_cast<uint16_t>((r << 1) | (v & 1));
      v >>= 1;
    }
    this->bitrev_[i] = r;
  }

  // Exact 48-bin HTK triangular Mel filterbank matching hark/esp_v4_model.py:CausalLogMelNorm48
  float hz[kMelBins + 2];
  const double mel_lo = std::log10(1.0 + 50.0 / 700.0);
  const double mel_hi = std::log10(1.0 + 7600.0 / 700.0);
  for (int m = 0; m < kMelBins + 2; ++m) {
    double frac = static_cast<double>(m) / static_cast<double>(kMelBins + 1);
    double p = mel_lo + frac * (mel_hi - mel_lo);
    hz[m] = static_cast<float>(700.0 * (std::pow(10.0, p) - 1.0));
  }

  uint16_t w_off = 0;
  for (int m = 0; m < kMelBins; ++m) {
    const float lo = hz[m];
    const float mid = hz[m + 1];
    const float hi = hz[m + 2];
    const float den_l = (mid - lo) > 1e-6f ? (mid - lo) : 1e-6f;
    const float den_r = (hi - mid) > 1e-6f ? (hi - mid) : 1e-6f;

    uint16_t start_bin = kFftBins;
    uint16_t end_bin = 0;
    for (int f = 0; f < kFftBins; ++f) {
      float freq = static_cast<float>(f) * (static_cast<float>(kSampleRate) * 0.5f / static_cast<float>(kFftBins - 1));
      float left = (freq - lo) / den_l;
      float right = (hi - freq) / den_r;
      float val = left < right ? left : right;
      if (val > 0.0f) {
        if (start_bin == kFftBins) start_bin = static_cast<uint16_t>(f);
        end_bin = static_cast<uint16_t>(f + 1);
      }
    }

    this->mel_bands_[m].start_bin = start_bin;
    this->mel_bands_[m].count = (end_bin > start_bin) ? static_cast<uint16_t>(end_bin - start_bin) : 0;
    this->mel_bands_[m].weight_offset = w_off;
    for (uint16_t f = start_bin; f < end_bin; ++f) {
      float freq = static_cast<float>(f) * (static_cast<float>(kSampleRate) * 0.5f / static_cast<float>(kFftBins - 1));
      float left = (freq - lo) / den_l;
      float right = (hi - freq) / den_r;
      float val = left < right ? left : right;
      if (val < 0.0f) val = 0.0f;
      if (w_off < sizeof(this->mel_weights_) / sizeof(float)) {
        this->mel_weights_[w_off++] = val;
      }
    }
  }
}

void CausalLogMelNorm48::rfft512_power_(const float in400[kWinLength], float power257[kFftBins]) {
  float *re = this->fft_re_;
  float *im = this->fft_im_;

  // Bit-reversed copy + zero-pad [400..511]
  for (int i = 0; i < kFftSize; ++i) {
    uint16_t j = this->bitrev_[i];
    re[i] = (j < kWinLength) ? in400[j] : 0.0f;
    im[i] = 0.0f;
  }

  // Iterative Radix-2 Cooley-Tukey FFT (9 stages for N=512)
  for (int len = 2; len <= kFftSize; len <<= 1) {
    const int half = len >> 1;
    const int step = kFftSize / len;
    for (int i = 0; i < kFftSize; i += len) {
      int tw_idx = 0;
      for (int j = 0; j < half; ++j) {
        const float wr = this->twiddle_re_[tw_idx];
        const float wi = this->twiddle_im_[tw_idx];
        tw_idx += step;

        const int u = i + j;
        const int v = u + half;
        const float tr = wr * re[v] - wi * im[v];
        const float ti = wr * im[v] + wi * re[v];

        re[v] = re[u] - tr;
        im[v] = im[u] - ti;
        re[u] += tr;
        im[u] += ti;
      }
    }
  }

  for (int k = 0; k < kFftBins; ++k) {
    power257[k] = re[k] * re[k] + im[k] * im[k];
  }
}

void CausalLogMelNorm48::compute_frame(const float win400[kWinLength], float out_feat[kMelBins]) {
  // 1. Frame RMS + 1-pole causal RMS-AGC
  float sq_sum = 0.0f;
  for (int i = 0; i < kWinLength; ++i) {
    sq_sum += win400[i] * win400[i];
  }
  const float frm_rms = std::sqrt(sq_sum * (1.0f / static_cast<float>(kWinLength)) + 1e-12f);
  if (!this->agc_initialized_) {
    this->rms_ema_ = frm_rms > kRmsFloor ? frm_rms : kRmsFloor;
    this->agc_initialized_ = true;
  }
  this->rms_ema_ = (1.0f - kAgcAlpha) * this->rms_ema_ + kAgcAlpha * frm_rms;

  const float denom = this->rms_ema_ > kRmsFloor ? this->rms_ema_ : kRmsFloor;
  float gain = kTargetRms / denom;
  if (gain > kMaxGain) gain = kMaxGain;

  // 2. Apply gain & Hann window -> 512-pt RFFT power spectrum
  for (int i = 0; i < kWinLength; ++i) {
    this->windowed_[i] = win400[i] * gain * this->window_[i];
  }
  this->rfft512_power_(this->windowed_, this->power_);

  // 3. Sparse 48-bin Log-Mel
  float mel[kMelBins];
  float mean = 0.0f;
  for (int m = 0; m < kMelBins; ++m) {
    const MelBand &b = this->mel_bands_[m];
    const float *w = this->mel_weights_ + b.weight_offset;
    const float *p = this->power_ + b.start_bin;
    float acc = 0.0f;
    for (uint16_t k = 0; k < b.count; ++k) {
      acc += p[k] * w[k];
    }
    if (acc < 1e-7f) acc = 1e-7f;
    mel[m] = std::log(acc);
    mean += mel[m];
  }
  mean *= (1.0f / static_cast<float>(kMelBins));

  // 4. Per-frame z-norm (ddof=1, std_min=0.1, clamp [-4, 4])
  float var_sum = 0.0f;
  for (int m = 0; m < kMelBins; ++m) {
    float d = mel[m] - mean;
    var_sum += d * d;
  }
  float std_v = std::sqrt(var_sum / static_cast<float>(kMelBins - 1));
  if (std_v < 0.1f) std_v = 0.1f;
  const float inv_std = 1.0f / std_v;

  for (int m = 0; m < kMelBins; ++m) {
    float z = (mel[m] - mean) * inv_std;
    if (z < -4.0f) z = -4.0f;
    if (z > 4.0f) z = 4.0f;
    out_feat[m] = z;
  }
}

// ============================================================================
// 2. HKEV4I8 & HKEV5I8 Binary Parser & Streaming Folded-INT8 Encoder
// ============================================================================
bool ModelView::parse(const uint8_t *blob, size_t size) {
  if (blob == nullptr || size < 22) return false;
  const bool magic_v4 = (std::memcmp(blob, "HKEV4I8\0", 8) == 0);
  const bool magic_v5 = (std::memcmp(blob, "HKEV5I8\0", 8) == 0);
  if (!magic_v4 && !magic_v5) return false;
  if (magic_v5 && size < 26) return false;

  this->is_v5 = magic_v5;
  this->version = read_u16_le(blob + 8);
  this->bins = read_u16_le(blob + 10);
  this->hidden = read_u16_le(blob + 12);
  this->lat_dim = read_u16_le(blob + 14);
  this->num_layers = read_u16_le(blob + 16);
  this->fg_veto_scale = read_f32_le(blob + 18);
  this->null_weight = magic_v5 ? read_f32_le(blob + 22) : 0.0f;
  this->null_s8 = nullptr;

  if (this->bins != kMelBins || this->hidden == 0 || this->hidden > kMaxHidden || (this->hidden % 16) != 0) {
    return false;
  }
  if (this->lat_dim == 0 || this->lat_dim > kMaxLatDim || (this->lat_dim % 16) != 0) {
    return false;
  }
  if (this->num_layers < 5 || ((this->num_layers - 3) % 2) != 0) {
    return false;
  }
  this->num_blocks = static_cast<uint16_t>((this->num_layers - 3) / 2);
  if (this->num_blocks > kMaxBlocks) return false;

  size_t off = magic_v5 ? 26u : 22u;
  if (magic_v5) {
    if (off + this->lat_dim > size) return false;
    this->null_s8 = reinterpret_cast<const int8_t *>(blob + off);
    off = (off + this->lat_dim + 3u) & ~size_t{3u};
  }
  auto parse_layer = [&](LayerView &out) -> bool {
    if (off + 12 > size) return false;
    out.d0 = read_u16_le(blob + off + 0);
    out.d1 = read_u16_le(blob + off + 2);
    out.d2 = read_u16_le(blob + off + 4);
    out.groups = read_u16_le(blob + off + 6);
    out.dilation = read_u16_le(blob + off + 8);
    out.kernel_size = read_u16_le(blob + off + 10);
    off += 12;

    const size_t w_bytes = static_cast<size_t>(out.d0) * out.d1 * out.d2;
    const size_t w_end = off + w_bytes;
    const size_t sb_off = (w_end + 3u) & ~size_t{3u};
    const size_t sb_bytes = static_cast<size_t>(out.d0) * sizeof(float) * 2u;
    if (sb_off + sb_bytes > size) return false;

    out.weight_s8 = reinterpret_cast<const int8_t *>(blob + off);
    off = sb_off;
    out.scales_f32 = reinterpret_cast<const float *>(blob + off);
    off += static_cast<size_t>(out.d0) * sizeof(float);
    out.bias_f32 = reinterpret_cast<const float *>(blob + off);
    off += static_cast<size_t>(out.d0) * sizeof(float);
    return true;
  };

  if (!parse_layer(this->stem)) return false;
  if (this->stem.d0 != this->hidden || this->stem.d1 != this->bins || this->stem.d2 != 5) return false;

  for (uint16_t b = 0; b < this->num_blocks; ++b) {
    if (!parse_layer(this->dw[b])) return false;
    if (!parse_layer(this->pw[b])) return false;
    if (this->dw[b].d0 != this->hidden || this->dw[b].d1 != 1 || this->dw[b].d2 != 5 ||
        this->dw[b].groups != this->hidden) {
      return false;
    }
    if (this->pw[b].d0 != this->hidden || this->pw[b].d1 != this->hidden || this->pw[b].d2 != 1) {
      return false;
    }
  }

  if (!parse_layer(this->lat_head)) return false;
  if (!parse_layer(this->fg_head)) return false;
  if (this->lat_head.d0 != this->lat_dim || this->lat_head.d1 != this->hidden) return false;
  if (this->fg_head.d0 != 1 || this->fg_head.d1 != this->hidden) return false;

  return true;
}

HarkEspV4Encoder::~HarkEspV4Encoder() { this->release_(); }

void HarkEspV4Encoder::release_() {
  auto do_free = this->free_fn_ ? this->free_fn_ : std::free;
  if (this->rb_data_ != nullptr) {
    do_free(this->rb_data_);
    this->rb_data_ = nullptr;
  }
  if (this->rb_scales_ != nullptr) {
    do_free(this->rb_scales_);
    this->rb_scales_ = nullptr;
  }
  this->ready_ = false;
  this->state_bytes_ = 0;
}

bool HarkEspV4Encoder::init(const uint8_t *model_blob, size_t model_size, AllocFn alloc_fn, FreeFn free_fn) {
  this->release_();
  this->alloc_fn_ = alloc_fn;
  this->free_fn_ = free_fn;

  if (!this->model_.parse(model_blob, model_size)) {
    return false;
  }

  size_t total_slots = 0;
  for (uint16_t b = 0; b < this->model_.num_blocks; ++b) {
    const uint16_t ctx = static_cast<uint16_t>(4u * this->model_.dw[b].dilation);
    this->blk_ctx_[b] = ctx;
    this->blk_offset_[b] = static_cast<uint16_t>(total_slots);
    this->blk_pos_[b] = 0;
    total_slots += ctx;
  }
  this->rb_total_slots_ = total_slots;

  auto do_alloc = this->alloc_fn_ ? this->alloc_fn_ : std::malloc;
  const size_t data_bytes = total_slots * this->model_.hidden;
  const size_t scale_bytes = total_slots * sizeof(float);
  this->rb_data_ = static_cast<int8_t *>(do_alloc(data_bytes));
  this->rb_scales_ = static_cast<float *>(do_alloc(scale_bytes));
  if (this->rb_data_ == nullptr || this->rb_scales_ == nullptr) {
    this->release_();
    return false;
  }

  this->state_bytes_ = data_bytes + scale_bytes + sizeof(this->stem_hist_);
  this->ready_ = true;
  this->reset();
  return true;
}

void HarkEspV4Encoder::reset() {
  std::memset(this->stem_hist_, 0, sizeof(this->stem_hist_));
  this->stem_pos_ = 0;
  if (this->rb_data_ != nullptr) {
    std::memset(this->rb_data_, 0, this->rb_total_slots_ * this->model_.hidden);
  }
  if (this->rb_scales_ != nullptr) {
    for (size_t i = 0; i < this->rb_total_slots_; ++i) {
      this->rb_scales_[i] = 1.0f;
    }
  }
  for (uint16_t b = 0; b < this->model_.num_blocks; ++b) {
    this->blk_pos_[b] = 0;
  }
}

void HarkEspV4Encoder::step_frame(const float feat48[kMelBins], int8_t out_h_lat_s8[kMaxLatDim], float *out_fg_logit) {
  const int H = this->model_.hidden;
  const int Ldim = this->model_.lat_dim;

  // --------------------------------------------------------------------------
  // 1. Causal Stem Conv1d (48 -> H, k=5): assemble channel-major (48, 5) = 240
  //    Symmetric fixed-range INT8 quantization matching QAT amax=4.0
  // --------------------------------------------------------------------------
  {
    static constexpr float kStemInvScale = 127.0f / 4.0f;
    static constexpr float kStemScale = 4.0f / 127.0f;

    // Ringbuffer indices from oldest (t-4) to newest (t-1): stem_pos_ is oldest slot
    const int p0 = this->stem_pos_;
    const int p1 = (p0 + 1) & 3;
    const int p2 = (p0 + 2) & 3;
    const int p3 = (p0 + 3) & 3;

    int8_t *dst = this->q_scratch_;
    for (int c = 0; c < kMelBins; ++c) {
      dst[0] = quantize_round_clamp_s8(this->stem_hist_[p0][c] * kStemInvScale);
      dst[1] = quantize_round_clamp_s8(this->stem_hist_[p1][c] * kStemInvScale);
      dst[2] = quantize_round_clamp_s8(this->stem_hist_[p2][c] * kStemInvScale);
      dst[3] = quantize_round_clamp_s8(this->stem_hist_[p3][c] * kStemInvScale);
      dst[4] = quantize_round_clamp_s8(feat48[c] * kStemInvScale);
      dst += 5;
    }

    // Overwrite oldest slot with current frame and advance ring pointer
    std::memcpy(this->stem_hist_[p0], feat48, kMelBins * sizeof(float));
    this->stem_pos_ = p1;

    const LayerView &stem = this->model_.stem;
    constexpr int kStemInLen = kMelBins * 5;  // 240 (15 * 16)
    for (int oc = 0; oc < H; ++oc) {
      const int8_t *w_row = stem.weight_s8 + static_cast<size_t>(oc) * kStemInLen;
      const int32_t acc = dot_s8_16x(this->q_scratch_, w_row, kStemInLen);
      this->h_buf_[oc] = relu6(static_cast<float>(acc) * (kStemScale * stem.scales_f32[oc]) + stem.bias_f32[oc]);
    }
  }

  // --------------------------------------------------------------------------
  // 2. 10x Causal Dilated Depthwise-Separable Residual Blocks
  // --------------------------------------------------------------------------
  for (uint16_t b = 0; b < this->model_.num_blocks; ++b) {
    const LayerView &dw = this->model_.dw[b];
    const LayerView &pw = this->model_.pw[b];
    const int d = dw.dilation;
    const int ctx = this->blk_ctx_[b];  // 4 * d
    const int base = this->blk_offset_[b];
    const int head = this->blk_pos_[b];  // oldest slot = t - 4*d

    // Tap indices inside circular buffer [0..ctx-1]
    const int idx0 = head;
    const int idx1 = (head + d >= ctx) ? (head + d - ctx) : (head + d);
    const int idx2 = (head + 2 * d >= ctx) ? (head + 2 * d - ctx) : (head + 2 * d);
    const int idx3 = (head + 3 * d >= ctx) ? (head + 3 * d - ctx) : (head + 3 * d);

    const int8_t *s0 = this->rb_data_ + static_cast<size_t>(base + idx0) * H;
    const int8_t *s1 = this->rb_data_ + static_cast<size_t>(base + idx1) * H;
    const int8_t *s2 = this->rb_data_ + static_cast<size_t>(base + idx2) * H;
    const int8_t *s3 = this->rb_data_ + static_cast<size_t>(base + idx3) * H;

    const float sc0 = this->rb_scales_[base + idx0];
    const float sc1 = this->rb_scales_[base + idx1];
    const float sc2 = this->rb_scales_[base + idx2];
    const float sc3 = this->rb_scales_[base + idx3];

    // Depthwise Conv1d (groups = H, k = 5) + ReLU6 -> quantize directly to q_scratch_ (amax=6.0)
    static constexpr float kRelu6InvScale = 127.0f / 6.0f;
    static constexpr float kRelu6Scale = 6.0f / 127.0f;

    const int8_t *dw_w = dw.weight_s8;
    const float *dw_sc = dw.scales_f32;
    const float *dw_b = dw.bias_f32;
    for (int c = 0; c < H; ++c) {
      const float wsc = dw_sc[c];
      const int8_t *wc = dw_w + c * 5;
      float acc = static_cast<float>(s0[c]) * (sc0 * static_cast<float>(wc[0])) +
                  static_cast<float>(s1[c]) * (sc1 * static_cast<float>(wc[1])) +
                  static_cast<float>(s2[c]) * (sc2 * static_cast<float>(wc[2])) +
                  static_cast<float>(s3[c]) * (sc3 * static_cast<float>(wc[3]));
      float y = relu6((acc + this->h_buf_[c] * static_cast<float>(wc[4])) * wsc + dw_b[c]);
      this->q_scratch_[c] = quantize_round_clamp_s8(y * kRelu6InvScale);
    }

    // Push current h_buf_ into oldest ringbuffer slot (quantized per-slot symmetric INT8)
    int8_t *dst_slot = this->rb_data_ + static_cast<size_t>(base + head) * H;
    this->rb_scales_[base + head] = quantize_sym_s8(this->h_buf_, H, dst_slot);
    this->blk_pos_[b] = static_cast<uint16_t>((head + 1 == ctx) ? 0 : (head + 1));

    // Pointwise Conv1d (H -> H, k=1) + ReLU6 + Residual Add (100% PIE INT8 SIMD!)
    for (int oc = 0; oc < H; ++oc) {
      const int8_t *w_row = pw.weight_s8 + static_cast<size_t>(oc) * H;
      const int32_t acc = dot_s8_16x(this->q_scratch_, w_row, H);
      const float y2 = relu6(static_cast<float>(acc) * (kRelu6Scale * pw.scales_f32[oc]) + pw.bias_f32[oc]);
      this->h_buf_[oc] += y2;
    }
  }

  // --------------------------------------------------------------------------
  // 3. Dual On-Chip Heads: lat_head (H -> 128, L2-norm INT8) + fg_head (H -> 1)
  // --------------------------------------------------------------------------
  const float h_scale = quantize_sym_s8(this->h_buf_, H, this->q_scratch_);

  const LayerView &lh = this->model_.lat_head;
  float norm_sq = 0.0f;
  for (int oc = 0; oc < Ldim; ++oc) {
    const int8_t *w_row = lh.weight_s8 + static_cast<size_t>(oc) * H;
    const int32_t acc = dot_s8_16x(this->q_scratch_, w_row, H);
    const float v = static_cast<float>(acc) * (h_scale * lh.scales_f32[oc]) + lh.bias_f32[oc];
    this->lat_buf_[oc] = v;
    norm_sq += v * v;
  }
  const float nrm = std::sqrt(norm_sq);
  const float inv_nrm = 127.0f / (nrm > 1e-6f ? nrm : 1e-6f);
  for (int oc = 0; oc < Ldim; ++oc) {
    out_h_lat_s8[oc] = quantize_round_clamp_s8(this->lat_buf_[oc] * inv_nrm);
  }

  const LayerView &fh = this->model_.fg_head;
  const int32_t fg_acc = dot_s8_16x(this->q_scratch_, fh.weight_s8, H);
  if (out_fg_logit != nullptr) {
    *out_fg_logit = static_cast<float>(fg_acc) * (h_scale * fh.scales_f32[0]) + fh.bias_f32[0];
  }
}

// ============================================================================
// 3. HKWPv4 & HKWPv5 Packet Parser & Monotonic Character-Embedding Decoder
// ============================================================================
bool Hkwp4Packet::validate(const uint8_t *data, size_t size, uint16_t *out_length) {
  if (data == nullptr || size < 18) return false;
  const bool magic_v4 = (std::memcmp(data, "HKWPv4\0\0", 8) == 0);
  const bool magic_v5 = (std::memcmp(data, "HKWPv5\0\0", 8) == 0);
  if (!magic_v4 && !magic_v5) return false;

  if (magic_v4) {
    const uint16_t length = read_u16_le(data + 10);
    const uint16_t lat_dim = read_u16_le(data + 12);
    if (length == 0 || length > kMaxPhraseChars) return false;
    if (lat_dim == 0 || lat_dim > kMaxLatDim || (lat_dim % 16) != 0) return false;
    size_t off = 18 + static_cast<size_t>(length) * 2u;
    if (off > size) return false;
    while ((off % 16u) != 0u) ++off;
    if (off + static_cast<size_t>(length) * lat_dim > size) return false;
    if (out_length != nullptr) *out_length = length;
    return true;
  }

  // HKWPv5: <8sHHHHffff (32 bytes) + null_s8[lat_dim] + sal_f32[L] + q_s8[L * lat_dim]
  if (size < 32) return false;
  const uint16_t length = read_u16_le(data + 10);
  const uint16_t lat_dim = read_u16_le(data + 12);
  if (length == 0 || length > kMaxPhraseChars) return false;
  if (lat_dim == 0 || lat_dim > kMaxLatDim || (lat_dim % 16) != 0) return false;
  const size_t need = 32u + static_cast<size_t>(lat_dim) + static_cast<size_t>(length) * 4u +
                      static_cast<size_t>(length) * static_cast<size_t>(lat_dim);
  if (size < need) return false;
  if (out_length != nullptr) *out_length = length;
  return true;
}

bool Hkwp4Packet::parse(const uint8_t *data, size_t size) {
  if (!validate(data, size)) return false;

  const bool magic_v5 = (std::memcmp(data, "HKWPv5\0\0", 8) == 0);
  this->is_v5 = magic_v5;
  this->version = read_u16_le(data + 8);
  this->length = read_u16_le(data + 10);
  this->lat_dim = read_u16_le(data + 12);

  if (!magic_v5) {
    this->hold_frames = 0;
    this->fg_veto_scale = read_f32_le(data + 14);
    this->null_weight = 0.0f;
    this->cal_offset = 0.0f;
    this->cal_scale = 1.0f;
    std::memset(this->null_s8, 0, sizeof(this->null_s8));

    size_t off = 18;
    for (uint16_t i = 0; i < this->length; ++i) {
      this->sal[i] = f16_to_f32(read_u16_le(data + off + static_cast<size_t>(i) * 2u));
    }
    off += static_cast<size_t>(this->length) * 2u;
    while ((off % 16u) != 0u) ++off;

    const size_t q_bytes = static_cast<size_t>(this->length) * this->lat_dim;
    std::memcpy(this->q_s8, data + off, q_bytes);
    return true;
  }

  this->hold_frames = read_u16_le(data + 14);
  this->fg_veto_scale = read_f32_le(data + 16);
  this->null_weight = read_f32_le(data + 20);
  this->cal_offset = read_f32_le(data + 24);
  this->cal_scale = read_f32_le(data + 28);
  if (this->cal_scale < 1e-4f) this->cal_scale = 1.0f;

  size_t off = 32;
  std::memcpy(this->null_s8, data + off, this->lat_dim);
  off += this->lat_dim;
  for (uint16_t i = 0; i < this->length; ++i) {
    this->sal[i] = read_f32_le(data + off + static_cast<size_t>(i) * 4u);
  }
  off += static_cast<size_t>(this->length) * 4u;
  const size_t q_bytes = static_cast<size_t>(this->length) * this->lat_dim;
  std::memcpy(this->q_s8, data + off, q_bytes);
  return true;
}

bool EspV4Decoder::load_packet(const uint8_t *pkt_data, size_t pkt_size, float threshold, int refractory_frames,
                               float skip_penalty) {
  if (!Hkwp4Packet::validate(pkt_data, pkt_size)) return false;
  if (!this->packet_.parse(pkt_data, pkt_size)) return false;
  this->threshold_ = threshold;
  this->fg_weight_ = this->packet_.fg_veto_scale;
  this->refractory_ = refractory_frames;
  this->skip_penalty_ = skip_penalty;

  if (this->packet_.is_v5) {
    int mw = static_cast<int>(std::lrintf(static_cast<float>(this->packet_.length) * 6.5f)) + 22;
    if (mw < 40) mw = 40;
    if (mw > 110) mw = 110;
    this->max_win_ = mw;
    this->hold_frames_ = static_cast<int>(this->packet_.hold_frames);
    this->retrigger_margin_ = 0.40f;
  } else {
    int mw = static_cast<int>(std::lrintf(static_cast<float>(this->packet_.length) * 6.5f)) + 25;
    if (mw < 45) mw = 45;
    if (mw > 115) mw = 115;
    this->max_win_ = mw;
    this->hold_frames_ = 0;
    this->retrigger_margin_ = 0.08f;
  }
  this->loaded_ = true;
  this->reset();
  return true;
}

void EspV4Decoder::reset() {
  for (int i = 0; i < kMaxPhraseChars; ++i) {
    this->dp_val_[i] = -1e9f;
    this->dp_start_[i] = 0;
    this->dp_best_[i] = -1e9f;
    for (int k = 0; k < kV5RingSize; ++k) {
      this->v5_ring_[i][k] = -1e9f;
      this->v5_ring_st_[i][k] = 0;
    }
  }
  this->cooldown_ = 0;
  this->last_fire_score_ = -1e9f;
  this->holding_ = false;
  this->hold_left_ = 0;
  this->peak_t_ = 0;
  this->peak_start_ = 0;
  this->peak_score_ = -1e9f;
  this->peak_fg_ema_ = 0.0f;
  this->fg_ema_ = 0.0f;
  this->frame_t_ = 0;
  this->last_score_ = -10.0f;
}

bool EspV4Decoder::flush(DecodeEvent *out_event) {
  if (!this->holding_) return false;
  if (out_event != nullptr) {
    out_event->end_frame = this->peak_t_;
    out_event->start_frame = this->peak_start_;
    out_event->score = this->peak_score_;
    out_event->fg_ema = this->peak_fg_ema_;
  }
  this->last_fire_score_ = this->peak_score_;
  this->cooldown_ = this->refractory_;
  this->holding_ = false;
  return true;
}

bool EspV4Decoder::step(const int8_t h_lat_s8[kMaxLatDim], float fg_logit, DecodeEvent *out_event) {
  if (!this->loaded_) return false;

  const int L = static_cast<int>(this->packet_.length);
  const int D = static_cast<int>(this->packet_.lat_dim);
  const float *sal = this->packet_.sal;
  static constexpr float kInvQ2 = 1.0f / (127.0f * 127.0f);

  float null_sub = 0.0f;
  if (this->packet_.is_v5 && this->packet_.null_weight > 0.0f) {
    null_sub = this->packet_.null_weight * (static_cast<float>(dot_s8_16x(h_lat_s8, this->packet_.null_s8, D)) * kInvQ2);
  }

  float *sim = this->sim_;
  for (int l = 0; l < L; ++l) {
    const int8_t *q_row = this->packet_.q_s8 + static_cast<size_t>(l) * D;
    sim[l] = static_cast<float>(dot_s8_16x(h_lat_s8, q_row, D)) * kInvQ2 - null_sub;
  }

  const int32_t t = this->frame_t_++;
  this->fg_ema_ = 0.92f * this->fg_ema_ + 0.08f * fg_logit;
  const float e = this->fg_ema_;
  const float fg_logsig = (e >= 0.0f) ? -std::log1p(std::exp(-e)) : (e - std::log1p(std::exp(e)));
  const float fg_pen = this->fg_weight_ * fg_logsig;

  float end_sc = -1e9f;
  int32_t end_st = 0;

  if (this->packet_.is_v5) {
    // HKWPv5 Streaming Gap-Viterbi (gap_frames=14 -> kV5RingSize=15, matches hark/v5_esp_model.py & v5_runtime.py!)
    const int pos = static_cast<int>(t % kV5RingSize);
    this->v5_ring_[0][pos] = sal[0] * sim[0];
    this->v5_ring_st_[0][pos] = t;

    for (int l = 1; l < L; ++l) {
      const float sl = sim[l];
      const float wl = sal[l];
      float bv = -1e9f;
      int32_t bs = t;
      for (int k = 0; k < kV5RingSize; ++k) {
        const float v = this->v5_ring_[l - 1][k];
        if (v > bv) {
          bv = v;
          bs = this->v5_ring_st_[l - 1][k];
        }
      }
      float best_val = (bv > -5e8f) ? (bv + wl * sl) : -1e9f;
      int32_t best_st = bs;

      if (l >= 2) {
        float bv2 = -1e9f;
        int32_t bs2 = t;
        for (int k = 0; k < kV5RingSize; ++k) {
          const float v = this->v5_ring_[l - 2][k];
          if (v > bv2) {
            bv2 = v;
            bs2 = this->v5_ring_st_[l - 2][k];
          }
        }
        if (bv2 > -5e8f) {
          const float cand2 = bv2 + wl * sl - sal[l - 1] * this->skip_penalty_;
          if (cand2 > best_val) {
            best_val = cand2;
            best_st = bs2;
          }
        }
      } else if (l == 1) {
        const float cand1 = wl * sl - sal[0] * this->skip_penalty_;
        if (cand1 > best_val) {
          best_val = cand1;
          best_st = t;
        }
      }
      this->v5_ring_[l][pos] = best_val;
      this->v5_ring_st_[l][pos] = best_st;
    }

    end_sc = this->v5_ring_[L - 1][pos];
    end_st = this->v5_ring_st_[L - 1][pos];
    if (L >= 3) {
      const float alt = this->v5_ring_[L - 2][pos] - sal[L - 1] * this->skip_penalty_;
      if (alt > end_sc) {
        end_sc = alt;
        end_st = this->v5_ring_st_[L - 2][pos];
      }
    }
  } else {
    float *nval = this->nval_;
    int32_t *nstart = this->nstart_;
    float *nbest = this->nbest_;

    // Entry at l = 0 (HKWPv4 legacy DP)
    const float s0 = sim[0];
    const float w0 = sal[0];
    const float fresh0 = w0 * s0;
    if (this->dp_val_[0] > -5e8f && (t - this->dp_start_[0]) <= this->max_win_) {
      const float nb0 = (s0 > this->dp_best_[0]) ? s0 : this->dp_best_[0];
      if (w0 * nb0 >= fresh0) {
        nval[0] = w0 * nb0;
        nstart[0] = this->dp_start_[0];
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

    // Monotonic DP across characters 1..L-1
    for (int l = 1; l < L; ++l) {
      const float sl = sim[l];
      const float wl = sal[l];
      float bv = -1e9f;
      int32_t bs = t;
      float bb = sl;

      if (this->dp_val_[l] > -5e8f && (t - this->dp_start_[l]) <= this->max_win_) {
        float cv, cb;
        if (sl > this->dp_best_[l]) {
          cv = this->dp_val_[l] + wl * (sl - this->dp_best_[l]);
          cb = sl;
        } else {
          cv = this->dp_val_[l];
          cb = this->dp_best_[l];
        }
        if (cv > bv) {
          bv = cv;
          bs = this->dp_start_[l];
          bb = cb;
        }
      }

      if (this->dp_val_[l - 1] > -5e8f && (t - this->dp_start_[l - 1]) <= this->max_win_) {
        const float cv = this->dp_val_[l - 1] + wl * sl;
        if (cv > bv) {
          bv = cv;
          bs = this->dp_start_[l - 1];
          bb = sl;
        }
      }

      if (l >= 2 && this->dp_val_[l - 2] > -5e8f && (t - this->dp_start_[l - 2]) <= this->max_win_) {
        const float cv = this->dp_val_[l - 2] + wl * sl - sal[l - 1] * this->skip_penalty_;
        if (cv > bv) {
          bv = cv;
          bs = this->dp_start_[l - 2];
          bb = sl;
        }
      }

      if (l == 1) {
        const float cv = wl * sl - sal[0] * this->skip_penalty_;
        if (cv > bv) {
          bv = cv;
          bs = t;
          bb = sl;
        }
      }

      nval[l] = bv;
      nstart[l] = bs;
      nbest[l] = bb;
    }

    for (int l = 0; l < L; ++l) {
      this->dp_val_[l] = nval[l];
      this->dp_start_[l] = nstart[l];
      this->dp_best_[l] = nbest[l];
    }

    end_sc = nval[L - 1];
    end_st = nstart[L - 1];
    if (L >= 3) {
      const float alt = nval[L - 2] - sal[L - 1] * this->skip_penalty_;
      if (alt > end_sc) {
        end_sc = alt;
        end_st = nstart[L - 2];
      }
    }
  }

  const int min_dur = (L / 2) > 4 ? (L / 2) : 4;
  float sc = -1e9f;
  if (end_sc > -5e8f && (t - end_st) >= min_dur) {
    const float raw_sc = end_sc + fg_pen;
    sc = this->packet_.is_v5 ? ((raw_sc - this->packet_.cal_offset) / this->packet_.cal_scale) : raw_sc;
  }
  this->last_score_ = (sc > -5e8f) ? sc : -10.0f;

  // HKWPv4 legacy immediate firing (no Peak-Hold)
  if (!this->packet_.is_v5) {
    if (this->cooldown_ > 0) {
      --this->cooldown_;
      return false;
    }
    if (sc >= this->threshold_) {
      if (out_event != nullptr) {
        out_event->end_frame = t;
        out_event->start_frame = end_st;
        out_event->score = sc;
        out_event->fg_ema = this->fg_ema_;
      }
      this->cooldown_ = this->refractory_;
      return true;
    }
    return false;
  }

  // HKWPv5 Peak-Hold (hold_frames=4 -> 80 ms) + Stronger-Peak Re-Trigger (matches hark/v5_runtime.py!)
  if (this->holding_) {
    if (sc > this->peak_score_) {
      this->peak_score_ = sc;
      this->peak_t_ = t;
      this->peak_start_ = end_st;
      this->peak_fg_ema_ = this->fg_ema_;
      this->hold_left_ = this->hold_frames_;
    } else {
      --this->hold_left_;
    }
    if (this->hold_left_ <= 0) {
      if (out_event != nullptr) {
        out_event->end_frame = this->peak_t_;
        out_event->start_frame = this->peak_start_;
        out_event->score = this->peak_score_;
        out_event->fg_ema = this->peak_fg_ema_;
      }
      this->last_fire_score_ = this->peak_score_;
      this->cooldown_ = this->refractory_;
      this->holding_ = false;
      return true;
    }
    return false;
  }

  if (this->cooldown_ > 0) {
    --this->cooldown_;
    if (sc >= this->threshold_ && sc >= this->last_fire_score_ + this->retrigger_margin_) {
      if (this->hold_frames_ <= 0) {
        if (out_event != nullptr) {
          out_event->end_frame = t;
          out_event->start_frame = end_st;
          out_event->score = sc;
          out_event->fg_ema = this->fg_ema_;
        }
        this->last_fire_score_ = sc;
        this->cooldown_ = this->refractory_;
        return true;
      }
      this->holding_ = true;
      this->hold_left_ = this->hold_frames_;
      this->peak_score_ = sc;
      this->peak_t_ = t;
      this->peak_start_ = end_st;
      this->peak_fg_ema_ = this->fg_ema_;
    }
    return false;
  }

  if (sc >= this->threshold_) {
    if (this->hold_frames_ <= 0) {
      if (out_event != nullptr) {
        out_event->end_frame = t;
        out_event->start_frame = end_st;
        out_event->score = sc;
        out_event->fg_ema = this->fg_ema_;
      }
      this->last_fire_score_ = sc;
      this->cooldown_ = this->refractory_;
      return true;
    }
    this->holding_ = true;
    this->hold_left_ = this->hold_frames_;
    this->peak_score_ = sc;
    this->peak_t_ = t;
    this->peak_start_ = end_st;
    this->peak_fg_ema_ = this->fg_ema_;
  }
  return false;
}

}  // namespace hark_v4
