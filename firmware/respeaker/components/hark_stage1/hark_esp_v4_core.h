#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hark_v4 {

static constexpr int kSampleRate = 16000;
static constexpr int kWinLength = 400;
static constexpr int kHopLength = 320;
static constexpr int kFftSize = 512;
static constexpr int kFftBins = kFftSize / 2 + 1;  // 257
static constexpr int kMelBins = 48;
static constexpr int kMaxHidden = 256;
static constexpr int kMaxLatDim = 128;
static constexpr int kMaxBlocks = 16;
static constexpr int kMaxKernel = 5;
static constexpr int kMaxPhraseChars = 64;
static constexpr int kDefaultRefractoryFrames = 40;
static constexpr int kV5RingSize = 15;  // gap_frames = 14 (280 ms per char transition) + current frame

// Signed INT8 dot product of two vectors of length `len` (must be a positive multiple of 16).
// `a_aligned16` must be 16-byte aligned; `b_any` may have any alignment.
int32_t dot_s8_16x(const int8_t *a_aligned16, const int8_t *b_any, int len_mul16);

// Boot-time sanity test verifying `dot_s8_16x` against scalar reference across alignments 0..15.
bool self_test_dot_s8();

// ============================================================================
// 1. CausalLogMelNorm48 Frontend (16 kHz, 400-sample Hann, 320-sample hop @ 50 Hz)
// ============================================================================
class CausalLogMelNorm48 {
 public:
  CausalLogMelNorm48();

  void reset();
  void set_agc_state(float rms_ema) {
    this->agc_initialized_ = true;
    this->rms_ema_ = rms_ema;
  }
  float agc_state() const { return this->rms_ema_; }

  // Compute one 48-bin normalized log-mel feature vector from 400 float32 samples in [-1, 1].
  // Updates internal 1-pole causal RMS-AGC state.
  void compute_frame(const float win400[kWinLength], float out_feat[kMelBins]);

  // Streaming helper: push `num_samples` of 16 kHz PCM16 audio into internal 400-sample sliding
  // buffer; for every 320-sample hop once >= 400 samples are available, invokes
  // `on_frame(const float feat[48])`. Returns number of frames emitted.
  template <typename FrameFn>
  int push_pcm16(const int16_t *pcm, size_t num_samples, FrameFn &&on_frame) {
    int emitted = 0;
    size_t idx = 0;
    while (idx < num_samples) {
      int needed = kWinLength - this->pcm_fill_;
      size_t avail = num_samples - idx;
      size_t take = avail < static_cast<size_t>(needed) ? avail : static_cast<size_t>(needed);
      for (size_t i = 0; i < take; ++i) {
        this->pcm_win_[this->pcm_fill_ + static_cast<int>(i)] =
            static_cast<float>(pcm[idx + i]) * (1.0f / 32768.0f);
      }
      this->pcm_fill_ += static_cast<int>(take);
      idx += take;

      if (this->pcm_fill_ == kWinLength) {
        float feat[kMelBins];
        this->compute_frame(this->pcm_win_, feat);
        on_frame(feat);
        ++emitted;
        // Shift left by hop (320), preserving overlap (80 samples)
        std::memmove(this->pcm_win_, this->pcm_win_ + kHopLength,
                     static_cast<size_t>(kWinLength - kHopLength) * sizeof(float));
        this->pcm_fill_ = kWinLength - kHopLength;
      }
    }
    return emitted;
  }

 private:
  void init_tables_();
  void rfft512_power_(const float in400[kWinLength], float power257[kFftBins]);

  // Sparse triangular mel filterbank (cuts 257*48 MACs down to ~500 MACs!)
  struct MelBand {
    uint16_t start_bin;
    uint16_t count;
    uint16_t weight_offset;
  };

  float window_[kWinLength];
  float twiddle_re_[kFftSize / 2];
  float twiddle_im_[kFftSize / 2];
  uint16_t bitrev_[kFftSize];
  MelBand mel_bands_[kMelBins];
  float mel_weights_[1024];  // ~520 non-zero entries across 48 triangular bands

  // Keep FFT & frame scratch buffers off the FreeRTOS task stack (~6.6 KB saved from stack!)
  float fft_re_[kFftSize];
  float fft_im_[kFftSize];
  float windowed_[kWinLength];
  float power_[kFftBins];

  float pcm_win_[kWinLength];
  int pcm_fill_{0};
  float rms_ema_{0.01f};
  bool agc_initialized_{false};
};

// ============================================================================
// 2. Zero-Copy HKEV4I8 Model View & Folded INT8 Streaming Encoder
// ============================================================================
struct LayerView {
  uint16_t d0{0};
  uint16_t d1{0};
  uint16_t d2{0};
  uint16_t groups{0};
  uint16_t dilation{0};
  uint16_t kernel_size{0};
  const int8_t *weight_s8{nullptr};
  const float *scales_f32{nullptr};
  const float *bias_f32{nullptr};
};

struct ModelView {
  uint16_t version{0};
  uint16_t bins{0};
  uint16_t hidden{0};
  uint16_t lat_dim{0};
  uint16_t num_layers{0};
  uint16_t num_blocks{0};
  float fg_veto_scale{0.35f};
  bool is_v5{false};
  float null_weight{0.0f};
  const int8_t *null_s8{nullptr};

  LayerView stem;
  LayerView dw[kMaxBlocks];
  LayerView pw[kMaxBlocks];
  LayerView lat_head;
  LayerView fg_head;

  bool parse(const uint8_t *blob, size_t size);
};

// Streaming state for HarkEspV4Encoder (~31 KB total, allocates ringbuffers dynamically once).
class HarkEspV4Encoder {
 public:
  HarkEspV4Encoder() = default;
  ~HarkEspV4Encoder();
  HarkEspV4Encoder(const HarkEspV4Encoder &) = delete;
  HarkEspV4Encoder &operator=(const HarkEspV4Encoder &) = delete;

  // Bind a parsed ModelView (blob must outlive encoder) and allocate internal SRAM state.
  // Optional custom allocator lets ESP32 place ringbuffers explicitly in internal SRAM.
  using AllocFn = void *(*)(size_t bytes);
  using FreeFn = void (*)(void *ptr);

  bool init(const uint8_t *model_blob, size_t model_size, AllocFn alloc_fn = nullptr, FreeFn free_fn = nullptr);
  void reset();
  bool is_ready() const { return this->ready_; }

  const ModelView &model() const { return this->model_; }
  size_t state_bytes() const { return this->state_bytes_; }

  // Run one 50 Hz causal frame: 48 normalized mel bins -> 128-d L2-normalized INT8 embedding + fg_logit.
  void step_frame(const float feat48[kMelBins], int8_t out_h_lat_s8[kMaxLatDim], float *out_fg_logit);

 private:
  void release_();

  ModelView model_;
  bool ready_{false};
  AllocFn alloc_fn_{nullptr};
  FreeFn free_fn_{nullptr};

  // Stem history: 4 frames x 48 bins (stored time-major ringbuffer)
  float stem_hist_[4][kMelBins];
  int stem_pos_{0};

  // Per-block causal ringbuffer stored as per-slot symmetric INT8 + 1 float scale (~27.9 KB total!)
  int8_t *rb_data_{nullptr};
  float *rb_scales_{nullptr};
  size_t rb_total_slots_{0};
  size_t state_bytes_{0};

  uint16_t blk_ctx_[kMaxBlocks]{};
  uint16_t blk_offset_[kMaxBlocks]{};
  uint16_t blk_pos_[kMaxBlocks]{};

  // Pre-dequantized DW weights (10 * 208 * 5 floats = 41.6 KB? No — compute on the fly from s8 * scale!
  // Only 1,040 MACs/block, keeping SRAM ultra-small at ~31 KB!)
  alignas(16) int8_t q_scratch_[kMaxHidden * kMaxKernel];  // >= 240 and >= 208, 16-byte aligned
  alignas(16) float h_buf_[kMaxHidden];
  alignas(16) float y_buf_[kMaxHidden];
  alignas(16) float lat_buf_[kMaxLatDim];
};

// ============================================================================
// 3. HKWPv4 & HKWPv5 Zero-Shot Packet Parser & Monotonic Character-Embedding Decoder
// ============================================================================
struct Hkwp4Packet {
  bool is_v5{false};
  uint16_t version{0};
  uint16_t length{0};       // L characters
  uint16_t lat_dim{0};      // 128
  uint16_t hold_frames{0};  // 0 for HKWPv4; default 4 (80 ms Peak-Hold) for HKWPv5
  float fg_veto_scale{0.35f};
  float null_weight{0.0f};
  float cal_offset{0.0f};
  float cal_scale{1.0f};
  alignas(16) int8_t null_s8[kMaxLatDim]{};
  float sal[kMaxPhraseChars]{};
  alignas(16) int8_t q_s8[kMaxPhraseChars * kMaxLatDim]{};

  static bool validate(const uint8_t *data, size_t size, uint16_t *out_length = nullptr);
  bool parse(const uint8_t *data, size_t size);
};

struct DecodeEvent {
  int32_t end_frame{0};
  int32_t start_frame{0};
  float score{0.0f};
  float fg_ema{0.0f};
};

class EspV4Decoder {
 public:
  EspV4Decoder() = default;

  bool load_packet(const uint8_t *pkt_data, size_t pkt_size, float threshold = 0.36f,
                   int refractory_frames = kDefaultRefractoryFrames, float skip_penalty = 0.25f);
  void set_threshold(float threshold) { this->threshold_ = threshold; }
  float threshold() const { return this->threshold_; }
  void set_hold_frames(int hold_frames) {
    this->hold_frames_ = hold_frames < 0 ? 0 : hold_frames;
    if (this->hold_frames_ == 0 && this->holding_) {
      this->hold_left_ = 0;
    }
  }
  int hold_frames() const { return this->hold_frames_; }
  int packet_hold_frames() const { return static_cast<int>(this->packet_.hold_frames); }
  void set_fg_veto_scale(float scale) { this->fg_weight_ = scale; }
  bool is_loaded() const { return this->loaded_; }
  bool is_v5() const { return this->packet_.is_v5; }
  int phrase_length() const { return static_cast<int>(this->packet_.length); }

  void reset();

  // Feed one 50 Hz frame (16-byte aligned h_lat_s8[128] + fg_logit).
  // Returns true if Stage 1 triggered on this frame (fills `out_event`).
  bool step(const int8_t h_lat_s8[kMaxLatDim], float fg_logit, DecodeEvent *out_event = nullptr);

  // Flush any pending Peak-Hold event at end-of-stream (for offline/unit parity).
  bool flush(DecodeEvent *out_event = nullptr);

  float last_score() const { return this->last_score_; }
  float last_fg_ema() const { return this->fg_ema_; }
  int32_t frame_index() const { return this->frame_t_; }

 private:
  Hkwp4Packet packet_;
  bool loaded_{false};
  float threshold_{0.36f};
  float fg_weight_{0.35f};
  int max_win_{60};
  int refractory_{kDefaultRefractoryFrames};
  float skip_penalty_{0.25f};
  int hold_frames_{0};
  float retrigger_margin_{0.40f};

  float dp_val_[kMaxPhraseChars]{};
  int32_t dp_start_[kMaxPhraseChars]{};
  float dp_best_[kMaxPhraseChars]{};
  // HKWPv5 Streaming Gap-Viterbi ring buffer (eliminates stale dp_start[0] expiry during context/music)
  float v5_ring_[kMaxPhraseChars][kV5RingSize]{};
  int32_t v5_ring_st_[kMaxPhraseChars][kV5RingSize]{};
  // Scratch arrays kept off the task stack (~1 KB saved)
  float sim_[kMaxPhraseChars]{};
  float nval_[kMaxPhraseChars]{};
  int32_t nstart_[kMaxPhraseChars]{};
  float nbest_[kMaxPhraseChars]{};
  int cooldown_{0};
  float last_fire_score_{-1e9f};
  bool holding_{false};
  int hold_left_{0};
  int32_t peak_t_{0};
  int32_t peak_start_{0};
  float peak_score_{-1e9f};
  float peak_fg_ema_{0.0f};
  float fg_ema_{0.0f};
  int32_t frame_t_{0};
  float last_score_{-10.0f};
};

}  // namespace hark_v4
