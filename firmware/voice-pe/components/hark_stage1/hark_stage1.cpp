#include "hark_stage1.h"

#ifdef USE_ESP32

#include "esphome/components/audio/audio_transfer_buffer.h"
#include "esphome/core/application.h"
#include "esphome/core/hal.h"
#include "esphome/core/helpers.h"
#include "esphome/core/log.h"

#include <esp_heap_caps.h>
#include <esp_timer.h>

#include <algorithm>
#include <cstring>
#include <new>

namespace esphome::hark_stage1 {

static const char *const TAG = "hark_stage1";

static constexpr uint32_t TASK_STACK_BYTES = 8192;
static constexpr UBaseType_t TASK_PRIORITY = 2;
static constexpr size_t DETECTION_QUEUE_LEN = 4;
static constexpr size_t INPUT_RING_BUFFER_MS = 320;  // 320 ms @ 16 kHz = 10.2 KB

enum EventBits : uint32_t {
  BIT_CMD_STOP = (1u << 0),
  BIT_CMD_RESET_RB = (1u << 1),
  BIT_TASK_RUNNING = (1u << 2),
  BIT_TASK_STOPPED = (1u << 3),
  BIT_ERR_INIT = (1u << 4),
};

namespace {

void *alloc_internal_sram(size_t bytes) {
  void *p = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (p == nullptr) {
    p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  }
  return p;
}

void free_esp_mem(void *ptr) {
  if (ptr != nullptr) {
    heap_caps_free(ptr);
  }
}

bool decode_base64(const std::string &in, std::vector<uint8_t> &out) {
  static constexpr int8_t kDec[128] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63,
      52, 53, 54, 55, 56, 57, 58, 59, 60, 61, -1, -1, -1, -2, -1, -1,
      -1,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
      15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, -1,
      -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
      41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1,
  };
  out.clear();
  out.reserve((in.size() * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    if (c >= 128) return false;
    int8_t d = kDec[c];
    if (d == -2) break;  // '=' padding
    if (d < 0) return false;
    val = (val << 6) | static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
      valb -= 8;
    }
  }
  return !out.empty();
}

}  // namespace

void HarkStage1::dump_config() {
  const bool is_v5 = (this->encoder_ != nullptr && this->encoder_->is_ready() && this->encoder_->model().is_v5);
  ESP_LOGCONFIG(TAG, "Hark-%s On-Device Stage 1:", is_v5 ? "v5" : "v4");
  ESP_LOGCONFIG(TAG, "  Model blob size: %u bytes (%s)",
                (unsigned) this->model_size_, is_v5 ? "HKEV5I8" : "HKEV4I8");
  ESP_LOGCONFIG(TAG, "  Active phrase: %s (%s, L=%d)",
                this->get_active_phrase().c_str(),
                (this->decoder_ != nullptr && this->decoder_->is_v5()) ? "HKWPv5" : "HKWPv4",
                this->decoder_ != nullptr ? this->decoder_->phrase_length() : 0);
  ESP_LOGCONFIG(TAG, "  Threshold: %.3f", this->threshold_.load(std::memory_order_relaxed));
  if (this->decoder_ != nullptr) {
    ESP_LOGCONFIG(TAG, "  Hold frames: %d (packet=%d, override=%d)",
                  this->decoder_->hold_frames(), this->decoder_->packet_hold_frames(), this->hold_frames_override_);
  }
  ESP_LOGCONFIG(TAG, "  Pre-roll buffer: %u ms (%u samples = %u B in PSRAM)",
                (unsigned) this->preroll_ms_, (unsigned) this->preroll_cap_samples_,
                (unsigned) (this->preroll_cap_samples_ * sizeof(int16_t)));
  ESP_LOGCONFIG(TAG, "  Inference task core: %d (stack=%u B)", this->task_core_, (unsigned) TASK_STACK_BYTES);
  ESP_LOGCONFIG(TAG, "  PIE INT8 SIMD self-test: %s", this->pie_self_test_ok_ ? "PASSED" : "FAILED");
  if (this->encoder_ != nullptr && this->encoder_->is_ready()) {
    ESP_LOGCONFIG(TAG, "  Encoder SRAM state: %u bytes (hidden=%u, blocks=%u, lat=%u, fg_veto=%.2f, null_w=%.3f)",
                  (unsigned) this->encoder_->state_bytes(),
                  (unsigned) this->encoder_->model().hidden,
                  (unsigned) this->encoder_->model().num_blocks,
                  (unsigned) this->encoder_->model().lat_dim,
                  this->encoder_->model().fg_veto_scale,
                  this->encoder_->model().null_weight);
  }
  ESP_LOGCONFIG(TAG, "  Frontend+Decoder PSRAM: %u + %u bytes",
                (unsigned) sizeof(hark_v4::CausalLogMelNorm48),
                (unsigned) sizeof(hark_v4::EspV4Decoder));
}

void HarkStage1::setup() {
  this->pie_self_test_ok_ = hark_v4::self_test_dot_s8();
  if (!this->pie_self_test_ok_) {
    ESP_LOGE(TAG, "PIE INT8 SIMD self-test FAILED!");
    this->mark_failed();
    return;
  }

  this->state_mutex_ = xSemaphoreCreateMutex();
  this->event_group_ = xEventGroupCreate();
  this->detection_queue_ = xQueueCreate(DETECTION_QUEUE_LEN, sizeof(DetectionMessage));
  if (this->state_mutex_ == nullptr || this->event_group_ == nullptr || this->detection_queue_ == nullptr) {
    ESP_LOGE(TAG, "Failed to create RTOS primitives");
    this->mark_failed();
    return;
  }

  // Allocate 2.0 s pre-roll ringbuffer in PSRAM (zero internal SRAM cost!)
  const uint16_t clamped_ms = std::max<uint16_t>(500, std::min<uint16_t>(2000, this->preroll_ms_));
  this->preroll_ms_ = clamped_ms;
  this->preroll_cap_samples_ = static_cast<size_t>(clamped_ms) * (hark_v4::kSampleRate / 1000);
  this->preroll_buf_ = static_cast<int16_t *>(
      heap_caps_calloc(this->preroll_cap_samples_, sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (this->preroll_buf_ == nullptr) {
    this->preroll_buf_ = static_cast<int16_t *>(calloc(this->preroll_cap_samples_, sizeof(int16_t)));
  }
  if (this->preroll_buf_ == nullptr) {
    ESP_LOGE(TAG, "Failed to allocate pre-roll buffer (%u samples)", (unsigned) this->preroll_cap_samples_);
    this->mark_failed();
    return;
  }

  // Place frontend (~15 KB) and decoder (~10 KB) in PSRAM to preserve internal SRAM headroom;
  // keep hot encoder ringbuffers (~28.7 KB) in internal SRAM for maximum PIE SIMD throughput.
  auto alloc_psram = [](size_t n) -> void * {
    void *p = heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (p == nullptr) p = heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT);
    return p;
  };
  void *fe_mem = alloc_psram(sizeof(hark_v4::CausalLogMelNorm48));
  void *dec_mem = alloc_psram(sizeof(hark_v4::EspV4Decoder));
  if (fe_mem == nullptr || dec_mem == nullptr) {
    ESP_LOGE(TAG, "Failed to allocate frontend/decoder memory");
    this->mark_failed();
    return;
  }
  this->frontend_ = new (fe_mem) hark_v4::CausalLogMelNorm48();
  this->decoder_ = new (dec_mem) hark_v4::EspV4Decoder();
  this->encoder_ = std::make_unique<hark_v4::HarkEspV4Encoder>();

  if (this->model_data_ == nullptr || this->model_size_ == 0 ||
      !this->encoder_->init(this->model_data_, this->model_size_, alloc_internal_sram, free_esp_mem)) {
    ESP_LOGE(TAG, "Failed to initialize HarkEspV4Encoder (model_size=%u)", (unsigned) this->model_size_);
    this->mark_failed();
    return;
  }

  if (this->default_pkt_data_ != nullptr && this->default_pkt_size_ > 0) {
    if (this->decoder_->load_packet(this->default_pkt_data_, this->default_pkt_size_,
                                    this->threshold_.load(std::memory_order_relaxed))) {
      if (this->hold_frames_override_ >= 0) {
        this->decoder_->set_hold_frames(this->hold_frames_override_);
      }
      this->active_phrase_ = this->default_phrase_;
    } else {
      ESP_LOGW(TAG, "Failed to parse embedded default HKWPv4 packet");
    }
  }

  // Subscribe to microphone audio chunks (producer callback)
  this->mic_source_->add_data_callback([this](const microphone::AudioCapture &capture) {
    if (this->state_ != State::RUNNING && this->state_ != State::STARTING) {
      return;
    }
    std::shared_ptr<ring_buffer::RingBuffer> rb = this->mic_ring_buffer_.lock();
    if (rb != nullptr && !capture.data.empty()) {
      if (rb->write_without_replacement(capture.data.data(), capture.data.size(), 0, false) == 0) {
        xEventGroupSetBits(this->event_group_, BIT_CMD_RESET_RB);
      }
    }
  });

#ifdef USE_OTA_STATE_LISTENER
  ota::get_global_ota_callback()->add_global_state_listener(this);
#endif

  if (this->auto_start_) {
    this->start();
  }
}

#ifdef USE_OTA_STATE_LISTENER
void HarkStage1::on_ota_global_state(ota::OTAState state, float progress, uint8_t error, ota::OTAComponent *comp) {
  if (state == ota::OTA_STARTED) {
    ESP_LOGI(TAG, "OTA started, stopping Hark Stage 1 task");
    this->stop();
  }
}
#endif

void HarkStage1::set_threshold(float threshold) {
  // Support both legacy HKWPv4 raw thresholds (0.10..0.95) and calibrated HKWPv5 Z-thresholds (-2.0..5.0)
  const float clamped = std::max(-2.0f, std::min(5.0f, threshold));
  this->threshold_.store(clamped, std::memory_order_relaxed);
  if (this->state_mutex_ != nullptr && xSemaphoreTake(this->state_mutex_, pdMS_TO_TICKS(50)) == pdTRUE) {
    this->pending_threshold_update_ = true;
    xSemaphoreGive(this->state_mutex_);
  }
}

std::string HarkStage1::get_active_phrase() {
  std::string out = this->default_phrase_;
  if (this->state_mutex_ != nullptr && xSemaphoreTake(this->state_mutex_, pdMS_TO_TICKS(20)) == pdTRUE) {
    out = this->active_phrase_;
    xSemaphoreGive(this->state_mutex_);
  }
  return out;
}

bool HarkStage1::load_packet_bytes(const std::string &phrase, const uint8_t *data, size_t size, float threshold) {
  uint16_t pkt_len = 0;
  if (!hark_v4::Hkwp4Packet::validate(data, size, &pkt_len)) {
    ESP_LOGW(TAG, "Rejected invalid HKWPv4/v5 packet for '%s' (%u bytes)", phrase.c_str(), (unsigned) size);
    return false;
  }
  if (threshold > -99.0f && threshold == threshold) {  // valid non-NaN explicit threshold (including 0.0 / negative Z!)
    this->threshold_.store(std::max(-2.0f, std::min(5.0f, threshold)), std::memory_order_relaxed);
  }
  if (xSemaphoreTake(this->state_mutex_, pdMS_TO_TICKS(100)) == pdTRUE) {
    this->pending_pkt_bytes_.assign(data, data + size);
    this->active_phrase_ = phrase;
    this->pending_pkt_reload_ = true;
    xSemaphoreGive(this->state_mutex_);
    const bool is_v5 = (size >= 8 && std::memcmp(data, "HKWPv5\0\0", 8) == 0);
    ESP_LOGI(TAG, "Queued live %s wake word '%s' (L=%u chars, %u bytes, thr=%.3f)",
             is_v5 ? "HKWPv5" : "HKWPv4", phrase.c_str(), (unsigned) pkt_len, (unsigned) size,
             this->threshold_.load(std::memory_order_relaxed));
    return true;
  }
  return false;
}

bool HarkStage1::load_packet_base64(const std::string &phrase, const std::string &b64, float threshold) {
  std::vector<uint8_t> raw;
  if (!decode_base64(b64, raw)) {
    ESP_LOGW(TAG, "Base64 decode failed for HKWPv4 packet '%s'", phrase.c_str());
    return false;
  }
  return this->load_packet_bytes(phrase, raw.data(), raw.size(), threshold);
}

void HarkStage1::append_preroll_(const int16_t *samples, size_t count) {
  if (this->preroll_buf_ == nullptr || count == 0) return;
  if (xSemaphoreTake(this->state_mutex_, pdMS_TO_TICKS(10)) != pdTRUE) return;

  const size_t cap = this->preroll_cap_samples_;
  if (count >= cap) {
    std::memcpy(this->preroll_buf_, samples + (count - cap), cap * sizeof(int16_t));
    this->preroll_write_pos_ = 0;
    this->preroll_filled_ = cap;
  } else {
    size_t first = std::min(count, cap - this->preroll_write_pos_);
    std::memcpy(this->preroll_buf_ + this->preroll_write_pos_, samples, first * sizeof(int16_t));
    if (count > first) {
      std::memcpy(this->preroll_buf_, samples + first, (count - first) * sizeof(int16_t));
    }
    this->preroll_write_pos_ = (this->preroll_write_pos_ + count) % cap;
    this->preroll_filled_ = std::min(cap, this->preroll_filled_ + count);
  }
  xSemaphoreGive(this->state_mutex_);
}

size_t HarkStage1::copy_preroll_pcm(int16_t *dst, size_t max_samples) {
  if (dst == nullptr || max_samples == 0 || this->preroll_buf_ == nullptr || this->state_mutex_ == nullptr) {
    return 0;
  }
  if (xSemaphoreTake(this->state_mutex_, pdMS_TO_TICKS(50)) != pdTRUE) return 0;

  const size_t filled = this->preroll_filled_;
  const size_t cap = this->preroll_cap_samples_;
  const size_t take = std::min(filled, max_samples);
  if (take > 0) {
    // Start index of the most recent `take` samples inside circular buffer
    const size_t start = (this->preroll_write_pos_ + cap - take) % cap;
    const size_t first = std::min(take, cap - start);
    std::memcpy(dst, this->preroll_buf_ + start, first * sizeof(int16_t));
    if (take > first) {
      std::memcpy(dst + first, this->preroll_buf_, (take - first) * sizeof(int16_t));
    }
  }
  xSemaphoreGive(this->state_mutex_);
  return take;
}

size_t HarkStage1::copy_preroll_pcm(std::vector<int16_t> &out) {
  out.resize(this->preroll_cap_samples_);
  size_t n = this->copy_preroll_pcm(out.data(), out.size());
  out.resize(n);
  return n;
}

void HarkStage1::start() {
  this->pending_stop_ = false;
  if (this->state_ == State::STOPPED || this->state_ == State::STOPPING) {
    this->pending_start_ = true;
  }
}

void HarkStage1::stop() {
  this->pending_start_ = false;
  if (this->state_ == State::STARTING || this->state_ == State::RUNNING) {
    this->pending_stop_ = true;
    xEventGroupSetBits(this->event_group_, BIT_CMD_STOP);
  }
}

void HarkStage1::inference_task_entry_(void *params) {
  auto *self = static_cast<HarkStage1 *>(params);
  self->run_inference_loop_();
  self->task_handle_ = nullptr;
  xEventGroupSetBits(self->event_group_, BIT_TASK_STOPPED);
  vTaskDelete(nullptr);
}

void HarkStage1::run_inference_loop_() {
  const auto &stream_info = this->mic_source_->get_audio_stream_info();
  const size_t bytes_per_sample = stream_info.frames_to_bytes(1);
  const size_t rb_bytes =
      (stream_info.ms_to_bytes(INPUT_RING_BUFFER_MS) / bytes_per_sample) * bytes_per_sample;
  const size_t chunk_bytes = hark_v4::kHopLength * sizeof(int16_t);  // 640 B = 20 ms

  std::shared_ptr<ring_buffer::RingBuffer> rb = ring_buffer::RingBuffer::create(rb_bytes);
  if (rb == nullptr) {
    xEventGroupSetBits(this->event_group_, BIT_ERR_INIT);
    return;
  }
  auto audio_src = audio::RingBufferAudioSource::create(rb, chunk_bytes, static_cast<uint8_t>(bytes_per_sample));
  if (audio_src == nullptr) {
    xEventGroupSetBits(this->event_group_, BIT_ERR_INIT);
    return;
  }
  this->mic_ring_buffer_ = rb;

  this->frontend_->reset();
  this->encoder_->reset();
  this->decoder_->reset();

  if (xSemaphoreTake(this->state_mutex_, pdMS_TO_TICKS(50)) == pdTRUE) {
    this->preroll_write_pos_ = 0;
    this->preroll_filled_ = 0;
    xSemaphoreGive(this->state_mutex_);
  }

  this->mic_source_->start();
  xEventGroupSetBits(this->event_group_, BIT_TASK_RUNNING);

  float ema_tot_ms = 0.0f;
  float ema_fe_ms = 0.0f;
  float ema_enc_ms = 0.0f;
  float max_ms = 0.0f;
  float win_tot_sum = 0.0f;
  float win_fe_sum = 0.0f;
  float win_enc_sum = 0.0f;
  float win_min_ms = 1e9f;
  float win_max_ms = 0.0f;
  float win_peak_sc = -1e9f;
  uint32_t win_frames = 0;

  while ((xEventGroupGetBits(this->event_group_) & BIT_CMD_STOP) == 0) {
    // Apply any runtime wake-word packet or threshold updates safely on the inference thread
    if (xSemaphoreTake(this->state_mutex_, 0) == pdTRUE) {
      if (this->pending_pkt_reload_ && !this->pending_pkt_bytes_.empty()) {
        this->decoder_->load_packet(this->pending_pkt_bytes_.data(), this->pending_pkt_bytes_.size(),
                                    this->threshold_.load(std::memory_order_relaxed));
        if (this->hold_frames_override_ >= 0) {
          this->decoder_->set_hold_frames(this->hold_frames_override_);
        }
        this->pending_pkt_reload_ = false;
      }
      if (this->pending_threshold_update_) {
        this->decoder_->set_threshold(this->threshold_.load(std::memory_order_relaxed));
        this->pending_threshold_update_ = false;
      }
      xSemaphoreGive(this->state_mutex_);
    }

    if ((xEventGroupGetBits(this->event_group_) & BIT_CMD_RESET_RB) != 0) {
      audio_src->clear_buffered_data();
      xEventGroupClearBits(this->event_group_, BIT_CMD_RESET_RB);
    }

    audio_src->fill(pdMS_TO_TICKS(40));
    while (audio_src->available() >= sizeof(int16_t) &&
           (xEventGroupGetBits(this->event_group_) & BIT_CMD_STOP) == 0) {
      const size_t n_samples = audio_src->available() / sizeof(int16_t);
      const int16_t *pcm = reinterpret_cast<const int16_t *>(audio_src->data());

      this->append_preroll_(pcm, n_samples);

      int64_t enc_dec_us_acc = 0;
      const int64_t t_push0 = esp_timer_get_time();
      const int emitted = this->frontend_->push_pcm16(pcm, n_samples, [&](const float feat[hark_v4::kMelBins]) {
        const int64_t t0 = esp_timer_get_time();
        alignas(16) int8_t h_s8[hark_v4::kMaxLatDim];
        float fg_logit = 0.0f;
        this->encoder_->step_frame(feat, h_s8, &fg_logit);

        hark_v4::DecodeEvent ev;
        const bool triggered = this->decoder_->step(h_s8, fg_logit, &ev);
        const int64_t dt_us = esp_timer_get_time() - t0;
        enc_dec_us_acc += dt_us;

        const float sc = this->decoder_->last_score();
        if (sc > win_peak_sc) win_peak_sc = sc;
        this->last_score_.store(sc, std::memory_order_relaxed);
        this->last_fg_ema_.store(this->decoder_->last_fg_ema(), std::memory_order_relaxed);
        this->frame_count_.fetch_add(1, std::memory_order_relaxed);

        if (triggered) {
          this->detection_count_.fetch_add(1, std::memory_order_relaxed);
          DetectionMessage msg{ev.score, ev.fg_ema, ev.end_frame, ev.start_frame};
          xQueueSend(this->detection_queue_, &msg, 0);
          App.wake_loop_threadsafe();
        }
      });

      if (emitted > 0) {
        const int64_t total_us = esp_timer_get_time() - t_push0;
        const int64_t fe_us = (total_us > enc_dec_us_acc) ? (total_us - enc_dec_us_acc) : 0;
        const float inv_n = 0.001f / static_cast<float>(emitted);
        const float tot_ms = static_cast<float>(total_us) * inv_n;
        const float fe_ms = static_cast<float>(fe_us) * inv_n;
        const float enc_ms = static_cast<float>(enc_dec_us_acc) * inv_n;

        ema_tot_ms = (ema_tot_ms <= 0.0f) ? tot_ms : (0.95f * ema_tot_ms + 0.05f * tot_ms);
        ema_fe_ms = (ema_fe_ms <= 0.0f) ? fe_ms : (0.95f * ema_fe_ms + 0.05f * fe_ms);
        ema_enc_ms = (ema_enc_ms <= 0.0f) ? enc_ms : (0.95f * ema_enc_ms + 0.05f * enc_ms);
        if (tot_ms > max_ms) max_ms = tot_ms;

        this->avg_frame_ms_.store(ema_tot_ms, std::memory_order_relaxed);
        this->avg_fe_ms_.store(ema_fe_ms, std::memory_order_relaxed);
        this->avg_enc_ms_.store(ema_enc_ms, std::memory_order_relaxed);
        this->max_frame_ms_.store(max_ms, std::memory_order_relaxed);

        win_tot_sum += tot_ms * static_cast<float>(emitted);
        win_fe_sum += fe_ms * static_cast<float>(emitted);
        win_enc_sum += enc_ms * static_cast<float>(emitted);
        if (tot_ms < win_min_ms) win_min_ms = tot_ms;
        if (tot_ms > win_max_ms) win_max_ms = tot_ms;
        win_frames += static_cast<uint32_t>(emitted);

        if (win_frames >= 500u) {
          const float avg_t = win_tot_sum / static_cast<float>(win_frames);
          const float avg_f = win_fe_sum / static_cast<float>(win_frames);
          const float avg_e = win_enc_sum / static_cast<float>(win_frames);
          const float cpu_pct = (avg_t / 20.0f) * 100.0f;
          const size_t sram_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
          const size_t sram_min = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
          const size_t sram_blk = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
          const size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
          const UBaseType_t stack_hwm = uxTaskGetStackHighWaterMark(nullptr);
          ESP_LOGI(TAG,
                   "Perf[10s]: total=%.2fms (fe=%.2fms + enc+dec=%.2fms, min=%.2f, max=%.2f, core1=%.1f%%) "
                   "score_peak=%.2f fg=%.2f thr=%.2f trig=%u | SRAM=%uB (min=%uB, blk=%uB) PSRAM=%uB stack_free=%uB",
                   avg_t, avg_f, avg_e, win_min_ms, win_max_ms, cpu_pct,
                   win_peak_sc, this->decoder_->last_fg_ema(), this->threshold_.load(std::memory_order_relaxed),
                   (unsigned) this->detection_count_.load(std::memory_order_relaxed),
                   (unsigned) sram_free, (unsigned) sram_min, (unsigned) sram_blk,
                   (unsigned) psram_free, (unsigned) (stack_hwm * sizeof(StackType_t)));
          win_tot_sum = win_fe_sum = win_enc_sum = 0.0f;
          win_min_ms = 1e9f;
          win_max_ms = 0.0f;
          win_peak_sc = -1e9f;
          win_frames = 0;
        }
      }

      audio_src->consume(n_samples * sizeof(int16_t));
    }
  }

  this->mic_source_->stop();
  this->mic_ring_buffer_.reset();
}

void HarkStage1::loop() {
  const EventBits_t bits = xEventGroupGetBits(this->event_group_);

  if (bits & BIT_ERR_INIT) {
    ESP_LOGE(TAG, "Hark Stage 1 inference task failed to allocate audio buffers");
    xEventGroupClearBits(this->event_group_, BIT_ERR_INIT);
    this->state_ = State::STOPPED;
    this->pending_start_ = false;
  }

  if (this->state_ == State::STARTING && (bits & BIT_TASK_RUNNING)) {
    xEventGroupClearBits(this->event_group_, BIT_TASK_RUNNING);
    this->state_ = State::RUNNING;
    ESP_LOGI(TAG, "Hark Stage 1 listening locally for '%s' (thr=%.3f, 0%% Wi-Fi idle)",
             this->get_active_phrase().c_str(), this->threshold_.load(std::memory_order_relaxed));
  }

  if ((this->state_ == State::STOPPING || this->state_ == State::RUNNING || this->state_ == State::STARTING) &&
      (bits & BIT_TASK_STOPPED)) {
    xEventGroupClearBits(this->event_group_, BIT_TASK_STOPPED | BIT_CMD_STOP | BIT_TASK_RUNNING);
    this->state_ = State::STOPPED;
    ESP_LOGI(TAG, "Hark Stage 1 stopped");
  }

  if (this->pending_stop_ && (this->state_ == State::RUNNING || this->state_ == State::STARTING)) {
    this->pending_stop_ = false;
    this->state_ = State::STOPPING;
    xEventGroupSetBits(this->event_group_, BIT_CMD_STOP);
  }

  if (this->pending_start_ && this->state_ == State::STOPPED) {
    this->pending_start_ = false;
    xEventGroupClearBits(this->event_group_, BIT_CMD_STOP | BIT_TASK_RUNNING | BIT_TASK_STOPPED | BIT_ERR_INIT);
    this->state_ = State::STARTING;

    BaseType_t ok = pdFAIL;
    if (this->task_core_ == 0 || this->task_core_ == 1) {
      ok = xTaskCreatePinnedToCore(HarkStage1::inference_task_entry_, "hark_s1", TASK_STACK_BYTES, this, TASK_PRIORITY,
                                   &this->task_handle_, this->task_core_);
    } else {
      ok = xTaskCreate(HarkStage1::inference_task_entry_, "hark_s1", TASK_STACK_BYTES, this, TASK_PRIORITY,
                       &this->task_handle_);
    }
    if (ok != pdPASS) {
      ESP_LOGE(TAG, "Failed to create Hark Stage 1 task");
      this->state_ = State::STOPPED;
    }
  }

  // Drain any Stage-1 wake-word detections on the main ESPHome loop thread
  DetectionMessage msg{};
  while (xQueueReceive(this->detection_queue_, &msg, 0) == pdTRUE) {
    const std::string phrase = this->get_active_phrase();
    ESP_LOGI(TAG, "Hark Stage 1 trigger '%s': score=%.3f fg_ema=%.2f (avg=%.2f ms/frame)",
             phrase.c_str(), msg.score, msg.fg_ema, this->avg_frame_ms_.load(std::memory_order_relaxed));
    this->wake_word_detected_trigger_.trigger(phrase, msg.score);
  }
}

}  // namespace esphome::hark_stage1

#endif  // USE_ESP32
