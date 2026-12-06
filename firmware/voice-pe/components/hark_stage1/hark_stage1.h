#pragma once

#ifdef USE_ESP32

#include "hark_esp_v4_core.h"

#include "esphome/components/microphone/microphone_source.h"
#include "esphome/components/ring_buffer/ring_buffer.h"
#include "esphome/core/automation.h"
#include "esphome/core/component.h"
#include "esphome/core/defines.h"

#ifdef USE_OTA_STATE_LISTENER
#include "esphome/components/ota/ota_backend.h"
#endif

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <freertos/FreeRTOS.h>
#include <freertos/event_groups.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <freertos/task.h>

namespace esphome::hark_stage1 {

enum class State : uint8_t {
  STOPPED,
  STARTING,
  RUNNING,
  STOPPING,
};

struct DetectionMessage {
  float score;
  float fg_ema;
  int32_t end_frame;
  int32_t start_frame;
};

class HarkStage1 final : public Component
#ifdef USE_OTA_STATE_LISTENER
    ,
                         public ota::OTAGlobalStateListener
#endif
{
 public:
  void setup() override;
  void loop() override;
  void dump_config() override;
  float get_setup_priority() const override { return setup_priority::AFTER_CONNECTION; }

#ifdef USE_OTA_STATE_LISTENER
  void on_ota_global_state(ota::OTAState state, float progress, uint8_t error, ota::OTAComponent *comp) override;
#endif

  void set_microphone_source(microphone::MicrophoneSource *mic_source) { this->mic_source_ = mic_source; }
  void set_model_data(const uint8_t *data, size_t size) {
    this->model_data_ = data;
    this->model_size_ = size;
  }
  void set_default_packet(const std::string &phrase, const uint8_t *data, size_t size) {
    this->default_phrase_ = phrase;
    this->default_pkt_data_ = data;
    this->default_pkt_size_ = size;
  }
  void set_threshold(float threshold);
  void set_hold_frames_override(int hold_frames) { this->hold_frames_override_ = hold_frames; }
  void set_preroll_ms(uint16_t preroll_ms) { this->preroll_ms_ = preroll_ms; }
  void set_task_core(int core) { this->task_core_ = core; }
  void set_auto_start(bool auto_start) { this->auto_start_ = auto_start; }

  void start();
  void stop();
  bool is_running() const { return this->state_ != State::STOPPED; }

  // Dynamically load any 8-language HKWPv4 or HKWPv5 packet (~1.5–1.8 KB base64) at runtime over Wi-Fi!
  // Pass NAN (or <= -99.0f) for `threshold` to keep the current threshold unchanged.
  bool load_packet_bytes(const std::string &phrase, const uint8_t *data, size_t size, float threshold = -100.0f);
  bool load_packet_base64(const std::string &phrase, const std::string &b64, float threshold = -100.0f);

  // Zero-heap-allocation snapshot of the most recent pre-roll PCM16 samples directly into caller's PSRAM buffer!
  size_t get_preroll_capacity_samples() const { return this->preroll_cap_samples_; }
  size_t copy_preroll_pcm(int16_t *dst, size_t max_samples);
  size_t copy_preroll_pcm(std::vector<int16_t> &out);

  // Telemetry & diagnostics (lock-free atomic reads from main loop / HA sensors)
  float get_avg_frame_ms() const { return this->avg_frame_ms_.load(std::memory_order_relaxed); }
  float get_avg_fe_ms() const { return this->avg_fe_ms_.load(std::memory_order_relaxed); }
  float get_avg_enc_ms() const { return this->avg_enc_ms_.load(std::memory_order_relaxed); }
  float get_max_frame_ms() const { return this->max_frame_ms_.load(std::memory_order_relaxed); }
  float get_last_score() const { return this->last_score_.load(std::memory_order_relaxed); }
  float get_last_fg_ema() const { return this->last_fg_ema_.load(std::memory_order_relaxed); }
  float get_threshold() const { return this->threshold_.load(std::memory_order_relaxed); }
  uint32_t get_detection_count() const { return this->detection_count_.load(std::memory_order_relaxed); }
  uint32_t get_frame_count() const { return this->frame_count_.load(std::memory_order_relaxed); }
  bool get_pie_self_test_ok() const { return this->pie_self_test_ok_; }
  std::string get_active_phrase();

  Trigger<std::string, float> *get_wake_word_detected_trigger() { return &this->wake_word_detected_trigger_; }

 protected:
  static void inference_task_entry_(void *params);
  void run_inference_loop_();
  void append_preroll_(const int16_t *samples, size_t count);

  microphone::MicrophoneSource *mic_source_{nullptr};
  const uint8_t *model_data_{nullptr};
  size_t model_size_{0};
  const uint8_t *default_pkt_data_{nullptr};
  size_t default_pkt_size_{0};
  std::string default_phrase_{"Okay Haus"};

  uint16_t preroll_ms_{1750};
  int hold_frames_override_{-1};
  int task_core_{1};
  bool auto_start_{false};
  bool pie_self_test_ok_{false};

  State state_{State::STOPPED};
  bool pending_start_{false};
  bool pending_stop_{false};

  // Protected by state_mutex_
  SemaphoreHandle_t state_mutex_{nullptr};
  std::string active_phrase_{"Okay Haus"};
  std::vector<uint8_t> pending_pkt_bytes_;
  bool pending_pkt_reload_{false};
  bool pending_threshold_update_{false};

  // Pre-roll circular PCM16 buffer in PSRAM (up to 2.0 s = 64 KB)
  int16_t *preroll_buf_{nullptr};
  size_t preroll_cap_samples_{0};
  size_t preroll_write_pos_{0};
  size_t preroll_filled_{0};

  // Inference engine objects (frontend & decoder placed in PSRAM to save ~25 KB internal SRAM;
  // encoder ringbuffers stay in internal SRAM for maximum PIE SIMD throughput!)
  hark_v4::CausalLogMelNorm48 *frontend_{nullptr};
  std::unique_ptr<hark_v4::HarkEspV4Encoder> encoder_;
  hark_v4::EspV4Decoder *decoder_{nullptr};

  // Inter-task audio queue & synchronization
  std::weak_ptr<ring_buffer::RingBuffer> mic_ring_buffer_;
  EventGroupHandle_t event_group_{nullptr};
  QueueHandle_t detection_queue_{nullptr};
  TaskHandle_t task_handle_{nullptr};

  // Telemetry atomics
  std::atomic<float> threshold_{0.65f};
  std::atomic<float> avg_frame_ms_{0.0f};
  std::atomic<float> avg_fe_ms_{0.0f};
  std::atomic<float> avg_enc_ms_{0.0f};
  std::atomic<float> max_frame_ms_{0.0f};
  std::atomic<float> last_score_{-10.0f};
  std::atomic<float> last_fg_ema_{0.0f};
  std::atomic<uint32_t> detection_count_{0};
  std::atomic<uint32_t> frame_count_{0};

  Trigger<std::string, float> wake_word_detected_trigger_;
};

}  // namespace esphome::hark_stage1

#endif  // USE_ESP32
