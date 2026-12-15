/*
 * OSAI — ESP32-S3 USB Stereo Analog MEMS Capture + Directional Haptic Driver
 *
 * Hardware:
 *   - Left Analog MEMS Mic  -> GPIO 1 (ADC1_CHANNEL_0)
 *   - Right Analog MEMS Mic -> GPIO 2 (ADC1_CHANNEL_1)
 *   - Left Vibration Motor  -> GPIO 4 (via NPN transistor + 1k base resistor + flyback diode)
 *   - Right Vibration Motor -> GPIO 5 (via NPN transistor + 1k base resistor + flyback diode)
 *
 * Arduino IDE Board Settings (ESP32 Arduino Core 3.x):
 *   - Board: "ESP32S3 Dev Module"
 *   - USB CDC On Boot: "Enabled"   <-- REQUIRED for fast native USB Serial!
 *   - Upload Mode: "UART0 / Hardware CDC" (or "USB-OTG CDC")
 *
 * Serial Binary Packet Format (ESP32-S3 -> Laptop):
 *   [0xAA, 0x55, len_lo, len_hi, L0_lo, L0_hi, R0_lo, R0_hi, ...]
 *   where `len` = payload byte length (num_stereo_frames * 4).
 *
 * Serial Command Format (Laptop -> ESP32-S3):
 *   H:<left_pwm>,<right_pwm>,<duration_ms>\n
 *   Example: H:255,0,400\n  (buzz left motor at full power for 400 ms)
 */

#include <Arduino.h>
#include "esp_adc/adc_continuous.h"

// Pin definitions (ADC1 pins only)
static constexpr adc_channel_t LEFT_MIC_CH  = ADC_CHANNEL_0; // GPIO 1 on ESP32-S3
static constexpr adc_channel_t RIGHT_MIC_CH = ADC_CHANNEL_1; // GPIO 2 on ESP32-S3
static constexpr int LEFT_MOTOR_PIN  = 4;
static constexpr int RIGHT_MOTOR_PIN = 5;

// Sampling configuration: 16 kHz per channel -> 32 kHz total DMA scan rate
static constexpr uint32_t SAMPLE_RATE_PER_CH = 16000;
static constexpr uint32_t TOTAL_ADC_FREQ_HZ  = SAMPLE_RATE_PER_CH * 2;
static constexpr size_t   STEREO_FRAME_BATCH = 256; // 16 ms per USB packet (1024 payload bytes)
static constexpr size_t   ADC_DMA_READ_BYTES = STEREO_FRAME_BATCH * 2 * sizeof(adc_digi_output_data_t);

static adc_continuous_handle_t adc_handle = nullptr;

// Fast 1st-order DC-blocking filter state (removes ~1.65V analog mic bias)
static float dc_left  = 2048.0f;
static float dc_right = 2048.0f;
static constexpr float DC_ALPHA = 0.002f;
// Gain multiplier from 12-bit centered ADC (-2048..+2047) to int16 (-32768..+32767)
static constexpr float ADC_TO_INT16_GAIN = 14.0f;

// Haptic timer state
static unsigned long haptic_off_ms = 0;
static bool haptic_active = false;
static char cmd_buf[64];
static size_t cmd_len = 0;

// Outgoing packet buffer: 4-byte header + STEREO_FRAME_BATCH * 4 bytes
static uint8_t tx_packet[4 + STEREO_FRAME_BATCH * 4];
static int16_t* const tx_pcm = reinterpret_cast<int16_t*>(tx_packet + 4);
static uint8_t dma_buf[ADC_DMA_READ_BYTES];

static void stopHaptics() {
  analogWrite(LEFT_MOTOR_PIN, 0);
  analogWrite(RIGHT_MOTOR_PIN, 0);
  haptic_active = false;
}

static void triggerHaptics(int left_pwm, int right_pwm, int duration_ms) {
  left_pwm  = constrain(left_pwm, 0, 255);
  right_pwm = constrain(right_pwm, 0, 255);
  duration_ms = constrain(duration_ms, 50, 2000);

  analogWrite(LEFT_MOTOR_PIN, left_pwm);
  analogWrite(RIGHT_MOTOR_PIN, right_pwm);
  haptic_off_ms = millis() + static_cast<unsigned long>(duration_ms);
  haptic_active = (left_pwm > 0 || right_pwm > 0);
}

static void pollSerialCommands() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      if (cmd_len > 0) {
        cmd_buf[cmd_len] = '\0';
        int l_pwm = 0, r_pwm = 0, dur = 350;
        if (sscanf(cmd_buf, "H:%d,%d,%d", &l_pwm, &r_pwm, &dur) == 3) {
          triggerHaptics(l_pwm, r_pwm, dur);
        }
        cmd_len = 0;
      }
    } else if (cmd_len < sizeof(cmd_buf) - 1) {
      cmd_buf[cmd_len++] = c;
    }
  }

  if (haptic_active && static_cast<long>(millis() - haptic_off_ms) >= 0) {
    stopHaptics();
  }
}

static bool initContinuousADC() {
  adc_continuous_handle_cfg_t handle_cfg = {
    .max_store_buf_size = ADC_DMA_READ_BYTES * 8,
    .conv_frame_size    = ADC_DMA_READ_BYTES,
  };
  if (adc_continuous_new_handle(&handle_cfg, &adc_handle) != ESP_OK) {
    return false;
  }

  adc_digi_pattern_config_t patterns[2] = {};
  patterns[0].atten     = ADC_ATTEN_DB_12; // 0 .. ~3.1V input range
  patterns[0].channel   = LEFT_MIC_CH;
  patterns[0].unit      = ADC_UNIT_1;
  patterns[0].bit_width = ADC_BITWIDTH_12;

  patterns[1].atten     = ADC_ATTEN_DB_12;
  patterns[1].channel   = RIGHT_MIC_CH;
  patterns[1].unit      = ADC_UNIT_1;
  patterns[1].bit_width = ADC_BITWIDTH_12;

  adc_continuous_config_t dig_cfg = {
    .pattern_num    = 2,
    .adc_pattern    = patterns,
    .sample_freq_hz = TOTAL_ADC_FREQ_HZ,
    .conv_mode      = ADC_CONV_SINGLE_UNIT_1,
    .format         = ADC_DIGI_OUTPUT_FORMAT_TYPE2,
  };

  if (adc_continuous_config(adc_handle, &dig_cfg) != ESP_OK) {
    return false;
  }
  return adc_continuous_start(adc_handle) == ESP_OK;
}

static inline int16_t clampInt16(float v) {
  if (v > 32767.0f) return 32767;
  if (v < -32768.0f) return -32768;
  return static_cast<int16_t>(v);
}

void setup() {
  pinMode(LEFT_MOTOR_PIN, OUTPUT);
  pinMode(RIGHT_MOTOR_PIN, OUTPUT);
  stopHaptics();

  Serial.begin(921600);
  delay(300);

  tx_packet[0] = 0xAA;
  tx_packet[1] = 0x55;

  if (!initContinuousADC()) {
    // Brief double-buzz error indicator if ADC init fails
    triggerHaptics(180, 180, 150);
    delay(250);
    stopHaptics();
  }
}

void loop() {
  pollSerialCommands();

  uint32_t out_len = 0;
  esp_err_t ret = adc_continuous_read(adc_handle, dma_buf, sizeof(dma_buf), &out_len, 20);
  if (ret != ESP_OK || out_len == 0) {
    return;
  }

  size_t num_results = out_len / sizeof(adc_digi_output_data_t);
  auto* results = reinterpret_cast<adc_digi_output_data_t*>(dma_buf);

  size_t frames = 0;
  bool have_left = false;
  int16_t pending_left = 0;

  for (size_t i = 0; i < num_results && frames < STEREO_FRAME_BATCH; i++) {
    uint32_t ch   = results[i].type2.channel;
    uint32_t raw  = results[i].type2.data;

    if (ch == LEFT_MIC_CH) {
      dc_left += DC_ALPHA * (static_cast<float>(raw) - dc_left);
      pending_left = clampInt16((static_cast<float>(raw) - dc_left) * ADC_TO_INT16_GAIN);
      have_left = true;
    } else if (ch == RIGHT_MIC_CH && have_left) {
      dc_right += DC_ALPHA * (static_cast<float>(raw) - dc_right);
      int16_t right_s = clampInt16((static_cast<float>(raw) - dc_right) * ADC_TO_INT16_GAIN);

      tx_pcm[frames * 2]     = pending_left;
      tx_pcm[frames * 2 + 1] = right_s;
      frames++;
      have_left = false;
    }
  }

  if (frames > 0) {
    uint16_t payload_bytes = static_cast<uint16_t>(frames * 4);
    tx_packet[2] = static_cast<uint8_t>(payload_bytes & 0xFF);
    tx_packet[3] = static_cast<uint8_t>((payload_bytes >> 8) & 0xFF);
    Serial.write(tx_packet, 4 + payload_bytes);
  }
}
