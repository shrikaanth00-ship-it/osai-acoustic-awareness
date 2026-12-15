/*
 * OSAI — Simple Microphone Sensor Tester for ESP32-S3 (No Motors/Buzzers)
 *
 * Continuously measures all 10 ADC1 pins (GPIO 1..10) every 250 ms and prints:
 *   - Mean raw ADC (0..4095) and Voltage (0.00..3.30 V)
 *   - Peak-to-peak audio swing (p2p) + visual level bar
 *
 * Works for both:
 *   - Analog mic outputs (steady ~1.5-1.8 V, p2p spikes when you clap/talk)
 *   - Digital comparator mic outputs (jumps between 0.00 V and 3.30 V)
 */

#include <Arduino.h>

static const int MIC_PINS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
static constexpr size_t NUM_PINS = sizeof(MIC_PINS) / sizeof(MIC_PINS[0]);

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db); // Full 0..~3.3V range
  delay(1500);
  Serial.println("\n=== OSAI Mic Sensor Live Monitor (GPIO 1..10) ===");
  Serial.println("Clap or tap near each mic and watch which GPIO jumps!\n");
}

void loop() {
  Serial.println("--- Live Mic Snapshot ---");
  for (size_t i = 0; i < NUM_PINS; i++) {
    int pin = MIC_PINS[i];
    int mn = 4095, mx = 0;
    long sum = 0;
    const int N = 128;

    for (int k = 0; k < N; k++) {
      int v = analogRead(pin);
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v;
      delayMicroseconds(100);
    }

    int mean = static_cast<int>(sum / N);
    float volts = (mean / 4095.0f) * 3.3f;
    int p2p = mx - mn;

    // Simple visual bar for sound swing
    int bars = constrain(p2p / 150, 0, 20);
    Serial.printf("GPIO %2d | %4d (%4.2fV) | p2p=%4d | ", pin, mean, volts, p2p);
    for (int b = 0; b < bars; b++) Serial.print('#');
    Serial.println();
  }
  Serial.println();
  delay(350);
}
