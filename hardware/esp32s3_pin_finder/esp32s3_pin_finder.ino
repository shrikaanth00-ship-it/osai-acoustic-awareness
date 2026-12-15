/*
 * OSAI — Safe Zero-Rewiring Pin Finder for ESP32-S3
 *
 * 1) Scans safe GPIO output pins one-by-one (HIGH for 1.0 s each) so you can
 *    hold your vibration motors and note which GPIO numbers buzz Left & Right.
 * 2) Reads all ADC1 pins (GPIO 1..10) and prints their mean & peak-to-peak swing
 *    so you can clap/tap near each analog mic and see which two pins jump.
 *
 * Safe pins ONLY: skips USB (19, 20), strapping/boot (0, 3, 45, 46), and
 * Flash/PSRAM (26..37).
 */

#include <Arduino.h>

// Safe general-purpose GPIOs to pulse-test for vibration motors
static const int MOTOR_TEST_PINS[] = {
  4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 38, 39, 40, 41, 42, 47, 48
};
static constexpr size_t NUM_MOTOR_PINS = sizeof(MOTOR_TEST_PINS) / sizeof(MOTOR_TEST_PINS[0]);

// All ESP32-S3 ADC1 pins (GPIO 1..10)
static const int ADC1_PINS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
static constexpr size_t NUM_ADC_PINS = sizeof(ADC1_PINS) / sizeof(ADC1_PINS[0]);

void runAdcScan() {
  Serial.println("\n=== PART 1: ADC1 MIC PIN SCAN (GPIO 1..10) ===");
  Serial.println("Clap or talk loudly near your mics! Look for ~1800-2300 mean & high p2p swing.");
  for (int round = 1; round <= 4; round++) {
    Serial.printf("\n[Round %d/4]\n", round);
    for (size_t i = 0; i < NUM_ADC_PINS; i++) {
      int pin = ADC1_PINS[i];
      int mn = 4095, mx = 0;
      long sum = 0;
      const int N = 200;
      for (int k = 0; k < N; k++) {
        int v = analogRead(pin);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
        delayMicroseconds(150);
      }
      int mean = sum / N;
      int p2p = mx - mn;
      Serial.printf("  GPIO %2d -> mean=%4d  p2p=%4d %s\n",
                    pin, mean, p2p, (p2p > 150 ? "<-- ACTIVE SIGNAL!" : ""));
    }
    delay(600);
  }
}

void runMotorScan() {
  Serial.println("\n=== PART 2: VIBRATION MOTOR GPIO SCAN ===");
  Serial.println("Hold both motors! Watch which GPIO number makes LEFT or RIGHT buzz:");
  for (size_t i = 0; i < NUM_MOTOR_PINS; i++) {
    int pin = MOTOR_TEST_PINS[i];
    Serial.printf("  >>> Pulsing GPIO %2d HIGH for 1.0s...\n", pin);
    pinMode(pin, OUTPUT);
    digitalWrite(pin, HIGH);
    delay(1000);
    digitalWrite(pin, LOW);
    pinMode(pin, INPUT); // release pin safely
    delay(350);
  }
  Serial.println("\n=== SCAN COMPLETE (repeating in 5 seconds) ===");
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  delay(2000);
  Serial.println("\nOSAI ESP32-S3 Pin Finder Ready!");
}

void loop() {
  runAdcScan();
  runMotorScan();
  delay(5000);
}
