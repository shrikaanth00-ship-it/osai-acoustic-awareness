/*
 * OSAI — Simple Instant Vibration Motor Test (GPIO 17 & GPIO 18)
 *
 * Pulses Left Motor (GPIO 17) ON for 1.5s, then Right Motor (GPIO 18) ON for 1.5s,
 * repeating immediately so you don't have to wait for a full pin scan.
 */

#include <Arduino.h>

static constexpr int LEFT_MOTOR_PIN  = 17;
static constexpr int RIGHT_MOTOR_PIN = 18;

void setup() {
  Serial.begin(115200);
  pinMode(LEFT_MOTOR_PIN, OUTPUT);
  pinMode(RIGHT_MOTOR_PIN, OUTPUT);
  digitalWrite(LEFT_MOTOR_PIN, LOW);
  digitalWrite(RIGHT_MOTOR_PIN, LOW);
  delay(1000);
  Serial.println("\nOSAI Motor Test Ready! (GPIO 17 = Left, GPIO 18 = Right)");
}

void loop() {
  Serial.println(">>> LEFT MOTOR (GPIO 17) ON  for 1.5s...");
  digitalWrite(LEFT_MOTOR_PIN, HIGH);
  delay(1500);
  digitalWrite(LEFT_MOTOR_PIN, LOW);
  delay(800);

  Serial.println(">>> RIGHT MOTOR (GPIO 18) ON for 1.5s...");
  digitalWrite(RIGHT_MOTOR_PIN, HIGH);
  delay(1500);
  digitalWrite(RIGHT_MOTOR_PIN, LOW);
  delay(800);
}
