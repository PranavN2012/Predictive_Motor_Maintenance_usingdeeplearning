/*
 * Simple Predictive Maintenance Demo for Wokwi
 * Works with ESP32 + Potentiometers + LEDs
 */

#include <Wire.h>

// Pin Definitions
#define VOLTAGE_PIN   35
#define CURRENT_PIN   34
#define LED_GREEN     32
#define LED_YELLOW    33  
#define LED_RED       27

// Variables
float voltage = 12.0;
float current = 0.0;
bool isWarning = false;
bool isCritical = false;

void setup() {
  Serial.begin(115200);
  
  // Wait for serial
  delay(1000);
  
  // Print startup
  Serial.println();
  Serial.println("================================");
  Serial.println("  PREDICTIVE MAINTENANCE DEMO");
  Serial.println("================================");
  Serial.println();
  
  // Setup pins
  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_YELLOW, OUTPUT);
  pinMode(LED_RED, OUTPUT);
  
  // Initial state - all off
  digitalWrite(LED_GREEN, LOW);
  digitalWrite(LED_YELLOW, LOW);
  digitalWrite(LED_RED, LOW);
  
  Serial.println("System Ready!");
  Serial.println("Rotate potentiometers to test:");
  Serial.println("- TOP pot = Voltage (left = low)");
  Serial.println("- BOTTOM pot = Current");
  Serial.println();
}

void loop() {
  // Read sensors
  int voltageRaw = analogRead(VOLTAGE_PIN);
  int currentRaw = analogRead(CURRENT_PIN);
  
  // Convert values
  voltage = 8.0 + (voltageRaw / 4095.0) * 7.0;  // 8-15V range
  current = (currentRaw / 4095.0) * 5.0;         // 0-5A range
  
  // Check conditions
  isWarning = (voltage < 10.0) || (current > 3.5);
  isCritical = (voltage < 9.0) || (current > 4.5);
  
  // Update LEDs
  if (isCritical) {
    digitalWrite(LED_GREEN, LOW);
    digitalWrite(LED_YELLOW, LOW);
    digitalWrite(LED_RED, HIGH);
  } else if (isWarning) {
    digitalWrite(LED_GREEN, LOW);
    digitalWrite(LED_YELLOW, HIGH);
    digitalWrite(LED_RED, LOW);
  } else {
    digitalWrite(LED_GREEN, HIGH);
    digitalWrite(LED_YELLOW, LOW);
    digitalWrite(LED_RED, LOW);
  }
  
  // Print status every 500ms
  static unsigned long lastPrint = 0;
  if (millis() - lastPrint >= 500) {
    lastPrint = millis();
    
    Serial.print("Voltage: ");
    Serial.print(voltage, 1);
    Serial.print("V | Current: ");
    Serial.print(current, 1);
    Serial.print("A | Status: ");
    
    if (isCritical) {
      Serial.println("CRITICAL!");
    } else if (isWarning) {
      Serial.println("WARNING");
    } else {
      Serial.println("OK");
    }
  }
  
  delay(100);
}
