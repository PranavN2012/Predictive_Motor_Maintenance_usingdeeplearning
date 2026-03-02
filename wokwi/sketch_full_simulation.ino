/**
 * Predictive Maintenance System - Full Motor Simulation
 * 
 * This simulates the 3-Layer Protection System with motor control
 * Components:
 *   - ESP32 DevKit
 *   - MPU6050 (Vibration Sensor)
 *   - Potentiometer 1 → GPIO 35 (Voltage Sensor)
 *   - Potentiometer 2 → GPIO 34 (Current Sensor)
 *   - Stepper Motor → GPIO 25, 26 (Motor simulation)
 *   - LED Green → GPIO 32 (Normal)
 *   - LED Yellow → GPIO 33 (Warning)
 *   - LED Red → GPIO 27 (Critical)
 *   - Switch → GPIO 4 (Calibration Mode)
 */

#include <Wire.h>

// ═══════════════════════════════════════════════════════════
// PIN DEFINITIONS (matching your config.h)
// ═══════════════════════════════════════════════════════════
#define VOLTAGE_PIN      35
#define CURRENT_PIN      34
#define MOTOR_PWM_A      25
#define MOTOR_PWM_B      26
#define LED_NORMAL       32
#define LED_WARNING      33
#define LED_CRITICAL     27
#define MODE_SWITCH      4
#define I2C_SDA          21
#define I2C_SCL          22
#define MPU6050_ADDR     0x68

// ═══════════════════════════════════════════════════════════
// THRESHOLDS (matching your protection_layers.cpp)
// ═══════════════════════════════════════════════════════════
#define VOLTAGE_MIN         10.0    // Low voltage threshold (V)
#define VOLTAGE_MAX         14.0    // High voltage threshold (V)
#define CURRENT_MAX         3.5     // Overcurrent threshold (A)
#define VIBRATION_WARNING   2.5     // AI warning threshold (mm/s)
#define VIBRATION_CRITICAL  4.5     // ISO 10816-3 hard cutoff (mm/s)
#define DEGRADATION_WARNING 50.0    // Degradation % for warning
#define DEGRADATION_CRITICAL 80.0   // Degradation % for critical

// AI Model threshold (from your trained model)
#define AI_THRESHOLD        0.0033  // Reconstruction error threshold

// ═══════════════════════════════════════════════════════════
// SYSTEM STATE
// ═══════════════════════════════════════════════════════════
enum SystemState {
  STATE_STOPPED,
  STATE_CALIBRATING,
  STATE_RUNNING,
  STATE_WARNING,
  STATE_CRITICAL
};

SystemState systemState = STATE_RUNNING;  // Auto-start in running mode
float motorSpeed = 50;  // Start with motor running
float vibrationBaseline = 1.0;  // Default baseline
bool emergencyStop = false;

// Sensor readings
float voltage = 12.0;
float current = 0.5;
float vibration = 0.0;
float accelX, accelY, accelZ;

// AI simulation
float reconstructionError = 0.0;
bool aiAnomalyDetected = false;
float degradationIndex = 0.0;

// Timing
unsigned long lastUpdate = 0;
unsigned long lastMotorStep = 0;
int motorStepPhase = 0;

// ═══════════════════════════════════════════════════════════
// SETUP
// ═══════════════════════════════════════════════════════════
void setup() {
  Serial.begin(115200);
  delay(500);
  
  printBanner();
  
  // Initialize I2C for MPU6050
  Wire.begin(I2C_SDA, I2C_SCL);
  initMPU6050();
  
  // Initialize pins
  pinMode(MOTOR_PWM_A, OUTPUT);
  pinMode(MOTOR_PWM_B, OUTPUT);
  pinMode(LED_NORMAL, OUTPUT);
  pinMode(LED_WARNING, OUTPUT);
  pinMode(LED_CRITICAL, OUTPUT);
  pinMode(MODE_SWITCH, INPUT_PULLUP);
  
  // Initial LED state
  updateLEDs();
  
  Serial.println("[INFO] System ready!");
  Serial.println("[INFO] Commands: CAL, RUN, STOP, STATUS, MOTOR xx");
  Serial.println();
}

void printBanner() {
  Serial.println();
  Serial.println("╔══════════════════════════════════════════════════════════╗");
  Serial.println("║   PREDICTIVE MAINTENANCE SYSTEM - WOKWI SIMULATION       ║");
  Serial.println("║   3-Layer Protection Architecture                        ║");
  Serial.println("╚══════════════════════════════════════════════════════════╝");
  Serial.println();
}

void initMPU6050() {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x6B);  // PWR_MGMT_1
  Wire.write(0);     // Wake up
  Wire.endTransmission(true);
  Serial.println("[INIT] MPU6050 OK");
}

// ═══════════════════════════════════════════════════════════
// SENSOR READING
// ═══════════════════════════════════════════════════════════
void readSensors() {
  // Read potentiometers
  int voltageRaw = analogRead(VOLTAGE_PIN);
  int currentRaw = analogRead(CURRENT_PIN);
  
  // Convert voltage pot (0-4095 → 8-15V range)
  voltage = 8.0 + (voltageRaw / 4095.0) * 7.0;
  
  // Convert current pot (0-4095 → 0-5A range)
  current = (currentRaw / 4095.0) * 5.0;
  
  // Read MPU6050
  readMPU6050();
  
  // Calculate vibration in mm/s (simplified model)
  // Real vibration = acceleration × frequency × time
  vibration = sqrt(accelX*accelX + accelY*accelY + (accelZ-1)*(accelZ-1)) * 10.0;
}

void readMPU6050() {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MPU6050_ADDR, (uint8_t)6, (uint8_t)true);
  
  int16_t rawX = Wire.read() << 8 | Wire.read();
  int16_t rawY = Wire.read() << 8 | Wire.read();
  int16_t rawZ = Wire.read() << 8 | Wire.read();
  
  accelX = rawX / 16384.0;
  accelY = rawY / 16384.0;
  accelZ = rawZ / 16384.0;
}

// ═══════════════════════════════════════════════════════════
// AI INFERENCE SIMULATION (Denoising Autoencoder)
// ═══════════════════════════════════════════════════════════
void runAIInference() {
  // Normalize inputs (0-1)
  float normVoltage = constrain((voltage - 8.0) / 7.0, 0.0, 1.0);
  float normVibration = constrain(vibration / 10.0, 0.0, 1.0);
  
  // Simulate autoencoder reconstruction error
  // In real model: error = MSE(input, reconstructed)
  // Here: approximate based on how "abnormal" the readings are
  
  float voltageError = 0;
  if (voltage < VOLTAGE_MIN || voltage > VOLTAGE_MAX) {
    voltageError = abs(voltage - 12.0) / 12.0;
  }
  
  float vibrationError = 0;
  if (vibration > VIBRATION_WARNING) {
    vibrationError = (vibration - vibrationBaseline) / 10.0;
  }
  
  // Combined reconstruction error (simulated)
  reconstructionError = (voltageError * voltageError + vibrationError * vibrationError) / 2.0;
  
  // Apply threshold
  aiAnomalyDetected = (reconstructionError > AI_THRESHOLD);
  
  // Calculate degradation index
  if (vibrationBaseline > 0) {
    degradationIndex = ((vibration - vibrationBaseline) / vibrationBaseline) * 100.0;
    degradationIndex = constrain(degradationIndex, 0.0, 100.0);
  }
}

// ═══════════════════════════════════════════════════════════
// 3-LAYER PROTECTION SYSTEM
// ═══════════════════════════════════════════════════════════
void runProtection() {
  String layer1Msg = "";
  String layer15Msg = "";
  String layer2Msg = "";
  
  // ─────────────────────────────────────────
  // LAYER 2: Hard Safety Cutoff (ISO 10816-3)
  // ─────────────────────────────────────────
  if (vibration >= VIBRATION_CRITICAL) {
    if (!emergencyStop) {
      layer2Msg = "VIBRATION EXCEEDED 4.5 mm/s - EMERGENCY STOP!";
      emergencyStop = true;
      systemState = STATE_CRITICAL;
      motorSpeed = 0;
      Serial.println();
      Serial.println("!!! ═══════════════════════════════════════════ !!!");
      Serial.println("!!! LAYER 2 TRIGGERED - EMERGENCY STOP          !!!");
      Serial.println("!!! Vibration: " + String(vibration, 2) + " mm/s (max 4.5)        !!!");
      Serial.println("!!! Send RESET command to clear                 !!!");
      Serial.println("!!! ═══════════════════════════════════════════ !!!");
      Serial.println();
    }
    return;  // Don't check other layers
  }
  
  // ─────────────────────────────────────────
  // LAYER 1: AI Anomaly Detection
  // ─────────────────────────────────────────
  if (aiAnomalyDetected) {
    layer1Msg = "Reconstruction error: " + String(reconstructionError, 6);
    if (systemState == STATE_RUNNING) {
      systemState = STATE_WARNING;
      Serial.println();
      Serial.println("⚠ LAYER 1 TRIGGERED - AI ANOMALY DETECTED");
      Serial.println("  " + layer1Msg);
      Serial.println();
    }
  }
  
  // ─────────────────────────────────────────
  // LAYER 1.5: Degradation Index
  // ─────────────────────────────────────────
  if (degradationIndex >= DEGRADATION_CRITICAL) {
    layer15Msg = "CRITICAL degradation: " + String(degradationIndex, 1) + "%";
    if (systemState != STATE_CRITICAL) {
      systemState = STATE_WARNING;
    }
  } else if (degradationIndex >= DEGRADATION_WARNING) {
    layer15Msg = "Elevated degradation: " + String(degradationIndex, 1) + "%";
    if (systemState == STATE_RUNNING) {
      systemState = STATE_WARNING;
    }
  }
  
  // Check for voltage/current anomalies
  if (voltage < VOLTAGE_MIN) {
    if (systemState == STATE_RUNNING) {
      Serial.println("⚠ LOW VOLTAGE WARNING: " + String(voltage, 2) + "V");
      systemState = STATE_WARNING;
    }
  }
  
  if (current > CURRENT_MAX) {
    if (systemState == STATE_RUNNING) {
      Serial.println("⚠ OVERCURRENT WARNING: " + String(current, 2) + "A");
      systemState = STATE_WARNING;
    }
  }
  
  // Return to normal if all OK
  if (!aiAnomalyDetected && 
      degradationIndex < DEGRADATION_WARNING && 
      voltage >= VOLTAGE_MIN && voltage <= VOLTAGE_MAX &&
      current <= CURRENT_MAX &&
      vibration < VIBRATION_WARNING) {
    if (systemState == STATE_WARNING) {
      Serial.println("✓ Conditions normalized");
      systemState = STATE_RUNNING;
    }
  }
}

// ═══════════════════════════════════════════════════════════
// MOTOR CONTROL
// ═══════════════════════════════════════════════════════════
void updateMotor() {
  if (emergencyStop || motorSpeed <= 0) {
    digitalWrite(MOTOR_PWM_A, LOW);
    digitalWrite(MOTOR_PWM_B, LOW);
    return;
  }
  
  // Simple stepper motor simulation
  unsigned long stepDelay = map(motorSpeed, 0, 100, 100, 5);
  
  if (millis() - lastMotorStep >= stepDelay) {
    lastMotorStep = millis();
    motorStepPhase = (motorStepPhase + 1) % 4;
    
    switch (motorStepPhase) {
      case 0: digitalWrite(MOTOR_PWM_A, HIGH); digitalWrite(MOTOR_PWM_B, LOW); break;
      case 1: digitalWrite(MOTOR_PWM_A, HIGH); digitalWrite(MOTOR_PWM_B, HIGH); break;
      case 2: digitalWrite(MOTOR_PWM_A, LOW);  digitalWrite(MOTOR_PWM_B, HIGH); break;
      case 3: digitalWrite(MOTOR_PWM_A, LOW);  digitalWrite(MOTOR_PWM_B, LOW); break;
    }
  }
}

// ═══════════════════════════════════════════════════════════
// LED STATUS INDICATORS
// ═══════════════════════════════════════════════════════════
void updateLEDs() {
  switch (systemState) {
    case STATE_STOPPED:
      digitalWrite(LED_NORMAL, LOW);
      digitalWrite(LED_WARNING, LOW);
      digitalWrite(LED_CRITICAL, LOW);
      break;
      
    case STATE_RUNNING:
      digitalWrite(LED_NORMAL, HIGH);
      digitalWrite(LED_WARNING, LOW);
      digitalWrite(LED_CRITICAL, LOW);
      break;
      
    case STATE_WARNING:
      digitalWrite(LED_NORMAL, LOW);
      digitalWrite(LED_WARNING, HIGH);
      digitalWrite(LED_CRITICAL, LOW);
      break;
      
    case STATE_CRITICAL:
      digitalWrite(LED_NORMAL, LOW);
      digitalWrite(LED_WARNING, LOW);
      digitalWrite(LED_CRITICAL, HIGH);
      break;
      
    case STATE_CALIBRATING:
      // Blink normal LED during calibration
      digitalWrite(LED_NORMAL, (millis() / 250) % 2);
      digitalWrite(LED_WARNING, LOW);
      digitalWrite(LED_CRITICAL, LOW);
      break;
  }
}

// ═══════════════════════════════════════════════════════════
// SERIAL COMMANDS
// ═══════════════════════════════════════════════════════════
void handleSerial() {
  if (!Serial.available()) return;
  
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  cmd.toUpperCase();
  
  if (cmd == "CAL") {
    Serial.println("[CMD] Starting calibration...");
    systemState = STATE_CALIBRATING;
    motorSpeed = 50;
    delay(3000);  // Simulate calibration
    vibrationBaseline = max(vibration, 0.5f);
    Serial.println("[CAL] Baseline vibration: " + String(vibrationBaseline, 2) + " mm/s");
    systemState = STATE_STOPPED;
    motorSpeed = 0;
    Serial.println("[CAL] Complete! Send RUN to start monitoring.");
    
  } else if (cmd == "RUN") {
    if (vibrationBaseline > 0) {
      Serial.println("[CMD] Starting monitoring mode");
      systemState = STATE_RUNNING;
      motorSpeed = 50;
    } else {
      Serial.println("[ERROR] Calibration required first!");
    }
    
  } else if (cmd == "STOP") {
    Serial.println("[CMD] Stopping motor");
    motorSpeed = 0;
    systemState = STATE_STOPPED;
    
  } else if (cmd == "RESET") {
    Serial.println("[CMD] Resetting emergency stop");
    emergencyStop = false;
    systemState = STATE_STOPPED;
    motorSpeed = 0;
    
  } else if (cmd == "STATUS") {
    printStatus();
    
  } else if (cmd.startsWith("MOTOR ")) {
    int speed = cmd.substring(6).toInt();
    motorSpeed = constrain(speed, 0, 100);
    Serial.println("[CMD] Motor speed: " + String(motorSpeed) + "%");
    if (motorSpeed > 0 && systemState == STATE_STOPPED) {
      systemState = STATE_RUNNING;
    }
  }
}

void printStatus() {
  Serial.println();
  Serial.println("═════════════════════ STATUS ═════════════════════");
  Serial.println("System: " + getStateString());
  Serial.println("Motor Speed: " + String(motorSpeed, 0) + "%");
  Serial.println("Emergency Stop: " + String(emergencyStop ? "YES" : "NO"));
  Serial.println("───────────────────── SENSORS ─────────────────────");
  Serial.printf("Voltage:    %.2f V  (%s)\n", voltage, 
    (voltage < VOLTAGE_MIN ? "LOW!" : (voltage > VOLTAGE_MAX ? "HIGH!" : "OK")));
  Serial.printf("Current:    %.2f A  (%s)\n", current,
    (current > CURRENT_MAX ? "HIGH!" : "OK"));
  Serial.printf("Vibration:  %.2f mm/s  (%s)\n", vibration,
    (vibration >= VIBRATION_CRITICAL ? "CRITICAL!" : 
     (vibration >= VIBRATION_WARNING ? "WARNING" : "OK")));
  Serial.println("──────────────────── PROTECTION ────────────────────");
  Serial.printf("Layer 1 (AI):     %s (error: %.6f)\n", 
    aiAnomalyDetected ? "ANOMALY" : "OK", reconstructionError);
  Serial.printf("Layer 1.5 (Deg):  %.1f%%\n", degradationIndex);
  Serial.printf("Layer 2 (Safety): %s\n", 
    (vibration >= VIBRATION_CRITICAL) ? "TRIGGERED" : "OK");
  Serial.println("═══════════════════════════════════════════════════");
  Serial.println();
}

String getStateString() {
  switch (systemState) {
    case STATE_STOPPED: return "STOPPED";
    case STATE_CALIBRATING: return "CALIBRATING";
    case STATE_RUNNING: return "RUNNING ✓";
    case STATE_WARNING: return "WARNING ⚠";
    case STATE_CRITICAL: return "CRITICAL !!!";
    default: return "UNKNOWN";
  }
}

// ═══════════════════════════════════════════════════════════
// MAIN LOOP
// ═══════════════════════════════════════════════════════════
void loop() {
  handleSerial();
  
  // Update every 100ms (10 Hz)
  if (millis() - lastUpdate >= 100) {
    lastUpdate = millis();
    
    readSensors();
    
    if (systemState == STATE_RUNNING || systemState == STATE_WARNING) {
      runAIInference();
      runProtection();
    }
    
    updateMotor();
    updateLEDs();
    
    // Print live data every 500ms
    static unsigned long lastPrint = 0;
    if (millis() - lastPrint >= 500 && systemState != STATE_STOPPED) {
      lastPrint = millis();
      Serial.printf("V:%.1fV | I:%.2fA | Vib:%.2fmm/s | AI:%s | Deg:%.0f%% | State:%s\n",
        voltage, current, vibration,
        aiAnomalyDetected ? "⚠" : "✓",
        degradationIndex,
        getStateString().c_str());
    }
  }
}
