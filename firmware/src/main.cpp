/**
 * Context-Aware Predictive Maintenance System
 * Main Firmware Entry Point
 * 
 * 3-Layer Protection Architecture:
 *   - Layer 1: AI Anomaly Detection (Denoising Autoencoder)
 *   - Layer 1.5: Degradation Index Calculation
 *   - Layer 2: Hard Safety Cutoff (ISO 10816-3)
 */

#include <Arduino.h>
#include "config.h"
#include "sensors.h"
#include "motor_control.h"
#include "ai_inference.h"
#include "protection_layers.h"
#include "web_server.h"

// =============================================================================
// Global State
// =============================================================================
SystemState systemState = STATE_INITIALIZING;
unsigned long lastSensorRead = 0;
unsigned long lastInference = 0;
unsigned long lastWebUpdate = 0;
unsigned long calibrationStartTime = 0;
float calibrationSpeed = 0.0f;

// Calibration sweep state
bool inCalibrationMode = false;

// =============================================================================
// Forward Declarations
// =============================================================================
void runCalibrationSweep();
void runMainLoop();
void handleMotorSpeedChange(float speedPercent);
void printStatus(const SensorData& data, const ProtectionResult& result);

// =============================================================================
// Setup
// =============================================================================
void setup() {
    Serial.begin(115200);
    delay(1000);
    
    Serial.println("\n");
    Serial.println("╔══════════════════════════════════════════════════════════╗");
    Serial.println("║   Context-Aware Predictive Maintenance System v1.0       ║");
    Serial.println("║   3-Layer Protection Architecture                        ║");
    Serial.println("╚══════════════════════════════════════════════════════════╝");
    Serial.println();
    
    // Initialize sensors
    Serial.print("[INIT] Sensors...");
    if (!sensors.begin()) {
        Serial.println(" FAILED!");
        Serial.println("[ERROR] Sensor initialization failed. Check wiring.");
        while(1) { delay(1000); }  // Halt
    }
    Serial.println(" OK");
    
    // Initialize motor controller
    Serial.print("[INIT] Motor Controller...");
    motor.begin();
    Serial.println(" OK");
    
    // Initialize AI inference
    Serial.print("[INIT] AI Module...");
    if (!ai.begin()) {
        Serial.println(" FAILED!");
        Serial.println("[WARNING] AI module failed. Running without AI protection.");
    } else {
        Serial.println(" OK");
        ai.printModelInfo();
    }
    
    // Initialize protection layers
    Serial.print("[INIT] Protection Layers...");
    protection.begin();
    Serial.println(" OK");
    
    // Initialize web server
    Serial.print("[INIT] Web Server...");
    if (!webServer.begin()) {
        Serial.println(" FAILED!");
        Serial.println("[ERROR] Web server failed. Dashboard unavailable.");
    } else {
        Serial.println(" OK");
        Serial.print("[INFO] Dashboard: http://");
        Serial.println(webServer.getIPAddress());
    }
    
    // Set motor control callback
    webServer.setMotorControlCallback(handleMotorSpeedChange);
    
    Serial.println();
    Serial.println("[INFO] Initialization complete!");
    Serial.println("[INFO] Send 'CAL' via Serial to start calibration mode");
    Serial.println("[INFO] Send 'RUN' via Serial to start monitoring");
    Serial.println();
    
    // Check if already calibrated
    CalibrationData cal = sensors.getCalibration();
    if (cal.isCalibrated) {
        Serial.println("[INFO] Previous calibration found. Ready to run.");
        protection.setBaseline(cal.vibrationBaseline);
        systemState = STATE_STOPPED;
    } else {
        Serial.println("[INFO] No calibration data. Please run calibration first.");
        systemState = STATE_STOPPED;
    }
}

// =============================================================================
// Main Loop
// =============================================================================
void loop() {
    // Handle serial commands
    if (Serial.available()) {
        String cmd = Serial.readStringUntil('\n');
        cmd.trim();
        cmd.toUpperCase();
        
        if (cmd == "CAL") {
            Serial.println("[CMD] Starting calibration mode...");
            inCalibrationMode = true;
            calibrationStartTime = millis();
            calibrationSpeed = 0.0f;
            sensors.startCalibration();
            systemState = STATE_CALIBRATING;
        } else if (cmd == "RUN") {
            if (sensors.getCalibration().isCalibrated) {
                Serial.println("[CMD] Starting monitoring mode...");
                systemState = STATE_RUNNING;
            } else {
                Serial.println("[ERROR] Cannot start - calibration required!");
            }
        } else if (cmd == "STOP") {
            Serial.println("[CMD] Stopping motor...");
            motor.stop();
            systemState = STATE_STOPPED;
        } else if (cmd == "RESET") {
            Serial.println("[CMD] Resetting emergency stop...");
            motor.resetEmergencyStop();
            systemState = STATE_STOPPED;
        } else if (cmd == "STATUS") {
            bool running = motor.getSpeedPercent() > 0;
            printStatus(sensors.read(), protection.evaluate(sensors.read(), ai.predict(0, 0, 0), running));
        }
    }
    
    // Run appropriate mode
    if (inCalibrationMode) {
        runCalibrationSweep();
    } else if (systemState == STATE_RUNNING || systemState == STATE_WARNING) {
        runMainLoop();
    }
    
    // Update motor ramp
    motor.updateRamp();
    
    // Web server maintenance
    webServer.loop();
}

// =============================================================================
// Calibration Sweep
// =============================================================================
void runCalibrationSweep() {
    unsigned long elapsed = millis() - calibrationStartTime;
    
    if (elapsed < CALIBRATION_SWEEP_TIME_MS) {
        // Ramp speed from 0 to 100% over sweep time
        calibrationSpeed = (float)elapsed / (float)CALIBRATION_SWEEP_TIME_MS;
        motor.setSpeedPercent(calibrationSpeed * 100.0f);
        
        // Read sensors and accumulate calibration data
        if (millis() - lastSensorRead >= SENSOR_READ_INTERVAL_MS) {
            lastSensorRead = millis();
            sensors.updateCalibration(calibrationSpeed);
            
            // Progress output (every 500ms)
            static unsigned long lastProgress = 0;
            if (millis() - lastProgress >= 500) {
                lastProgress = millis();
                Serial.printf("[CAL] Progress: %d%% | Speed: %.0f%%\n", 
                    (int)(elapsed * 100 / CALIBRATION_SWEEP_TIME_MS),
                    calibrationSpeed * 100.0f);
            }
        }
    } else {
        // Calibration complete
        motor.rampToSpeed(0, 1000);  // Ramp down
        sensors.finishCalibration();
        
        CalibrationData cal = sensors.getCalibration();
        Serial.println();
        Serial.println("[CAL] ══════════════════════════════════════════");
        Serial.println("[CAL] Calibration Complete!");
        Serial.printf("[CAL] Voltage Max: %.2f V\n", cal.voltageMax);
        Serial.printf("[CAL] Vibration Baseline: %.2f mm/s\n", cal.vibrationBaseline);
        Serial.printf("[CAL] Vibration Max: %.2f mm/s\n", cal.vibrationMax);
        Serial.printf("[CAL] Current Max: %.2f A\n", cal.currentMax);
        Serial.println("[CAL] ══════════════════════════════════════════");
        Serial.println();
        
        // Set protection baseline
        protection.setBaseline(cal.vibrationBaseline);
        
        // ISO 10816-1 Baseline Verification
        // Cross-check the DAE's learned baseline against ISO standards
        protection.validateBaselineISO(cal.vibrationBaseline);
        
        inCalibrationMode = false;
        systemState = STATE_STOPPED;
        
        Serial.println("[INFO] Send 'RUN' to start monitoring");
    }
}

// =============================================================================
// Main Monitoring Loop (3-Layer Protection)
// =============================================================================
void runMainLoop() {
    unsigned long now = millis();
    
    // Sensor reading (20 Hz)
    SensorData sensorData;
    if (now - lastSensorRead >= SENSOR_READ_INTERVAL_MS) {
        lastSensorRead = now;
        sensorData = sensors.read();
    } else {
        return;  // Nothing to do this cycle
    }
    
    // AI Inference (10 Hz)
    AIResult aiResult = {0};
    if (now - lastInference >= AI_INFERENCE_INTERVAL_MS) {
        lastInference = now;
        
        // Normalize inputs for AI (now includes current)
        SensorData normalized = sensors.readNormalized();
        aiResult = ai.predict(normalized.voltage, normalized.vibration, normalized.current);
    }
    
    // Run protection evaluation (pass motor running state for undercurrent detection)
    bool motorRunning = motor.getSpeedPercent() > 0;
    ProtectionResult protectionResult = protection.evaluate(sensorData, aiResult, motorRunning);
    
    // Handle protection actions
    switch (protectionResult.overallStatus) {
        case STATUS_CRITICAL_FAULT:
            // Layer 2 triggered - immediate emergency stop
            if (!motor.isEmergencyStopped()) {
                Serial.println();
                Serial.println("!!! LAYER 2 TRIGGERED - EMERGENCY STOP !!!");
                Serial.println(protectionResult.layer2.message);
                Serial.println();
                motor.emergencyStop();
                systemState = STATE_CRITICAL;
            }
            break;
            
        case STATUS_ANOMALY:
            // Layer 1 triggered - AI detected anomaly
            if (systemState != STATE_WARNING) {
                Serial.println();
                Serial.println("⚠ LAYER 1 TRIGGERED - AI ANOMALY DETECTED");
                Serial.println(protectionResult.layer1.message);
                Serial.println();
                systemState = STATE_WARNING;
            }
            break;
            
        case STATUS_DEGRADED:
            // Layer 1.5 - Elevated degradation
            if (systemState == STATE_RUNNING) {
                systemState = STATE_WARNING;
            }
            break;
            
        case STATUS_OPTIMAL:
            if (systemState == STATE_WARNING) {
                Serial.println("[INFO] Condition normalized");
                systemState = STATE_RUNNING;
            }
            break;
    }
    
    // WebSocket update (5 Hz)
    if (now - lastWebUpdate >= WEBSOCKET_UPDATE_INTERVAL_MS) {
        lastWebUpdate = now;
        webServer.sendUpdate(sensorData, protectionResult, motor.getSpeedPercent());
    }
}

// =============================================================================
// Motor Speed Callback (from Web Dashboard)
// =============================================================================
void handleMotorSpeedChange(float speedPercent) {
    if (motor.isEmergencyStopped()) {
        Serial.println("[WARNING] Cannot change speed - emergency stop active");
        return;
    }
    
    if (systemState == STATE_CRITICAL) {
        Serial.println("[WARNING] Cannot operate - system in critical state");
        return;
    }
    
    Serial.printf("[MOTOR] Speed set to %.0f%%\n", speedPercent);
    motor.rampToSpeed((uint8_t)(speedPercent * 2.55f), 500);  // 500ms ramp
    
    if (speedPercent > 0 && systemState == STATE_STOPPED) {
        systemState = STATE_RUNNING;
    } else if (speedPercent == 0 && systemState == STATE_RUNNING) {
        systemState = STATE_STOPPED;
    }
}

// =============================================================================
// Status Printing
// =============================================================================
void printStatus(const SensorData& data, const ProtectionResult& result) {
    Serial.println();
    Serial.println("═══════════════════ STATUS ═══════════════════");
    Serial.printf("System State: %s\n", ProtectionManager::getStateString(systemState));
    Serial.printf("Motor Speed: %.0f%%\n", motor.getSpeedPercent());
    Serial.println("───────────────── SENSORS ─────────────────────");
    Serial.printf("Voltage:   %.2f V\n", data.voltage);
    Serial.printf("Current:   %.2f A\n", data.current);
    Serial.printf("Vibration: %.2f mm/s (ISO Zone %s)\n", data.vibration, 
        ProtectionManager::getISOZoneString(ProtectionManager::getISOZone(data.vibration)));
    Serial.println("───────────────── PROTECTION ──────────────────");
    Serial.printf("Layer 1 (AI):      %s (%.0f%% confidence)\n", 
        result.layer1.anomalyDetected ? "ANOMALY" : "OK",
        result.layer1.confidence * 100);
    Serial.printf("Layer 1.5 (Degr):  %.1f%%\n", result.layer15.degradationPercent);
    Serial.printf("Layer 2 (Safety):  %s\n", 
        (result.layer2.triggered || result.layer2.overcurrentTriggered) ? "TRIGGERED" : "OK");
    Serial.printf("Current Check:     %s\n", result.currentCheck.message.c_str());
    Serial.println("════════════════════════════════════════════════");
    Serial.println();
}
