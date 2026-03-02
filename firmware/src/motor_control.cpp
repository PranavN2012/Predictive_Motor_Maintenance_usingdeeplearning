/**
 * Motor Control Module - Implementation
 * L298N H-Bridge Driver Interface
 */

#include "motor_control.h"

// Global instance
MotorController motor;

MotorController::MotorController() :
    currentSpeed(0),
    currentDirection(MOTOR_FORWARD),
    emergencyStopActive(false),
    ramping(false),
    rampStartSpeed(0),
    rampTargetSpeed(0),
    rampStartTime(0),
    rampDuration(0)
{
}

void MotorController::begin() {
    Serial.println("[MOTOR] Initializing L298N driver...");
    
    // Configure PWM for motor speed control
    ledcSetup(MOTOR_PWM_CHANNEL, MOTOR_PWM_FREQUENCY, MOTOR_PWM_RESOLUTION);
    ledcAttachPin(PIN_MOTOR_ENA, MOTOR_PWM_CHANNEL);
    
    // Configure direction pins
    pinMode(PIN_MOTOR_IN1, OUTPUT);
    pinMode(PIN_MOTOR_IN2, OUTPUT);
    
    // Start with motor stopped
    stop();
    
    Serial.println("[MOTOR] Initialization complete!");
    Serial.printf("[MOTOR] PWM: %d Hz, %d-bit resolution\n", 
        MOTOR_PWM_FREQUENCY, MOTOR_PWM_RESOLUTION);
}

void MotorController::setSpeed(uint8_t speed) {
    if (emergencyStopActive) {
        Serial.println("[MOTOR] WARNING: Emergency stop active, ignoring speed command");
        return;
    }
    
    currentSpeed = constrain(speed, MOTOR_MIN_SPEED, MOTOR_MAX_SPEED);
    applyOutput();
}

void MotorController::setSpeedPercent(float percent) {
    percent = constrain(percent, 0.0f, 100.0f);
    uint8_t speed = (uint8_t)((percent / 100.0f) * 255);
    setSpeed(speed);
}

void MotorController::setDirection(MotorDirection dir) {
    if (emergencyStopActive) {
        Serial.println("[MOTOR] WARNING: Emergency stop active, ignoring direction command");
        return;
    }
    
    currentDirection = dir;
    applyOutput();
}

void MotorController::stop() {
    ramping = false;
    currentSpeed = 0;
    applyOutput();
}

void MotorController::emergencyStop() {
    Serial.println("[MOTOR] !!! EMERGENCY STOP ACTIVATED !!!");
    
    // Immediately stop motor
    currentSpeed = 0;
    emergencyStopActive = true;
    ramping = false;
    
    // Hard brake
    digitalWrite(PIN_MOTOR_IN1, HIGH);
    digitalWrite(PIN_MOTOR_IN2, HIGH);
    ledcWrite(MOTOR_PWM_CHANNEL, 255);  // Full power for braking
    
    delay(100);  // Brief brake pulse
    
    // Then fully stop
    digitalWrite(PIN_MOTOR_IN1, LOW);
    digitalWrite(PIN_MOTOR_IN2, LOW);
    ledcWrite(MOTOR_PWM_CHANNEL, 0);
}

void MotorController::brake() {
    // Dynamic braking - short motor terminals
    digitalWrite(PIN_MOTOR_IN1, HIGH);
    digitalWrite(PIN_MOTOR_IN2, HIGH);
    ledcWrite(MOTOR_PWM_CHANNEL, 255);
    
    currentSpeed = 0;
    ramping = false;
}

void MotorController::resetEmergencyStop() {
    if (!emergencyStopActive) return;
    
    Serial.println("[MOTOR] Emergency stop reset");
    emergencyStopActive = false;
    
    // Ensure motor is stopped
    stop();
}

void MotorController::rampToSpeed(uint8_t targetSpeed, unsigned long rampTimeMs) {
    if (emergencyStopActive) {
        Serial.println("[MOTOR] WARNING: Emergency stop active, ignoring ramp command");
        return;
    }
    
    rampStartSpeed = currentSpeed;
    rampTargetSpeed = constrain(targetSpeed, MOTOR_MIN_SPEED, MOTOR_MAX_SPEED);
    rampStartTime = millis();
    rampDuration = rampTimeMs;
    ramping = true;
    
    Serial.printf("[MOTOR] Ramping from %d to %d over %lu ms\n",
        rampStartSpeed, rampTargetSpeed, rampTimeMs);
}

void MotorController::updateRamp() {
    if (!ramping || emergencyStopActive) return;
    
    unsigned long elapsed = millis() - rampStartTime;
    
    if (elapsed >= rampDuration) {
        // Ramp complete
        currentSpeed = rampTargetSpeed;
        ramping = false;
        Serial.printf("[MOTOR] Ramp complete, speed: %d\n", currentSpeed);
    } else {
        // Interpolate speed
        float progress = (float)elapsed / rampDuration;
        int16_t speedDiff = (int16_t)rampTargetSpeed - (int16_t)rampStartSpeed;
        currentSpeed = rampStartSpeed + (uint8_t)(progress * speedDiff);
    }
    
    applyOutput();
}

void MotorController::applyOutput() {
    if (emergencyStopActive) {
        digitalWrite(PIN_MOTOR_IN1, LOW);
        digitalWrite(PIN_MOTOR_IN2, LOW);
        ledcWrite(MOTOR_PWM_CHANNEL, 0);
        return;
    }
    
    // Set PWM duty cycle
    ledcWrite(MOTOR_PWM_CHANNEL, currentSpeed);
    
    // Set direction
    switch (currentDirection) {
        case MOTOR_FORWARD:
            digitalWrite(PIN_MOTOR_IN1, HIGH);
            digitalWrite(PIN_MOTOR_IN2, LOW);
            break;
            
        case MOTOR_REVERSE:
            digitalWrite(PIN_MOTOR_IN1, LOW);
            digitalWrite(PIN_MOTOR_IN2, HIGH);
            break;
            
        case MOTOR_BRAKE:
            digitalWrite(PIN_MOTOR_IN1, HIGH);
            digitalWrite(PIN_MOTOR_IN2, HIGH);
            break;
    }
}
