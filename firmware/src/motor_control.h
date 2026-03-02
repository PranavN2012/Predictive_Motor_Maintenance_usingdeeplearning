/**
 * Motor Control Module - Header
 * L298N H-Bridge Driver Interface
 */

#ifndef MOTOR_CONTROL_H
#define MOTOR_CONTROL_H

#include <Arduino.h>
#include "config.h"

enum MotorDirection {
    MOTOR_FORWARD,
    MOTOR_REVERSE,
    MOTOR_BRAKE
};

class MotorController {
public:
    MotorController();
    
    // Initialization
    void begin();
    
    // Control
    void setSpeed(uint8_t speed);  // 0-255
    void setSpeedPercent(float percent);  // 0.0-100.0
    void setDirection(MotorDirection dir);
    void stop();
    void emergencyStop();
    void brake();
    
    // Status
    uint8_t getSpeed() const { return currentSpeed; }
    float getSpeedPercent() const { return (currentSpeed / 255.0f) * 100.0f; }
    MotorDirection getDirection() const { return currentDirection; }
    bool isRunning() const { return currentSpeed > 0; }
    bool isEmergencyStopped() const { return emergencyStopActive; }
    
    // Ramp control (for smooth speed changes)
    void rampToSpeed(uint8_t targetSpeed, unsigned long rampTimeMs);
    void updateRamp();  // Call in loop for smooth ramping
    
    // Reset emergency stop (requires manual acknowledgment)
    void resetEmergencyStop();
    
private:
    uint8_t currentSpeed;
    MotorDirection currentDirection;
    bool emergencyStopActive;
    
    // Ramping state
    bool ramping;
    uint8_t rampStartSpeed;
    uint8_t rampTargetSpeed;
    unsigned long rampStartTime;
    unsigned long rampDuration;
    
    void applyOutput();
};

// Global motor controller instance
extern MotorController motor;

#endif // MOTOR_CONTROL_H
