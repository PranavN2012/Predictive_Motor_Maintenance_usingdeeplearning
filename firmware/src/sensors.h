/**
 * Sensor Reading Module - Header
 * MPU-6050 Vibration, ACS712 Current, Voltage Divider
 */

#ifndef SENSORS_H
#define SENSORS_H

#include <Arduino.h>
#include <Wire.h>
#include <MPU6050.h>
#include "config.h"

// Sensor data structure
struct SensorData {
    float voltage;      // Motor voltage (V)
    float current;      // Motor current (A)
    float vibration;    // Vibration magnitude (mm/s)
    float accelX;       // Raw accelerometer X
    float accelY;       // Raw accelerometer Y
    float accelZ;       // Raw accelerometer Z
    unsigned long timestamp;
};

// Calibration data structure
struct CalibrationData {
    float voltageMax;
    float vibrationBaseline;  // Day 1 baseline
    float vibrationMax;
    float currentMax;
    float vibrationStdDev;    // Standard deviation for outlier detection
    bool isCalibrated;
};

// Data cleaning configuration
#define FILTER_ALPHA 0.2f           // Exponential moving average factor (lower = smoother)
#define OUTLIER_THRESHOLD 3.0f      // Reject samples > 3 std deviations
#define WARMUP_SAMPLES 600          // Ignore first 30 seconds (20Hz * 30s)
#define CAL_BUFFER_SIZE 100         // Rolling buffer for statistics

class SensorManager {
public:
    SensorManager();
    
    // Initialization
    bool begin();
    
    // Calibration
    void startCalibration();
    void updateCalibration(float motorSpeed);  // 0.0 - 1.0
    void finishCalibration();
    CalibrationData getCalibration() const { return calibration; }
    void setCalibration(const CalibrationData& cal) { calibration = cal; }
    
    // Reading
    SensorData read();
    SensorData readNormalized();  // Returns 0-1 normalized values
    
    // Getters
    float getVoltage() const { return lastReading.voltage; }
    float getCurrent() const { return lastReading.current; }
    float getVibration() const { return lastReading.vibration; }
    bool isReady() const { return initialized; }
    
private:
    MPU6050 mpu;
    SensorData lastReading;
    CalibrationData calibration;
    bool initialized;
    bool calibrating;
    
    // Calibration accumulators
    float calVibMax;
    float calVibMin;
    float calVoltMax;
    float calVibSum;           // For mean calculation
    float calVibSqSum;         // For std dev calculation
    int calSampleCount;
    int calValidSamples;       // Samples after warmup
    
    // Data cleaning filters
    float filteredVoltage;
    float filteredVibration;
    float filteredCurrent;
    float vibrationBuffer[CAL_BUFFER_SIZE];  // Rolling buffer
    int bufferIndex;
    
    // Internal methods
    float readVoltage();
    float readCurrent();
    float readVibrationMagnitude();
    void updateMPU();
    
    // Data cleaning methods
    float applyEMAFilter(float newValue, float prevFiltered);
    bool isOutlier(float value, float mean, float stdDev);
    float calculateMean(float* buffer, int count);
    float calculateStdDev(float* buffer, int count, float mean);
};

// Global sensor manager instance
extern SensorManager sensors;

#endif // SENSORS_H
