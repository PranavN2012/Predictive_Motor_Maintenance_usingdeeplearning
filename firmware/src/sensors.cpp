/**
 * Sensor Reading Module - Implementation
 * MPU-6050 Vibration, ACS712 Current, Voltage Divider
 */

#include "sensors.h"
#include <math.h>

// MPU6050 configuration constants (defined here for library compatibility)
#ifndef MPU6050_ACCEL_FS_2
#define MPU6050_ACCEL_FS_2 0
#endif
#ifndef MPU6050_DLPF_BW_42
#define MPU6050_DLPF_BW_42 3
#endif

// Global instance
SensorManager sensors;

SensorManager::SensorManager() :
    initialized(false),
    calibrating(false),
    calVibMax(0),
    calVibMin(999),
    calVoltMax(0),
    calVibSum(0),
    calVibSqSum(0),
    calSampleCount(0),
    calValidSamples(0),
    filteredVoltage(0),
    filteredVibration(0),
    filteredCurrent(0),
    bufferIndex(0)
{
    // Initialize calibration with defaults
    calibration.voltageMax = 5.0f;
    calibration.vibrationBaseline = 0.5f;
    calibration.vibrationMax = 3.0f;
    calibration.currentMax = 5.0f;
    calibration.vibrationStdDev = 0.5f;
    calibration.isCalibrated = false;
    
    // Zero out last reading and buffer
    memset(&lastReading, 0, sizeof(SensorData));
    memset(vibrationBuffer, 0, sizeof(vibrationBuffer));
}

bool SensorManager::begin() {
    Serial.println("[SENSORS] Initializing...");
    
    // Initialize I2C
    Wire.begin(I2C_SDA, I2C_SCL);
    Wire.setClock(400000);  // 400kHz I2C
    
    // Initialize MPU-6050
    mpu.initialize();
    
    if (!mpu.testConnection()) {
        Serial.println("[SENSORS] ERROR: MPU-6050 not found!");
        return false;
    }
    
    // Configure MPU-6050 for vibration sensing
    mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_2);  // ±2g for high sensitivity
    mpu.setDLPFMode(MPU6050_DLPF_BW_42);  // Low pass filter
    
    // Configure ADC for analog sensors
    analogReadResolution(12);  // 12-bit ADC
    analogSetAttenuation(ADC_11db);  // Full range
    
    // Verify analog pins
    pinMode(PIN_CURRENT_SENSOR, INPUT);
    pinMode(PIN_VOLTAGE_SENSOR, INPUT);
    
    initialized = true;
    Serial.println("[SENSORS] Initialization complete!");
    Serial.printf("[SENSORS] MPU-6050: OK, ADC: OK\n");
    
    return true;
}

void SensorManager::startCalibration() {
    Serial.println("[SENSORS] Starting calibration with data cleaning...");
    Serial.println("[SENSORS] Warmup period: 30 seconds (data will be discarded)");
    calibrating = true;
    calVibMax = 0;
    calVibMin = 999;
    calVoltMax = 0;
    calVibSum = 0;
    calVibSqSum = 0;
    calSampleCount = 0;
    calValidSamples = 0;
    bufferIndex = 0;
    memset(vibrationBuffer, 0, sizeof(vibrationBuffer));
}

void SensorManager::updateCalibration(float motorSpeed) {
    if (!calibrating) return;
    
    // Read current values
    SensorData data = read();
    calSampleCount++;
    
    // Skip warmup period (first 30 seconds)
    if (calSampleCount < WARMUP_SAMPLES) {
        if (calSampleCount % 200 == 0) {
            int remainingSec = (WARMUP_SAMPLES - calSampleCount) / 20;
            Serial.printf("[CAL] Warmup: %d seconds remaining...\\n", remainingSec);
        }
        return;
    }
    
    // Apply EMA filter to smooth data
    filteredVibration = applyEMAFilter(data.vibration, filteredVibration);
    filteredVoltage = applyEMAFilter(data.voltage, filteredVoltage);
    
    // Check for outliers (only after we have enough samples)
    if (calValidSamples > CAL_BUFFER_SIZE) {
        float bufferMean = calculateMean(vibrationBuffer, CAL_BUFFER_SIZE);
        float bufferStdDev = calculateStdDev(vibrationBuffer, CAL_BUFFER_SIZE, bufferMean);
        
        if (isOutlier(data.vibration, bufferMean, bufferStdDev)) {
            // Skip this sample - it's an outlier
            return;
        }
    }
    
    // Store in rolling buffer
    vibrationBuffer[bufferIndex] = filteredVibration;
    bufferIndex = (bufferIndex + 1) % CAL_BUFFER_SIZE;
    
    // Track extremes and accumulate for statistics
    if (filteredVibration > calVibMax) calVibMax = filteredVibration;
    if (filteredVibration < calVibMin && filteredVibration > 0.01f) calVibMin = filteredVibration;
    if (filteredVoltage > calVoltMax) calVoltMax = filteredVoltage;
    
    // Accumulate for mean/stdDev calculation
    calVibSum += filteredVibration;
    calVibSqSum += filteredVibration * filteredVibration;
    calValidSamples++;
    
    // Progress output (every 2 seconds)
    if (calValidSamples % 40 == 0) {
        Serial.printf("[CAL] Valid: %d | Speed: %.0f%% | Vib: %.3f (filtered) | Volt: %.2f\\n",
            calValidSamples, motorSpeed * 100, filteredVibration, filteredVoltage);
    }
}

void SensorManager::finishCalibration() {
    if (!calibrating) return;
    
    calibrating = false;
    
    // Calculate mean and standard deviation from valid samples
    float vibMean = calValidSamples > 0 ? calVibSum / calValidSamples : 0.5f;
    float vibVariance = calValidSamples > 1 ? 
        (calVibSqSum - (calVibSum * calVibSum / calValidSamples)) / (calValidSamples - 1) : 0.1f;
    float vibStdDev = sqrt(fabs(vibVariance));
    
    // Set calibration values
    calibration.voltageMax = calVoltMax > 0 ? calVoltMax : 5.0f;
    calibration.vibrationBaseline = vibMean;
    calibration.vibrationMax = calVibMax > 0 ? calVibMax : 3.0f;
    calibration.vibrationStdDev = vibStdDev > 0 ? vibStdDev : 0.5f;
    calibration.isCalibrated = true;
    
    Serial.println("[SENSORS] ════════════════════════════════════════");
    Serial.println("[SENSORS] Calibration Complete with Data Cleaning!");
    Serial.printf("[SENSORS] Total samples: %d\n", calSampleCount);
    Serial.printf("[SENSORS] Valid samples (after warmup): %d\n", calValidSamples);
    Serial.printf("[SENSORS] Voltage Max: %.2f V\n", calibration.voltageMax);
    Serial.printf("[SENSORS] Vibration Mean: %.3f mm/s\n", vibMean);
    Serial.printf("[SENSORS] Vibration StdDev: %.3f mm/s\n", vibStdDev);
    Serial.printf("[SENSORS] Vibration Max: %.3f mm/s\n", calibration.vibrationMax);
    Serial.printf("[SENSORS] Outlier threshold: %.3f mm/s\n", vibMean + OUTLIER_THRESHOLD * vibStdDev);
    Serial.println("[SENSORS] ════════════════════════════════════════");
}

SensorData SensorManager::read() {
    SensorData data;
    data.timestamp = millis();
    
    // Read all sensors
    updateMPU();
    data.accelX = lastReading.accelX;
    data.accelY = lastReading.accelY;
    data.accelZ = lastReading.accelZ;
    data.vibration = readVibrationMagnitude();
    data.voltage = readVoltage();
    data.current = readCurrent();
    
    lastReading = data;
    return data;
}

SensorData SensorManager::readNormalized() {
    SensorData raw = read();
    SensorData normalized;
    
    normalized.timestamp = raw.timestamp;
    
    // Normalize voltage (0-1)
    normalized.voltage = raw.voltage / calibration.voltageMax;
    normalized.voltage = constrain(normalized.voltage, 0.0f, 1.0f);
    
    // Normalize vibration (0-1)
    normalized.vibration = raw.vibration / calibration.vibrationMax;
    normalized.vibration = constrain(normalized.vibration, 0.0f, 1.0f);
    
    // Normalize current (0-1)
    normalized.current = raw.current / calibration.currentMax;
    normalized.current = constrain(normalized.current, 0.0f, 1.0f);
    
    // Keep raw accel values
    normalized.accelX = raw.accelX;
    normalized.accelY = raw.accelY;
    normalized.accelZ = raw.accelZ;
    
    return normalized;
}

float SensorManager::readVoltage() {
    // Read ADC value
    int adcValue = analogRead(PIN_VOLTAGE_SENSOR);
    
    // Convert to voltage (3.3V reference, 12-bit ADC)
    float adcVoltage = (adcValue / ADC_RESOLUTION) * ADC_REFERENCE_VOLTAGE;
    
    // Apply voltage divider ratio to get actual motor voltage
    float motorVoltage = adcVoltage * VOLTAGE_DIVIDER_RATIO;
    
    return motorVoltage;
}

float SensorManager::readCurrent() {
    // Read ADC value (average of multiple samples for stability)
    long adcSum = 0;
    const int samples = 10;
    
    for (int i = 0; i < samples; i++) {
        adcSum += analogRead(PIN_CURRENT_SENSOR);
        delayMicroseconds(100);
    }
    
    float adcValue = adcSum / (float)samples;
    
    // Convert to voltage
    float adcVoltage = (adcValue / ADC_RESOLUTION) * ADC_REFERENCE_VOLTAGE;
    
    // ACS712: Vout = 2.5V + (Current * Sensitivity)
    // Current = (Vout - 2.5V) / Sensitivity
    float current = (adcVoltage - ACS712_ZERO_CURRENT_VOLTAGE) / ACS712_SENSITIVITY;
    
    // Return absolute value (direction doesn't matter for monitoring)
    return fabs(current);
}

void SensorManager::updateMPU() {
    int16_t ax, ay, az;
    mpu.getAcceleration(&ax, &ay, &az);
    
    // Convert to g's
    lastReading.accelX = ax / MPU6050_ACCEL_SCALE;
    lastReading.accelY = ay / MPU6050_ACCEL_SCALE;
    lastReading.accelZ = az / MPU6050_ACCEL_SCALE;
}

float SensorManager::readVibrationMagnitude() {
    // Calculate vibration magnitude from accelerometer
    // Using RMS of high-frequency acceleration components
    
    // Get current acceleration
    float ax = lastReading.accelX;
    float ay = lastReading.accelY;
    float az = lastReading.accelZ;
    
    // Remove gravity (assuming Z is up)
    // For a more robust solution, use a high-pass filter
    az -= 1.0f;  // Remove 1g gravity component
    
    // Calculate magnitude
    float magnitude = sqrt(ax*ax + ay*ay + az*az);
    
    // Convert from g's to mm/s (approximate conversion for vibration)
    // Assuming typical motor vibration frequency of ~50Hz
    // v = a / (2 * pi * f) * 1000 mm/m * 9.81 m/s²
    const float FREQ_HZ = 50.0f;
    float velocity_mms = magnitude * 9810.0f / (2.0f * PI * FREQ_HZ);
    
    return velocity_mms;
}

// =============================================================================
// DATA CLEANING METHODS
// =============================================================================

float SensorManager::applyEMAFilter(float newValue, float prevFiltered) {
    // Exponential Moving Average filter
    // Lower FILTER_ALPHA = smoother but slower response
    // Higher FILTER_ALPHA = faster response but less noise reduction
    if (prevFiltered == 0) return newValue;  // First sample
    return FILTER_ALPHA * newValue + (1.0f - FILTER_ALPHA) * prevFiltered;
}

bool SensorManager::isOutlier(float value, float mean, float stdDev) {
    // Reject samples that are more than OUTLIER_THRESHOLD standard deviations from mean
    if (stdDev < 0.001f) return false;  // Avoid division issues
    float zScore = fabs(value - mean) / stdDev;
    return zScore > OUTLIER_THRESHOLD;
}

float SensorManager::calculateMean(float* buffer, int count) {
    if (count <= 0) return 0;
    float sum = 0;
    for (int i = 0; i < count; i++) {
        sum += buffer[i];
    }
    return sum / count;
}

float SensorManager::calculateStdDev(float* buffer, int count, float mean) {
    if (count <= 1) return 0;
    float sumSq = 0;
    for (int i = 0; i < count; i++) {
        float diff = buffer[i] - mean;
        sumSq += diff * diff;
    }
    return sqrt(sumSq / (count - 1));
}
