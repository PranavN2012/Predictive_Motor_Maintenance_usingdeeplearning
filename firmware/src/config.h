/**
 * Configuration Header
 * Context-Aware Predictive Maintenance System
 */

#ifndef CONFIG_H
#define CONFIG_H

// =============================================================================
// WiFi Configuration
// =============================================================================
#define WIFI_SSID "PredictiveMaintenance"
#define WIFI_PASSWORD "motor1234"
#define WIFI_AP_MODE true  // true = Access Point, false = Station mode

// Station mode credentials (if WIFI_AP_MODE is false)
#define WIFI_STA_SSID "YourNetworkSSID"
#define WIFI_STA_PASSWORD "YourNetworkPassword"

// =============================================================================
// Pin Definitions
// =============================================================================

// I2C for MPU-6050
#define I2C_SDA 21
#define I2C_SCL 22

// Analog Inputs
#define PIN_CURRENT_SENSOR 34  // ACS712
#define PIN_VOLTAGE_SENSOR 35  // Voltage Divider

// L298N Motor Driver
#define PIN_MOTOR_ENA 25  // PWM Speed Control
#define PIN_MOTOR_IN1 26  // Direction 1
#define PIN_MOTOR_IN2 27  // Direction 2

// =============================================================================
// Sensor Calibration
// =============================================================================

// ACS712 5A module: 185mV/A, 2.5V at 0A
#define ACS712_SENSITIVITY 0.185  // V/A
#define ACS712_ZERO_CURRENT_VOLTAGE 2.5  // V at 0A
#define ADC_REFERENCE_VOLTAGE 3.3
#define ADC_RESOLUTION 4095.0

// Voltage Divider: 0-25V input mapped to 0-3.3V
#define VOLTAGE_DIVIDER_RATIO 7.576  // (25V / 3.3V)

// MPU-6050 Accelerometer
#define MPU6050_ACCEL_SCALE 16384.0  // LSB/g for ±2g range

// =============================================================================
// Safety Thresholds (3-Layer Protection)
// =============================================================================

// Layer 2: Hard Safety Cutoff (ISO 10816-3)
#define ISO_VIBRATION_LIMIT 4.5  // mm/s RMS - CRITICAL threshold (emergency stop)

// ISO 10816-1 Class I Vibration Severity Zones (small motors ≤15kW)
// Used to VERIFY the DAE's learned baseline during calibration
#define ISO_ZONE_A_LIMIT   0.71  // mm/s RMS - Good (newly commissioned, excellent)
#define ISO_ZONE_B_LIMIT   1.80  // mm/s RMS - Satisfactory (normal long-term operation)
#define ISO_ZONE_C_LIMIT   4.50  // mm/s RMS - Unsatisfactory (motor degraded)
// Zone D = anything > ISO_ZONE_C_LIMIT (unacceptable, immediate shutdown)

// Current Protection (ACS712 5A module)
#define CURRENT_OVERCURRENT_LIMIT  4.0   // A - Short-circuit / overcurrent threshold
#define CURRENT_UNDERCURRENT_LIMIT 0.05  // A - Open-circuit detection (when motor running)
#define CURRENT_MAX_EXPECTED       5.0   // A - ACS712 5A module max range

// Layer 1.5: Degradation Warning Thresholds
#define DEGRADATION_WARNING 50.0   // % - Yellow warning
#define DEGRADATION_CRITICAL 80.0  // % - Red warning

// Layer 1: AI Anomaly Detection — Two-Threshold System
// Below LOW = NORMAL, Above HIGH = ANOMALY, Between = UNCERTAIN (flag)
#define AI_THRESHOLD_LOW  0.003     // 90th percentile — below = confident NORMAL
#define AI_THRESHOLD_HIGH 0.012     // 99th percentile — above = confident ANOMALY
#define AI_CONFIDENCE_THRESHOLD 0.85  // 85% confidence minimum

// Layer 2: V/I Ratio Physics Check (learned 3-sigma bounds)
// V/I ratio outside this range = physics-impossible state → fault
#define VI_RATIO_LOW   0.5    // Minimum expected V/I ratio (normalized)
#define VI_RATIO_HIGH  4.5    // Maximum expected V/I ratio (normalized)

// Uncertain Zone Sliding Window
// Only alert operator when uncertain readings form a PATTERN, not individually
#define UNCERTAIN_WINDOW_MS     60000  // 60-second sliding window
#define UNCERTAIN_ALERT_THRESHOLD  5   // Alert if >5 unique EVENTS in window (was 50 raw readings)

// Sensor-Signature Event Identity Tracking (IoU analogy for sensor space)
// Instead of counting raw readings, we track UNIQUE anomaly events.
// Two readings with similar sensor signatures = same event, not two events.
// "IoU" here = Euclidean distance in normalized (V, I, Vib) space.
#define EVENT_SIGNATURE_THRESHOLD  0.15   // Normalized distance below which = same event
#define EVENT_MAX_TRACKED          8      // Max concurrent events tracked (RAM: ~36 bytes each)
#define EVENT_STALE_TIMEOUT_MS     10000  // Forget event if not seen for 10 seconds

// Normalization constants for event signature comparison
#define VIBRATION_MAX              10.0   // mm/s - max vibration range for normalization

// =============================================================================
// Timing Configuration
// =============================================================================

#define SENSOR_READ_INTERVAL_MS 50      // 20 Hz sampling
#define AI_INFERENCE_INTERVAL_MS 100    // 10 Hz inference
#define WEBSOCKET_UPDATE_INTERVAL_MS 200 // 5 Hz dashboard update
#define CALIBRATION_SWEEP_TIME_MS 300000  // 5 minutes for thorough profiling

// =============================================================================
// Motor Control
// =============================================================================

#define MOTOR_PWM_FREQUENCY 5000  // 5 kHz PWM
#define MOTOR_PWM_CHANNEL 0
#define MOTOR_PWM_RESOLUTION 8    // 8-bit (0-255)

#define MOTOR_MIN_SPEED 0
#define MOTOR_MAX_SPEED 255

// =============================================================================
// System States
// =============================================================================

enum SystemState {
    STATE_INITIALIZING,
    STATE_CALIBRATING,
    STATE_RUNNING,
    STATE_WARNING,
    STATE_CRITICAL,
    STATE_STOPPED
};

enum ProtectionStatus {
    STATUS_OPTIMAL,
    STATUS_DEGRADED,
    STATUS_ANOMALY,
    STATUS_CRITICAL_FAULT
};

#endif // CONFIG_H
