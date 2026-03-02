/**
 * Protection Layers Module - Header
 * 3-Layer Defense in Depth Architecture
 * With ISO 10816-1 Baseline Verification & Current Protection
 */

#ifndef PROTECTION_LAYERS_H
#define PROTECTION_LAYERS_H

#include <Arduino.h>
#include "config.h"
#include "sensors.h"
#include "ai_inference.h"

// ISO 10816-1 Vibration Zone Classification
enum ISOZone {
    ISO_ZONE_A,  // Good - newly commissioned / excellent
    ISO_ZONE_B,  // Satisfactory - long-term operation OK
    ISO_ZONE_C,  // Unsatisfactory - needs maintenance
    ISO_ZONE_D   // Unacceptable - immediate action required
};

// Current check result
struct CurrentCheckResult {
    bool overcurrent;       // Short-circuit / overcurrent detected
    bool undercurrent;      // Open-circuit detected (no current when motor running)
    float currentValue;     // Actual current reading
    String message;
};

// Protection layer results
struct Layer2Result {  // Hard Safety Net
    bool triggered;
    float vibrationValue;
    float limit;
    bool overcurrentTriggered;  // NEW: current-based critical fault
    float currentValue;
    String message;
};

struct Layer15Result {  // Degradation Index
    float degradationPercent;
    float currentVibration;
    float baselineVibration;
    float isoLimit;
    ProtectionStatus status;
    String message;
};

struct Layer1Result {  // AI Brain
    bool anomalyDetected;
    float reconstructionError;
    float confidence;
    float expectedVibration;
    float actualVibration;
    ProtectionStatus status;
    String message;
};

// Tracked anomaly event (sensor-signature identity — IoU analogy)
// Each event has a "fingerprint" in normalized (V, I, Vib) space.
// If a new reading's fingerprint is close to an existing event, it's the SAME event.
struct TrackedEvent {
    uint16_t id;               // Unique event ID
    float sigVoltage;          // Signature: normalized voltage
    float sigVibration;        // Signature: normalized vibration  
    float sigCurrent;          // Signature: normalized current
    unsigned long lastSeen;    // Last time this event was matched (ms)
    bool active;               // Slot in use?
};

// Combined protection status
struct ProtectionResult {
    SystemState systemState;
    ProtectionStatus overallStatus;
    Layer2Result layer2;
    Layer15Result layer15;
    Layer1Result layer1;
    CurrentCheckResult currentCheck;
    unsigned long timestamp;
    String statusMessage;
};

class ProtectionManager {
public:
    ProtectionManager();
    
    // Initialization
    void begin();
    
    // Calibration
    void setBaseline(float baselineVibration);
    float getBaseline() const { return baseline; }
    
    // ISO 10816-1 Baseline Verification
    // Cross-checks the DAE's learned baseline against ISO standards
    ISOZone validateBaselineISO(float baselineVibration);
    static ISOZone getISOZone(float vibration);
    static const char* getISOZoneString(ISOZone zone);
    
    // Main evaluation (call each cycle)
    ProtectionResult evaluate(const SensorData& sensorData, const AIResult& aiResult, bool motorRunning);
    
    // Individual layer checks
    Layer2Result checkLayer2(float vibration, float current);
    Layer15Result checkLayer15(float vibration);
    Layer1Result checkLayer1(const AIResult& aiResult);
    CurrentCheckResult checkCurrent(float current, bool motorRunning);
    
    // Status helpers
    static const char* getStatusString(ProtectionStatus status);
    static const char* getStateString(SystemState state);
    
    // Configuration
    void setISOLimit(float limit) { isoLimit = limit; }
    float getISOLimit() const { return isoLimit; }
    bool isUncertainPatternDetected() const { return uncertainPatternActive; }
    int getUncertainCount() const { return uncertainCount; }
    int getUniqueEventCount() const { return countActiveEvents(); }
    
private:
    float baseline;
    float isoLimit;
    bool initialized;
    bool baselineISOVerified;
    ISOZone baselineISOZone;
    
    // Smoothing for degradation calculation
    float degradationEMA;
    const float emaAlpha = 0.1f;  // Exponential moving average factor
    
    // Sliding window counter for uncertain zone
    int uncertainCount;                    // Unique events in current window
    unsigned long uncertainWindowStart;    // Window start timestamp
    bool uncertainPatternActive;           // True when pattern threshold exceeded
    
    // Event Identity Tracker (Sensor-Signature IoU)
    TrackedEvent trackedEvents[EVENT_MAX_TRACKED];  // Active event slots
    uint16_t nextEventId;                            // Next ID to assign
    
    // Event tracking helpers
    int findMatchingEvent(float normV, float normVib, float normI) const;
    void registerOrUpdateEvent(float normV, float normVib, float normI);
    void expireStaleEvents(unsigned long now);
    int countActiveEvents() const;
};

// Global protection manager instance
extern ProtectionManager protection;

#endif // PROTECTION_LAYERS_H
