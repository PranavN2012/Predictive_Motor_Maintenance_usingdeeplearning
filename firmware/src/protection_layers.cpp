/**
 * Protection Layers Module - Implementation
 * 3-Layer Defense in Depth Architecture
 * With ISO 10816-1 Baseline Verification & Current Protection
 */

#include "protection_layers.h"
#include <cmath>

// Global instance
ProtectionManager protection;

ProtectionManager::ProtectionManager() :
    baseline(0.5f),
    isoLimit(ISO_VIBRATION_LIMIT),
    initialized(false),
    baselineISOVerified(false),
    baselineISOZone(ISO_ZONE_A),
    degradationEMA(0.0f),
    uncertainCount(0),
    uncertainWindowStart(0),
    uncertainPatternActive(false),
    nextEventId(1)
{
    // Initialize all event slots as inactive
    for (int i = 0; i < EVENT_MAX_TRACKED; i++) {
        trackedEvents[i].active = false;
        trackedEvents[i].id = 0;
    }
}

void ProtectionManager::begin() {
    Serial.println("[PROTECTION] Initializing 3-Layer Protection...");
    Serial.printf("[PROTECTION] ISO Hard Limit (Layer 2): %.2f mm/s\n", isoLimit);
    Serial.printf("[PROTECTION] Overcurrent Limit: %.2f A\n", CURRENT_OVERCURRENT_LIMIT);
    Serial.printf("[PROTECTION] Baseline: %.3f mm/s (will be set during calibration)\n", baseline);
    initialized = true;
    Serial.println("[PROTECTION] Initialization complete!");
}

void ProtectionManager::setBaseline(float baselineVibration) {
    baseline = baselineVibration;
    degradationEMA = 0.0f;  // Reset EMA
    Serial.printf("[PROTECTION] Baseline set to: %.4f mm/s\n", baseline);
}

// =============================================================================
// ISO 10816-1 BASELINE VERIFICATION
// Cross-checks the DAE's learned baseline against ISO severity zones
// =============================================================================

ISOZone ProtectionManager::getISOZone(float vibration) {
    if (vibration <= ISO_ZONE_A_LIMIT) return ISO_ZONE_A;
    if (vibration <= ISO_ZONE_B_LIMIT) return ISO_ZONE_B;
    if (vibration <= ISO_ZONE_C_LIMIT) return ISO_ZONE_C;
    return ISO_ZONE_D;
}

const char* ProtectionManager::getISOZoneString(ISOZone zone) {
    switch (zone) {
        case ISO_ZONE_A: return "A (Good)";
        case ISO_ZONE_B: return "B (Satisfactory)";
        case ISO_ZONE_C: return "C (Unsatisfactory)";
        case ISO_ZONE_D: return "D (Unacceptable)";
        default: return "Unknown";
    }
}

ISOZone ProtectionManager::validateBaselineISO(float baselineVibration) {
    ISOZone zone = getISOZone(baselineVibration);
    baselineISOZone = zone;
    
    Serial.println();
    Serial.println("[ISO] ══════════════════════════════════════════════");
    Serial.println("[ISO] ISO 10816-1 Class I Baseline Verification");
    Serial.println("[ISO] ══════════════════════════════════════════════");
    Serial.printf("[ISO] DAE Baseline: %.3f mm/s\n", baselineVibration);
    Serial.printf("[ISO] ISO Zone: %s\n", getISOZoneString(zone));
    
    switch (zone) {
        case ISO_ZONE_A:
            Serial.println("[ISO] ✅ VERIFIED — Motor in excellent condition");
            Serial.printf("[ISO]    Baseline %.3f ≤ %.2f mm/s (Zone A limit)\n", 
                         baselineVibration, ISO_ZONE_A_LIMIT);
            baselineISOVerified = true;
            break;
            
        case ISO_ZONE_B:
            Serial.println("[ISO] ✅ VERIFIED — Motor within normal ISO range");
            Serial.printf("[ISO]    Baseline %.3f ≤ %.2f mm/s (Zone B limit)\n", 
                         baselineVibration, ISO_ZONE_B_LIMIT);
            baselineISOVerified = true;
            break;
            
        case ISO_ZONE_C:
            Serial.println("[ISO] ⚠️  WARNING — Motor 'normal' is already DEGRADED per ISO!");
            Serial.printf("[ISO]    Baseline %.3f > %.2f mm/s (Zone B limit)\n", 
                         baselineVibration, ISO_ZONE_B_LIMIT);
            Serial.println("[ISO]    Calibration accepted but motor may need maintenance");
            baselineISOVerified = true;  // Accept but warn
            break;
            
        case ISO_ZONE_D:
            Serial.println("[ISO] ❌ REJECTED — Baseline EXCEEDS ISO critical limit!");
            Serial.printf("[ISO]    Baseline %.3f > %.2f mm/s (Zone C limit)\n", 
                         baselineVibration, ISO_ZONE_C_LIMIT);
            Serial.println("[ISO]    Motor is in danger zone — calibration UNTRUSTED!");
            baselineISOVerified = false;  // Reject calibration
            break;
    }
    
    Serial.println("[ISO] ══════════════════════════════════════════════");
    Serial.println();
    
    return zone;
}

// =============================================================================
// CURRENT CHECK
// =============================================================================

CurrentCheckResult ProtectionManager::checkCurrent(float current, bool motorRunning) {
    CurrentCheckResult result;
    result.currentValue = current;
    result.overcurrent = false;
    result.undercurrent = false;
    
    // Overcurrent / short-circuit detection
    if (current > CURRENT_OVERCURRENT_LIMIT) {
        result.overcurrent = true;
        result.message = String("OVERCURRENT: ") + String(current, 2) + 
                         "A exceeds " + String(CURRENT_OVERCURRENT_LIMIT, 1) + "A limit";
    }
    // Undercurrent / open-circuit detection (only when motor should be running)
    else if (motorRunning && current < CURRENT_UNDERCURRENT_LIMIT) {
        result.undercurrent = true;
        result.message = String("UNDERCURRENT: ") + String(current, 3) + 
                         "A below " + String(CURRENT_UNDERCURRENT_LIMIT, 2) + "A (open circuit?)";
    }
    else {
        result.message = String("Current: ") + String(current, 2) + "A OK";
    }
    
    return result;
}

// =============================================================================
// MAIN EVALUATION
// =============================================================================

ProtectionResult ProtectionManager::evaluate(const SensorData& sensorData, const AIResult& aiResult, bool motorRunning) {
    ProtectionResult result;
    result.timestamp = millis();
    
    // Check all layers
    result.layer2 = checkLayer2(sensorData.vibration, sensorData.current);
    result.layer15 = checkLayer15(sensorData.vibration);
    result.layer1 = checkLayer1(aiResult);
    result.currentCheck = checkCurrent(sensorData.current, motorRunning);
    
    // =========================================================================
    // Sensor-Signature Event Identity Tracking (IoU for Sensor Space)
    // =========================================================================
    // Instead of counting raw uncertain readings (which flood the counter),
    // we track UNIQUE anomaly events by their sensor fingerprint.
    // Same fingerprint = same event = count it ONCE.
    // =========================================================================
    unsigned long now = millis();
    
    // Reset window if expired — clear all tracked events too
    if (now - uncertainWindowStart > UNCERTAIN_WINDOW_MS) {
        uncertainCount = 0;
        uncertainWindowStart = now;
        uncertainPatternActive = false;
        // Clear all tracked events for the new window
        for (int i = 0; i < EVENT_MAX_TRACKED; i++) {
            trackedEvents[i].active = false;
        }
        nextEventId = 1;  // Reset IDs for fresh window
    }
    
    // Expire stale events (not seen for EVENT_STALE_TIMEOUT_MS)
    expireStaleEvents(now);
    
    // Track uncertain readings by sensor signature
    if (result.layer1.status == STATUS_DEGRADED && !result.layer1.anomalyDetected) {
        // Normalize sensor values to [0,1] for fair distance comparison
        float normV   = sensorData.voltage / 25.0f;     // 0-25V range
        float normVib = sensorData.vibration / VIBRATION_MAX;
        float normI   = sensorData.current / CURRENT_MAX_EXPECTED;
        
        // Try to match against existing tracked events (IoU-style)
        registerOrUpdateEvent(normV, normVib, normI);
        
        // Count unique active events (not raw readings!)
        uncertainCount = countActiveEvents();
    }
    
    // Check if unique event count exceeds threshold
    if (uncertainCount > UNCERTAIN_ALERT_THRESHOLD) {
        uncertainPatternActive = true;
    }
    
    // =========================================================================
    // Determine overall status (most severe wins)
    // =========================================================================
    if (result.layer2.triggered || result.layer2.overcurrentTriggered) {
        result.systemState = STATE_CRITICAL;
        result.overallStatus = STATUS_CRITICAL_FAULT;
        result.statusMessage = "CRITICAL: " + result.layer2.message;
    } else if (result.currentCheck.overcurrent) {
        result.systemState = STATE_CRITICAL;
        result.overallStatus = STATUS_CRITICAL_FAULT;
        result.statusMessage = "CRITICAL: " + result.currentCheck.message;
    } else if (result.layer1.anomalyDetected) {
        // Confident anomaly (error > HIGH threshold) → immediate warning
        result.systemState = STATE_WARNING;
        result.overallStatus = STATUS_ANOMALY;
        result.statusMessage = "ANOMALY: " + result.layer1.message;
    } else if (result.currentCheck.undercurrent) {
        result.systemState = STATE_WARNING;
        result.overallStatus = STATUS_ANOMALY;
        result.statusMessage = "ANOMALY: " + result.currentCheck.message;
    } else if (uncertainPatternActive) {
        // Sustained pattern of DISTINCT uncertain events → escalate to warning
        result.systemState = STATE_WARNING;
        result.overallStatus = STATUS_DEGRADED;
        result.statusMessage = String("MULTI-EVENT PATTERN: ") + String(uncertainCount) + 
                               " unique events in 60s window — investigate motor";
    } else if (result.layer15.status == STATUS_DEGRADED) {
        result.systemState = STATE_WARNING;
        result.overallStatus = STATUS_DEGRADED;
        result.statusMessage = "DEGRADED: " + result.layer15.message;
    } else {
        result.systemState = STATE_RUNNING;
        result.overallStatus = STATUS_OPTIMAL;
        result.statusMessage = "OPTIMAL";
    }
    
    return result;
}

// =============================================================================
// LAYER 2: Hard Safety Cutoff (vibration + overcurrent)
// =============================================================================

Layer2Result ProtectionManager::checkLayer2(float vibration, float current) {
    Layer2Result result;
    result.vibrationValue = vibration;
    result.limit = isoLimit;
    result.currentValue = current;
    result.overcurrentTriggered = false;
    
    // Hard vibration cutoff check
    if (vibration > isoLimit) {
        result.triggered = true;
        result.message = String("Vibration ") + String(vibration, 2) + 
                         " exceeds ISO limit " + String(isoLimit, 2);
    }
    // Overcurrent critical check (short circuit protection)
    else if (current > CURRENT_OVERCURRENT_LIMIT) {
        result.triggered = false;
        result.overcurrentTriggered = true;
        result.message = String("Current ") + String(current, 2) + 
                         "A exceeds overcurrent limit " + String(CURRENT_OVERCURRENT_LIMIT, 1) + "A";
    }
    // V/I ratio physics check — catches impossible electrical states
    else if (current > 0.05f) {  // Need measurable current for ratio
        float viRatio = vibration > 0.01f ? (vibration / current) : 0.0f;
        // Use normalized values for comparison
        float vNorm = vibration / VIBRATION_MAX;
        float iNorm = current / CURRENT_MAX_EXPECTED;
        if (iNorm > 0.01f) {
            float ratio = vNorm / iNorm;
            if (ratio < VI_RATIO_LOW || ratio > VI_RATIO_HIGH) {
                result.triggered = false;
                result.overcurrentTriggered = true;  // Treated as critical physics violation
                result.message = String("V/I ratio ") + String(ratio, 2) + 
                                 " outside bounds [" + String(VI_RATIO_LOW, 1) + 
                                 "," + String(VI_RATIO_HIGH, 1) + "]";
            } else {
                result.triggered = false;
                result.message = "OK";
            }
        } else {
            result.triggered = false;
            result.message = "OK";
        }
    }
    else {
        result.triggered = false;
        result.message = "OK";
    }
    
    return result;
}

// =============================================================================
// LAYER 1.5: Degradation Index
// =============================================================================

Layer15Result ProtectionManager::checkLayer15(float vibration) {
    Layer15Result result;
    result.currentVibration = vibration;
    result.baselineVibration = baseline;
    result.isoLimit = isoLimit;
    
    // Calculate degradation percentage
    // Formula: ((Current - Baseline) / (ISO_Limit - Baseline)) * 100
    float range = isoLimit - baseline;
    if (range <= 0) {
        // Edge case: baseline >= ISO limit
        result.degradationPercent = vibration > baseline ? 100.0f : 0.0f;
    } else {
        float delta = vibration - baseline;
        result.degradationPercent = (delta / range) * 100.0f;
        result.degradationPercent = constrain(result.degradationPercent, 0.0f, 100.0f);
    }
    
    // Apply exponential moving average for smoothing
    degradationEMA = emaAlpha * result.degradationPercent + (1.0f - emaAlpha) * degradationEMA;
    result.degradationPercent = degradationEMA;
    
    // Determine status based on thresholds
    if (result.degradationPercent >= DEGRADATION_CRITICAL) {
        result.status = STATUS_CRITICAL_FAULT;
        result.message = String("Degradation CRITICAL: ") + String(result.degradationPercent, 1) + "%";
    } else if (result.degradationPercent >= DEGRADATION_WARNING) {
        result.status = STATUS_DEGRADED;
        result.message = String("Degradation WARNING: ") + String(result.degradationPercent, 1) + "%";
    } else {
        result.status = STATUS_OPTIMAL;
        result.message = String("Efficiency: ") + String(100.0f - result.degradationPercent, 1) + "%";
    }
    
    return result;
}

// =============================================================================
// LAYER 1: AI Anomaly Detection
// =============================================================================

Layer1Result ProtectionManager::checkLayer1(const AIResult& aiResult) {
    Layer1Result result;
    result.reconstructionError = aiResult.reconstructionError;
    result.confidence = aiResult.confidence;
    result.expectedVibration = aiResult.expectedVibration;
    result.actualVibration = aiResult.actualVibration;
    
    // Two-threshold system:
    // error < AI_THRESHOLD_LOW  → NORMAL (confident)
    // error > AI_THRESHOLD_HIGH → ANOMALY (confident)
    // between → UNCERTAIN (flag for review, don't alarm)
    
    if (aiResult.reconstructionError > AI_THRESHOLD_HIGH) {
        // Confident anomaly
        result.anomalyDetected = true;
        result.status = STATUS_ANOMALY;
        result.message = String("AI: ANOMALY (err: ") + 
                         String(aiResult.reconstructionError, 4) + 
                         ", conf: " + String(aiResult.confidence * 100, 1) + "%)";
    } else if (aiResult.reconstructionError > AI_THRESHOLD_LOW) {
        // Uncertain zone — flag but don't alarm
        result.anomalyDetected = false;  // Don't trigger alarm
        result.status = STATUS_DEGRADED;  // Use DEGRADED as "uncertain" indicator
        result.message = String("AI: UNCERTAIN (err: ") + 
                         String(aiResult.reconstructionError, 4) + 
                         " — flagged for review)";
    } else {
        // Confident normal
        result.anomalyDetected = false;
        result.status = STATUS_OPTIMAL;
        result.message = String("AI: NORMAL (conf: ") + String(aiResult.confidence * 100, 1) + "%)";
    }
    
    return result;
}

// =============================================================================
// STATUS HELPERS
// =============================================================================

const char* ProtectionManager::getStatusString(ProtectionStatus status) {
    switch (status) {
        case STATUS_OPTIMAL:        return "OPTIMAL";
        case STATUS_DEGRADED:       return "DEGRADED";
        case STATUS_ANOMALY:        return "ANOMALY";
        case STATUS_CRITICAL_FAULT: return "CRITICAL";
        default:                    return "UNKNOWN";
    }
}

const char* ProtectionManager::getStateString(SystemState state) {
    switch (state) {
        case STATE_INITIALIZING: return "INITIALIZING";
        case STATE_CALIBRATING:  return "CALIBRATING";
        case STATE_RUNNING:      return "RUNNING";
        case STATE_WARNING:      return "WARNING";
        case STATE_CRITICAL:     return "CRITICAL";
        case STATE_STOPPED:      return "STOPPED";
        default:                 return "UNKNOWN";
    }
}

// =============================================================================
// EVENT IDENTITY TRACKING (Sensor-Signature IoU)
// =============================================================================

/**
 * Find a tracked event whose sensor signature matches the given reading.
 * "Match" = Euclidean distance in normalized (V, Vib, I) space < threshold.
 * Returns the index of the matching event, or -1 if no match.
 */
int ProtectionManager::findMatchingEvent(float normV, float normVib, float normI) const {
    float bestDist = EVENT_SIGNATURE_THRESHOLD;  // Only match if closer than threshold
    int bestIdx = -1;
    
    for (int i = 0; i < EVENT_MAX_TRACKED; i++) {
        if (!trackedEvents[i].active) continue;
        
        // Euclidean distance in normalized sensor space
        float dv   = normV   - trackedEvents[i].sigVoltage;
        float dvib = normVib - trackedEvents[i].sigVibration;
        float di   = normI   - trackedEvents[i].sigCurrent;
        float dist = sqrtf(dv*dv + dvib*dvib + di*di);
        
        if (dist < bestDist) {
            bestDist = dist;
            bestIdx = i;
        }
    }
    
    return bestIdx;
}

/**
 * Register a new event or update an existing one.
 * If the reading matches an existing event → update its signature (EMA) and timestamp.
 * If no match → create a new event with a fresh ID.
 */
void ProtectionManager::registerOrUpdateEvent(float normV, float normVib, float normI) {
    int matchIdx = findMatchingEvent(normV, normVib, normI);
    unsigned long now = millis();
    
    if (matchIdx >= 0) {
        // Same event — update signature with exponential moving average
        // This lets the signature "drift" slowly if the condition evolves
        const float alpha = 0.2f;
        trackedEvents[matchIdx].sigVoltage   = alpha * normV   + (1.0f - alpha) * trackedEvents[matchIdx].sigVoltage;
        trackedEvents[matchIdx].sigVibration = alpha * normVib + (1.0f - alpha) * trackedEvents[matchIdx].sigVibration;
        trackedEvents[matchIdx].sigCurrent   = alpha * normI   + (1.0f - alpha) * trackedEvents[matchIdx].sigCurrent;
        trackedEvents[matchIdx].lastSeen = now;
    } else {
        // New event — find an empty slot
        for (int i = 0; i < EVENT_MAX_TRACKED; i++) {
            if (!trackedEvents[i].active) {
                trackedEvents[i].active = true;
                trackedEvents[i].id = nextEventId++;
                trackedEvents[i].sigVoltage = normV;
                trackedEvents[i].sigVibration = normVib;
                trackedEvents[i].sigCurrent = normI;
                trackedEvents[i].lastSeen = now;
                
                Serial.printf("[EVENT] New event #%d registered (V:%.2f Vib:%.2f I:%.2f)\n",
                              trackedEvents[i].id, normV, normVib, normI);
                return;
            }
        }
        // All slots full — overwrite the oldest event
        int oldestIdx = 0;
        unsigned long oldestTime = trackedEvents[0].lastSeen;
        for (int i = 1; i < EVENT_MAX_TRACKED; i++) {
            if (trackedEvents[i].lastSeen < oldestTime) {
                oldestTime = trackedEvents[i].lastSeen;
                oldestIdx = i;
            }
        }
        Serial.printf("[EVENT] Replacing stale event #%d with new event #%d\n",
                      trackedEvents[oldestIdx].id, nextEventId);
        trackedEvents[oldestIdx].active = true;
        trackedEvents[oldestIdx].id = nextEventId++;
        trackedEvents[oldestIdx].sigVoltage = normV;
        trackedEvents[oldestIdx].sigVibration = normVib;
        trackedEvents[oldestIdx].sigCurrent = normI;
        trackedEvents[oldestIdx].lastSeen = now;
    }
}

/**
 * Expire events not seen for EVENT_STALE_TIMEOUT_MS.
 * Frees slots for new events.
 */
void ProtectionManager::expireStaleEvents(unsigned long now) {
    for (int i = 0; i < EVENT_MAX_TRACKED; i++) {
        if (trackedEvents[i].active && 
            (now - trackedEvents[i].lastSeen > EVENT_STALE_TIMEOUT_MS)) {
            Serial.printf("[EVENT] Event #%d expired (not seen for %.1fs)\n",
                          trackedEvents[i].id, 
                          (now - trackedEvents[i].lastSeen) / 1000.0f);
            trackedEvents[i].active = false;
        }
    }
}

/**
 * Count currently active (non-expired) event slots.
 */
int ProtectionManager::countActiveEvents() const {
    int count = 0;
    for (int i = 0; i < EVENT_MAX_TRACKED; i++) {
        if (trackedEvents[i].active) count++;
    }
    return count;
}
