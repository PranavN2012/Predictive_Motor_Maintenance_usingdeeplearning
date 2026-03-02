/**
 * AI Inference Module - Stub Implementation
 * Placeholder until TFLite model is trained and exported
 * 
 * This stub returns simulated AI results for testing the rest of the system.
 * Replace with real TFLite Micro integration once model is ready.
 */

#include "ai_inference.h"
#include "model_data.h"

// Global instance
AIInference ai;

AIInference::AIInference() :
    initialized(false),
    anomalyThreshold(AI_RECONSTRUCTION_ERROR_THRESHOLD),
    modelSize(0),
    arenaSize(8 * 1024),
    interpreter(nullptr),
    model(nullptr),
    inputTensor(nullptr),
    outputTensor(nullptr),
    tensorArena(nullptr)
{
}

AIInference::~AIInference() {
}

bool AIInference::begin() {
    Serial.println("[AI] Initializing AI Module (STUB MODE)...");
    Serial.println("[AI] NOTE: Using simulated inference until TFLite model is trained");
    
    modelSize = g_model_data_len;
    initialized = true;
    
    Serial.println("[AI] Stub initialization complete!");
    printModelInfo();
    
    return true;
}

AIResult AIInference::predict(float normalizedVoltage, float normalizedVibration, float normalizedCurrent) {
    AIResult result;
    result.actualVibration = normalizedVibration;
    result.inferenceTimeUs = 50;  // Simulated inference time
    
    if (!initialized) {
        result.isAnomaly = false;
        result.confidence = 0.0f;
        result.reconstructionError = 1.0f;
        result.expectedVibration = 0.0f;
        return result;
    }
    
    // FEATURE ENGINEERING: derive 2 additional features from raw inputs
    // Feature 4: V/I ratio (effective motor resistance), normalized to [0, 1]
    const float VI_RATIO_MAX = 5.0f;
    float viRatio = (normalizedCurrent > 0.02f) 
        ? (normalizedVoltage / normalizedCurrent) 
        : VI_RATIO_MAX;
    viRatio = constrain(viRatio, 0.0f, VI_RATIO_MAX) / VI_RATIO_MAX;
    
    // Feature 5: V*I power (already in [0, 1])
    float power = normalizedVoltage * normalizedCurrent;
    
    // STUB: Simulate physics-based expectation using all 5 features
    float expectedVibration = normalizedVoltage * 0.5f;
    result.expectedVibration = expectedVibration;
    
    // Calculate simulated reconstruction error (includes all 5 features)
    float vibrationError = normalizedVibration - expectedVibration;
    float expectedCurrent = normalizedVoltage * 0.4f;
    float currentError = normalizedCurrent - expectedCurrent;
    float expectedRatio = (normalizedVoltage > 0.1f) ? 0.5f : 1.0f;  // Expected V/I ratio ~2.5 norm
    float ratioError = viRatio - expectedRatio;
    float expectedPower = normalizedVoltage * expectedCurrent;
    float powerError = power - expectedPower;
    
    result.reconstructionError = (vibrationError * vibrationError 
                                + currentError * currentError 
                                + ratioError * ratioError
                                + powerError * powerError) / 4.0f;
    
    // Determine if anomaly
    result.isAnomaly = (normalizedVoltage > 0.8f && normalizedVibration < 0.1f) ||
                       (normalizedCurrent > 0.8f && normalizedVoltage < 0.5f) ||
                       (normalizedVoltage > 0.6f && normalizedCurrent < 0.02f) ||
                       (result.reconstructionError > anomalyThreshold);
    
    // Calculate confidence
    float maxError = anomalyThreshold * 2.0f;
    result.confidence = 1.0f - constrain(result.reconstructionError / maxError, 0.0f, 1.0f);
    
    return result;
}

void AIInference::calibrateThreshold(float* normalData, int numSamples) {
    if (!initialized || numSamples < 10) return;
    
    Serial.printf("[AI] Calibrating threshold with %d samples...\n", numSamples);
    
    float maxError = 0.0f;
    
    for (int i = 0; i < numSamples; i++) {
        float voltage = normalData[i * 2];
        float vibration = normalData[i * 2 + 1];
        
        AIResult res = predict(voltage, vibration);
        
        if (res.reconstructionError > maxError) {
            maxError = res.reconstructionError;
        }
    }
    
    anomalyThreshold = maxError * 1.1f;
    
    Serial.printf("[AI] Calibration complete. New threshold: %.6f\n", anomalyThreshold);
}

void AIInference::printModelInfo() {
    Serial.println("\n[AI] Model Information (STUB):");
    Serial.printf("  Mode: SIMULATION (no real model loaded)\n");
    Serial.printf("  Placeholder size: %d bytes\n", modelSize);
    Serial.printf("  Arena size: %d bytes\n", arenaSize);
    Serial.printf("  Anomaly threshold: %.6f\n", anomalyThreshold);
    Serial.println("  NOTE: Train and export real model to enable AI inference");
}
