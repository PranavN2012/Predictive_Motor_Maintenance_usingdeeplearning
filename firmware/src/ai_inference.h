/**
 * AI Inference Module - Header
 * TensorFlow Lite Micro integration for ESP32
 */

#ifndef AI_INFERENCE_H
#define AI_INFERENCE_H

#include <Arduino.h>
#include "config.h"

// AI Inference result structure
struct AIResult {
    float reconstructionError;  // MSE between input and reconstruction
    float confidence;           // 0-1 confidence score (1 = normal)
    float expectedVibration;    // Model's predicted vibration
    float actualVibration;      // Input vibration
    bool isAnomaly;             // true if reconstruction error > threshold
    unsigned long inferenceTimeUs;  // Inference time in microseconds
};

class AIInference {
public:
    AIInference();
    ~AIInference();
    
    // Initialization
    bool begin();
    bool isReady() const { return initialized; }
    
    // Inference
    AIResult predict(float normalizedVoltage, float normalizedVibration, float normalizedCurrent);
    
    // Threshold management
    void setThreshold(float threshold) { anomalyThreshold = threshold; }
    float getThreshold() const { return anomalyThreshold; }
    
    // Calibration
    void calibrateThreshold(float* normalData, int numSamples);
    
    // Diagnostics
    void printModelInfo();
    size_t getModelSize() const { return modelSize; }
    size_t getArenaSize() const { return arenaSize; }
    
private:
    bool initialized;
    float anomalyThreshold;
    size_t modelSize;
    size_t arenaSize;
    
    // TFLite Micro objects (forward declared, implemented in cpp)
    void* interpreter;
    void* model;
    void* inputTensor;
    void* outputTensor;
    uint8_t* tensorArena;
};

// Global AI inference instance
extern AIInference ai;

#endif // AI_INFERENCE_H
