/**
 * Web Server Module - Header
 * AsyncWebServer with WebSocket for real-time dashboard
 */

#ifndef WEB_SERVER_H
#define WEB_SERVER_H

#include <Arduino.h>
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <AsyncTCP.h>
#include <ArduinoJson.h>
#include <SPIFFS.h>
#include "config.h"
#include "sensors.h"
#include "protection_layers.h"

class WebServerManager {
public:
    WebServerManager();
    
    // Initialization
    bool begin();
    bool isReady() const { return initialized; }
    String getIPAddress() const;
    
    // WebSocket updates
    void sendUpdate(const SensorData& sensorData, 
                    const ProtectionResult& protectionResult,
                    float motorSpeedPercent);
    
    // Motor control callback
    typedef void (*MotorControlCallback)(float speedPercent);
    void setMotorControlCallback(MotorControlCallback callback) { 
        motorCallback = callback; 
    }
    
    // Cleanup
    void cleanup();
    
    // Call in loop
    void loop();
    
private:
    AsyncWebServer server;
    AsyncWebSocket ws;
    bool initialized;
    MotorControlCallback motorCallback;
    unsigned long lastUpdateTime;
    
    // Handlers
    void setupRoutes();
    void handleWebSocketEvent(AsyncWebSocket* server, 
                              AsyncWebSocketClient* client,
                              AwsEventType type, 
                              void* arg, 
                              uint8_t* data, 
                              size_t len);
    void handleMotorCommand(JsonDocument& doc);
    
    // WiFi setup
    bool setupWiFi();
};

// Global web server instance
extern WebServerManager webServer;

#endif // WEB_SERVER_H
