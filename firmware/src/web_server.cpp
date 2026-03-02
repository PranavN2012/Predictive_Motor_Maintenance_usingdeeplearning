/**
 * Web Server Module - Implementation
 * AsyncWebServer with WebSocket for real-time dashboard
 */

#include "web_server.h"

// Global instance
WebServerManager webServer;

WebServerManager::WebServerManager() :
    server(80),
    ws("/ws"),
    initialized(false),
    motorCallback(nullptr),
    lastUpdateTime(0)
{
}

bool WebServerManager::begin() {
    Serial.println("[WEB] Initializing web server...");
    
    // Initialize SPIFFS for static files
    if (!SPIFFS.begin(true)) {
        Serial.println("[WEB] ERROR: Failed to mount SPIFFS!");
        return false;
    }
    
    Serial.printf("[WEB] SPIFFS mounted. Total: %d bytes, Used: %d bytes\n",
        SPIFFS.totalBytes(), SPIFFS.usedBytes());
    
    // Setup WiFi
    if (!setupWiFi()) {
        return false;
    }
    
    // Setup routes
    setupRoutes();
    
    // Start server
    server.begin();
    initialized = true;
    
    Serial.println("[WEB] Server started!");
    Serial.printf("[WEB] Dashboard: http://%s/\n", getIPAddress().c_str());
    
    return true;
}

bool WebServerManager::setupWiFi() {
    if (WIFI_AP_MODE) {
        // Access Point mode
        Serial.printf("[WEB] Starting AP: %s\n", WIFI_SSID);
        WiFi.softAP(WIFI_SSID, WIFI_PASSWORD);
        
        IPAddress IP = WiFi.softAPIP();
        Serial.printf("[WEB] AP IP: %s\n", IP.toString().c_str());
    } else {
        // Station mode
        Serial.printf("[WEB] Connecting to: %s\n", WIFI_STA_SSID);
        WiFi.begin(WIFI_STA_SSID, WIFI_STA_PASSWORD);
        
        int attempts = 0;
        while (WiFi.status() != WL_CONNECTED && attempts < 30) {
            delay(500);
            Serial.print(".");
            attempts++;
        }
        
        if (WiFi.status() != WL_CONNECTED) {
            Serial.println("\n[WEB] ERROR: Failed to connect to WiFi!");
            return false;
        }
        
        Serial.printf("\n[WEB] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
    }
    
    return true;
}

String WebServerManager::getIPAddress() const {
    if (WIFI_AP_MODE) {
        return WiFi.softAPIP().toString();
    } else {
        return WiFi.localIP().toString();
    }
}

void WebServerManager::setupRoutes() {
    // WebSocket handler
    ws.onEvent([this](AsyncWebSocket* server, AsyncWebSocketClient* client,
                      AwsEventType type, void* arg, uint8_t* data, size_t len) {
        this->handleWebSocketEvent(server, client, type, arg, data, len);
    });
    server.addHandler(&ws);
    
    // Serve static files from SPIFFS
    server.serveStatic("/", SPIFFS, "/").setDefaultFile("index.html");
    
    // API endpoints
    server.on("/api/status", HTTP_GET, [](AsyncWebServerRequest* request) {
        request->send(200, "application/json", "{\"status\":\"ok\"}");
    });
    
    // Motor control endpoint
    server.on("/api/motor", HTTP_POST, [](AsyncWebServerRequest* request) {},
        NULL,
        [this](AsyncWebServerRequest* request, uint8_t* data, size_t len, 
               size_t index, size_t total) {
            StaticJsonDocument<256> doc;
            deserializeJson(doc, data, len);
            handleMotorCommand(doc);
            request->send(200, "application/json", "{\"status\":\"ok\"}");
        });
    
    // 404 handler
    server.onNotFound([](AsyncWebServerRequest* request) {
        request->send(404, "text/plain", "Not Found");
    });
}

void WebServerManager::handleWebSocketEvent(AsyncWebSocket* server,
                                             AsyncWebSocketClient* client,
                                             AwsEventType type,
                                             void* arg,
                                             uint8_t* data,
                                             size_t len) {
    switch (type) {
        case WS_EVT_CONNECT:
            Serial.printf("[WEB] WebSocket client #%u connected from %s\n",
                client->id(), client->remoteIP().toString().c_str());
            break;
            
        case WS_EVT_DISCONNECT:
            Serial.printf("[WEB] WebSocket client #%u disconnected\n", client->id());
            break;
            
        case WS_EVT_DATA: {
            AwsFrameInfo* info = (AwsFrameInfo*)arg;
            if (info->final && info->index == 0 && info->len == len && 
                info->opcode == WS_TEXT) {
                // Parse incoming command
                StaticJsonDocument<256> doc;
                DeserializationError err = deserializeJson(doc, data, len);
                
                if (!err) {
                    handleMotorCommand(doc);
                }
            }
            break;
        }
            
        case WS_EVT_PONG:
        case WS_EVT_ERROR:
            break;
    }
}

void WebServerManager::handleMotorCommand(JsonDocument& doc) {
    if (doc.containsKey("motor")) {
        JsonObject motor = doc["motor"];
        
        if (motor.containsKey("speed") && motorCallback) {
            float speed = motor["speed"].as<float>();
            Serial.printf("[WEB] Motor speed command: %.1f%%\n", speed);
            motorCallback(speed);
        }
        
        if (motor.containsKey("stop") && motor["stop"].as<bool>()) {
            Serial.println("[WEB] Motor stop command");
            if (motorCallback) {
                motorCallback(0);
            }
        }
    }
}

void WebServerManager::sendUpdate(const SensorData& sensorData,
                                   const ProtectionResult& protectionResult,
                                   float motorSpeedPercent) {
    if (!initialized || ws.count() == 0) return;
    
    // Rate limit updates
    unsigned long now = millis();
    if (now - lastUpdateTime < WEBSOCKET_UPDATE_INTERVAL_MS) return;
    lastUpdateTime = now;
    
    // Build JSON update
    StaticJsonDocument<512> doc;
    
    // Sensor data
    JsonObject sensors = doc.createNestedObject("sensors");
    sensors["voltage"] = round(sensorData.voltage * 100) / 100.0;
    sensors["current"] = round(sensorData.current * 100) / 100.0;
    sensors["vibration"] = round(sensorData.vibration * 1000) / 1000.0;
    
    // Protection status
    JsonObject protection = doc.createNestedObject("protection");
    protection["status"] = ProtectionManager::getStatusString(protectionResult.overallStatus);
    protection["state"] = ProtectionManager::getStateString(protectionResult.systemState);
    protection["message"] = protectionResult.statusMessage;
    
    // Layer details
    JsonObject layers = protection.createNestedObject("layers");
    
    JsonObject layer2 = layers.createNestedObject("layer2");
    layer2["triggered"] = protectionResult.layer2.triggered;
    layer2["value"] = round(protectionResult.layer2.vibrationValue * 100) / 100.0;
    layer2["limit"] = protectionResult.layer2.limit;
    
    JsonObject layer15 = layers.createNestedObject("layer15");
    layer15["degradation"] = round(protectionResult.layer15.degradationPercent * 10) / 10.0;
    layer15["efficiency"] = round((100.0 - protectionResult.layer15.degradationPercent) * 10) / 10.0;
    
    JsonObject layer1 = layers.createNestedObject("layer1");
    layer1["anomaly"] = protectionResult.layer1.anomalyDetected;
    layer1["confidence"] = round(protectionResult.layer1.confidence * 1000) / 10.0;
    layer1["error"] = round(protectionResult.layer1.reconstructionError * 10000) / 10000.0;
    
    // Motor status
    JsonObject motor = doc.createNestedObject("motor");
    motor["speed"] = round(motorSpeedPercent * 10) / 10.0;
    motor["running"] = motorSpeedPercent > 0;
    
    // Timestamp
    doc["timestamp"] = millis();
    
    // Send to all connected clients
    String output;
    serializeJson(doc, output);
    ws.textAll(output);
}

void WebServerManager::loop() {
    // Cleanup disconnected clients
    ws.cleanupClients();
}

void WebServerManager::cleanup() {
    ws.closeAll();
    initialized = false;
}
