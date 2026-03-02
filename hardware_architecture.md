# Hardware Architecture — Context-Aware Predictive Maintenance System

## System Block Diagram

```mermaid
graph TB
    subgraph POWER["⚡ Power Supply"]
        PS["12V DC Supply<br/>≥3A rated"]
        VREG["AMS1117 3.3V LDO<br/>(on ESP32 dev board)"]
        PS --> VREG
    end

    subgraph SENSORS["📡 Sensor Layer (3 Channels)"]
        VD["Voltage Divider<br/>R1=30kΩ, R2=7.5kΩ<br/>0–25V → 0–3.3V<br/>Pin 35 (ADC1_CH7)"]
        ACS["ACS712-05B<br/>Hall-Effect Current Sensor<br/>185mV/A, 2.5V @ 0A<br/>Pin 34 (ADC1_CH6)"]
        MPU["MPU-6050<br/>6-DOF IMU (Accel+Gyro)<br/>±2g, 16384 LSB/g<br/>I2C: SDA=21, SCL=22"]
    end

    subgraph MCU["🧠 ESP32 WROOM-32 (Dual Core, 240MHz)"]
        DATA_CLEAN["Data Cleaning<br/>EMA Filter (α=0.2)<br/>3σ Outlier Rejection<br/>30s Warmup (600 samples)"]
        FEAT_ENG["Feature Engineering<br/>3 raw → 5 features<br/>[V, Vib, I, V/I_ratio, V×I_power]"]
        AI["TFLite Micro DAE<br/>5→20→BN→DO→10→20→BN→DO→5<br/>~500 params, BatchNorm+Dropout"]
        PROT["Protection Manager<br/>4-Layer Defense-in-Depth<br/>+ IoU Event Tracker (8 slots)"]
        WEB["AsyncWebServer<br/>+ WebSocket (5Hz push)<br/>+ SPIFFS Dashboard"]
        PWM["LEDC PWM Generator<br/>5kHz, 8-bit resolution"]
        CAL["Calibration Engine<br/>5-min speed sweep 0→100%<br/>ISO 10816-1 verification"]
    end

    subgraph MOTOR_DRIVE["🔧 Motor Drive Stage"]
        L298N["L298N H-Bridge Driver<br/>ENA = Pin 25 (PWM)<br/>IN1  = Pin 26 (DIR)<br/>IN2  = Pin 27 (DIR)<br/>Supports soft ramp"]
        MOTOR["DC Motor<br/>12V / ≤5A rated"]
    end

    subgraph OUTPUT["📊 Output Interfaces"]
        DASH["Web Dashboard<br/>http://192.168.4.1<br/>Real-time gauges + charts<br/>Motor control slider"]
        SERIAL["UART Debug Console<br/>115200 baud<br/>CAL / RUN / STOP / RESET / STATUS"]
        LEDS["Status Indicators<br/>(via dashboard state)"]
    end

    PS --> VD
    PS --> ACS
    PS --> L298N
    VREG --> MCU
    VREG --> MPU

    VD --> DATA_CLEAN
    ACS --> DATA_CLEAN
    MPU --> DATA_CLEAN
    DATA_CLEAN --> FEAT_ENG
    FEAT_ENG --> AI
    AI --> PROT
    DATA_CLEAN --> PROT
    PROT --> PWM
    PWM --> L298N
    L298N --> MOTOR
    MOTOR -.->|"vibration"| MPU
    MOTOR -.->|"current draw"| ACS
    PROT --> WEB
    WEB --> DASH
    PROT --> SERIAL
    CAL -.->|"sets baseline"| PROT
```

---

## Complete Wiring Table

| Component | Component Pin | ESP32 Pin | Signal Type | Notes |
|-----------|:---:|:---:|:---:|-------|
| **MPU-6050** | SDA | GPIO 21 | I2C Data | 4.7kΩ pull-up to 3.3V |
| **MPU-6050** | SCL | GPIO 22 | I2C Clock | 4.7kΩ pull-up to 3.3V |
| **MPU-6050** | VCC | 3.3V | Power | **Do NOT connect to 5V** |
| **MPU-6050** | GND | GND | Ground | |
| **ACS712-05B** | OUT | GPIO 34 | Analog (0–3.3V) | 2.5V = 0A, ±185mV/A |
| **ACS712-05B** | VCC | 5V (from 12V reg) | Power | Needs 5V supply |
| **ACS712-05B** | GND | GND | Ground | |
| **Voltage Divider** | OUT | GPIO 35 | Analog (0–3.3V) | R1=30kΩ (12V side), R2=7.5kΩ (GND side) |
| **L298N** | ENA | GPIO 25 | PWM (5kHz) | Motor speed (0–255 duty) |
| **L298N** | IN1 | GPIO 26 | Digital | Direction control A |
| **L298N** | IN2 | GPIO 27 | Digital | Direction control B |
| **L298N** | +12V | 12V Supply | Power | Motor supply input |
| **L298N** | GND | GND | Ground | Common ground with ESP32 |

---

## Data Pipeline (Sensor → Decision)

```mermaid
graph LR
    RAW["Raw ADC/I2C<br/>@ 20Hz (50ms)"] --> CLEAN["Data Cleaning<br/>EMA α=0.2<br/>3σ outlier reject"]
    CLEAN --> FEAT["Feature Eng.<br/>+V/I ratio<br/>+V×I power<br/>3→5 features"]
    FEAT --> NORM["Normalize<br/>V÷5, Vib÷4, I÷5<br/>all → [0,1]"]
    NORM --> DAE["DAE Inference<br/>@ 10Hz (100ms)<br/>→ recon. error"]
    DAE --> DEC["Decision<br/>Engine<br/>4-Layer"]
    DEC --> ACT["Action:<br/>OK / Warn /<br/>E-Stop"]
```

---

## 4-Layer Protection Decision Engine

```mermaid
graph TD
    SENSE["Sensors @ 20Hz (50ms)<br/>EMA filtered, outlier-rejected"]

    SENSE --> L2{"Layer 2: Hard Cutoffs<br/>(every reading, 50ms)"}

    L2 -->|"Vibration > 4.5 mm/s<br/>(ISO 10816-3 Zone D)"| ESTOP["🛑 EMERGENCY STOP<br/>PWM → 0, immediate"]
    L2 -->|"Current > 4.0A<br/>(overcurrent / short)"| ESTOP
    L2 -->|"V/I ratio outside<br/>[0.5, 4.5] bounds<br/>(physics violation)"| ESTOP
    L2 -->|"Motor running but<br/>current < 0.05A<br/>(open circuit)"| WARN_UC["⚠️ UNDERCURRENT<br/>Open-circuit alert"]

    L2 -->|"All OK"| AI{"Layer 1: DAE Inference<br/>(100ms, 10Hz)<br/>5-input model"}

    AI -->|"error > 0.012<br/>(HIGH threshold, 99th %ile)"| WARN["⚠️ IMMEDIATE WARNING<br/>Confident anomaly"]
    AI -->|"error < 0.003<br/>(LOW threshold, 90th %ile)"| NORMAL["✅ NORMAL"]
    AI -->|"0.003 < error < 0.012<br/>(UNCERTAIN zone)"| IOU["IoU Event Tracker<br/>Sensor-Signature Matching"]

    IOU --> MATCH{"Euclidean dist<br/>< 0.15?"}
    MATCH -->|"Yes"| UPDATE["Update existing event<br/>EMA drift (α=0.2)"]
    MATCH -->|"No"| NEW["Register NEW event<br/>(up to 8 slots)<br/>Stale after 10s"]

    UPDATE --> CHECK{"Unique events > 5<br/>in 60s window?"}
    NEW --> CHECK
    CHECK -->|"Yes"| PATTERN["⚠️ MULTI-EVENT PATTERN<br/>'Investigate motor'"]
    CHECK -->|"No"| SILENT["Silent<br/>(no alert)"]

    NORMAL --> L15{"Layer 1.5:<br/>Degradation Index<br/>EMA-smoothed (α=0.1)"}
    L15 -->|"< 50%"| OPT["✅ OPTIMAL"]
    L15 -->|"50–80%"| DEG["⚠️ DEGRADED<br/>'Schedule maintenance'"]
    L15 -->|"> 80%"| CRIT["🔴 CRITICAL<br/>'Act immediately'"]
```

---

## AI Model Architecture (Final)

```mermaid
graph LR
    subgraph INPUT["Feature Engineering"]
        V["Voltage (norm)"]
        Vib["Vibration (norm)"]
        I["Current (norm)"]
        VIR["V/I Ratio<br/>(clipped & norm)"]
        VIP["V×I Power"]
    end

    subgraph DAE["Denoising Autoencoder"]
        E1["Dense(20, ReLU)"]
        BN1["BatchNorm"]
        DO1["Dropout(0.15)"]
        E2["Dense(10, ReLU)<br/>— Bottleneck —"]
        D1["Dense(20, ReLU)"]
        BN2["BatchNorm"]
        DO2["Dropout(0.15)"]
        OUT["Dense(5, Sigmoid)"]
    end

    V --> E1
    Vib --> E1
    I --> E1
    VIR --> E1
    VIP --> E1
    E1 --> BN1 --> DO1 --> E2 --> D1 --> BN2 --> DO2 --> OUT

    OUT --> ERR["MSE Error<br/>Input vs Output"]
    ERR --> THR{"Two-Threshold<br/>Decision"}
    THR -->|"< 0.003"| N["NORMAL"]
    THR -->|"> 0.012"| A["ANOMALY"]
    THR -->|"between"| U["UNCERTAIN"]
```

| Property | Value |
|----------|-------|
| **Input dimensions** | 5 (3 raw + 2 engineered) |
| **Architecture** | 5 → 20 → BN → DO(0.15) → **10** → 20 → BN → DO(0.15) → 5 |
| **Parameters** | ~500 |
| **Training noise** | Gaussian σ = 0.12 |
| **Training** | 100 epochs, batch 64, Adam, MSE loss |
| **TFLite size** | ~3–5 KB |
| **Inference speed** | ~50 µs on ESP32 @ 240MHz |

---

## Calibration Sequence

```mermaid
sequenceDiagram
    participant OP as Operator
    participant ESP as ESP32
    participant MOT as Motor + Sensors
    participant ISO as ISO 10816-1

    OP->>ESP: Serial "CAL" command
    ESP->>ESP: Enter CALIBRATING state
    ESP->>MOT: Ramp 0→100% over 5 minutes
    
    loop Every 50ms (20Hz)
        MOT->>ESP: Raw V, I, Vib readings
        ESP->>ESP: EMA filter + outlier rejection
        ESP->>ESP: Accumulate min/max/mean/stddev
    end

    Note over ESP: 30s warmup ignored (600 samples)

    ESP->>ESP: Compute baseline vibration
    ESP->>ESP: Compute voltage max, current max

    ESP->>ISO: Validate baseline against ISO zones
    
    alt Zone A (≤0.71 mm/s)
        ISO-->>ESP: ✅ VERIFIED — Excellent
    else Zone B (≤1.80 mm/s)
        ISO-->>ESP: ✅ VERIFIED — Satisfactory
    else Zone C (≤4.50 mm/s)
        ISO-->>ESP: ⚠️ WARNING — Already degraded
    else Zone D (>4.50 mm/s)
        ISO-->>ESP: ❌ REJECTED — Unsafe baseline
    end

    ESP->>ESP: Set protection baseline + V/I bounds
    ESP->>OP: "Calibration complete, ISO Zone X"
    ESP->>MOT: Ramp down to 0%
```

---

## Protection Layer Summary

| Layer | What it checks | Speed | Response | AI-dependent? |
|:-----:|---------------|:-----:|----------|:---:|
| **Layer 2** | Vibration > 4.5mm/s | 20Hz | 🛑 Emergency stop | ❌ |
| **Layer 2** | Current > 4.0A (overcurrent) | 20Hz | 🛑 Emergency stop | ❌ |
| **Layer 2** | V/I ratio outside [0.5, 4.5] | 20Hz | 🛑 Emergency stop | ❌ |
| **Layer 2** | Current < 0.05A when running | 20Hz | ⚠️ Undercurrent alert | ❌ |
| **Layer 1** | DAE error > 0.012 (HIGH) | 10Hz | ⚠️ Immediate warning | ✅ |
| **Uncertain** | 0.003 < error < 0.012, >5 unique events/60s | IoU window | ⚠️ Pattern alert | ✅ |
| **Layer 1.5** | Degradation index 50–80% | 10Hz | ⚠️ Schedule maintenance | ❌ |
| **Layer 1.5** | Degradation index >80% | 10Hz | 🔴 Act immediately | ❌ |
| **ISO Check** | Baseline zone A/B/C/D | Once (cal) | Verify/reject baseline | ❌ |

---

## IoU Event Identity Tracker

```
┌─────────────────────── 60-second Sliding Window ───────────────────────┐
│                                                                         │
│  Event Slot 1: [V=0.42, Vib=0.31, I=0.28] ID#1  lastSeen: 2.3s ago   │
│  Event Slot 2: [V=0.65, Vib=0.52, I=0.41] ID#3  lastSeen: 0.1s ago   │
│  Event Slot 3: [inactive — expired after 10s]                          │
│  Event Slot 4: [V=0.38, Vib=0.29, I=0.25] ID#5  lastSeen: 5.1s ago   │
│  ...                                                                    │
│  Event Slot 8: [inactive]                                               │
│                                                                         │
│  Active events: 3    Threshold: 5    Pattern: NOT triggered             │
└─────────────────────────────────────────────────────────────────────────┘

New reading arrives: [V=0.43, Vib=0.30, I=0.27]
  → Euclidean distance to Slot 1 = 0.02 < 0.15 → SAME event
  → Update Slot 1 via EMA (α=0.2), refresh lastSeen
  → Active events still = 3, no alert
```

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `EVENT_SIGNATURE_THRESHOLD` | 0.15 | Euclidean distance below which = same event |
| `EVENT_MAX_TRACKED` | 8 | Max concurrent event slots (288 bytes RAM) |
| `EVENT_STALE_TIMEOUT_MS` | 10,000 | Forget event if not seen for 10s |
| `UNCERTAIN_WINDOW_MS` | 60,000 | Reset window every 60 seconds |
| `UNCERTAIN_ALERT_THRESHOLD` | 5 | Alert if >5 unique events in window |
| EMA drift α | 0.2 | Event signature evolves slowly |

---

## Memory Layout (ESP32)

| Component | RAM Usage | Flash Usage | Notes |
|-----------|:---------:|:-----------:|-------|
| TFLite model | ~10 KB | ~5 KB (.tflite) | 5→20→BN→10→20→BN→5 DAE |
| TFLite tensor arena | 8 KB | — | Inference buffer |
| Sensor data cleaning | ~500 B | — | EMA filters + 100-sample rolling buffer |
| IoU event tracker | ~290 B | — | 8 × TrackedEvent (36B each) |
| Uncertain window state | 16 B | — | count + timestamp + bool |
| Protection structs | ~200 B | — | Layer results + state |
| Web server | ~40 KB | ~15 KB (SPIFFS) | Dashboard HTML/CSS/JS |
| WiFi stack | ~40 KB | — | ESP-IDF WiFi (AP mode) |
| ArduinoJson | ~2 KB | — | WebSocket JSON serialization |
| **Total** | **~101 KB / 320 KB** | **~20 KB / 4 MB** | **68% RAM free, 99.5% Flash free** |

---

## Timing Architecture

```
Time (ms)    0    50   100  150  200  250  300  ...
             │    │    │    │    │    │    │
Sensor 20Hz  ■    ■    ■    ■    ■    ■    ■    ← read + EMA filter + outlier check
AI 10Hz      ■         ■         ■         ■    ← feature eng. + DAE inference
WebSocket    ■                   ■              ← JSON push to dashboard (5Hz)
Layer 2      ■    ■    ■    ■    ■    ■    ■    ← hard safety every sensor read
Layer 1.5    ■         ■         ■         ■    ← degradation index (with AI)
IoU Tracker  ●         ●         ●         ●    ← only on UNCERTAIN readings
Motor ramp   ■    ■    ■    ■    ■    ■    ■    ← smooth PWM transitions
```

---

## Communication Interfaces

```mermaid
graph LR
    subgraph ESP32
        AP["WiFi AP<br/>SSID: PredictiveMaintenance<br/>Pass: motor1234<br/>IP: 192.168.4.1"]
        WS["WebSocket /ws<br/>JSON @ 5Hz"]
        HTTP["HTTP Server<br/>Port 80<br/>Serves SPIFFS files"]
        UART["UART0<br/>115200 baud"]
    end

    subgraph CLIENT["Client Devices"]
        PHONE["Phone / Laptop<br/>Browser"]
        PC["Serial Monitor<br/>(Arduino IDE / PuTTY)"]
    end

    AP --> PHONE
    HTTP --> PHONE
    WS <--> PHONE
    UART <--> PC
```

### Serial Commands

| Command | Action |
|---------|--------|
| `CAL` | Start 5-minute calibration sweep |
| `RUN` | Begin monitoring (requires calibration) |
| `STOP` | Stop motor, enter STOPPED state |
| `RESET` | Clear emergency stop flag |
| `STATUS` | Print full sensor + protection status |

---

## Bill of Materials

| # | Component | Quantity | Specification | Purpose |
|:-:|-----------|:--------:|---------------|---------|
| 1 | ESP32 WROOM-32 DevKit | 1 | Dual-core 240MHz, 320KB SRAM, WiFi | Main controller + AI engine |
| 2 | MPU-6050 Module | 1 | ±2g accel, ±250°/s gyro, I2C | Vibration measurement |
| 3 | ACS712-05B Module | 1 | 5A range, 185mV/A, Hall-effect | Current measurement |
| 4 | L298N Motor Driver | 1 | Dual H-bridge, 2A per channel | Motor speed & direction |
| 5 | DC Motor | 1 | 12V, ≤5A rated | Target motor |
| 6 | 12V DC Power Supply | 1 | ≥3A capacity | System power |
| 7 | Resistor 30kΩ | 1 | ¼W, 1% tolerance | Voltage divider R1 |
| 8 | Resistor 7.5kΩ | 1 | ¼W, 1% tolerance | Voltage divider R2 |
| 9 | Resistor 4.7kΩ | 2 | ¼W | I2C pull-ups (SDA, SCL) |
| 10 | Breadboard + Jumpers | 1 set | — | Prototyping connections |
| 11 | USB Cable (Micro-B) | 1 | — | ESP32 programming + serial |

---

## Software Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| **Framework** | Arduino (PlatformIO) | ESP32 platform |
| **Board** | esp32dev | ESP-IDF based |
| **AI Runtime** | TensorFlow Lite Micro | Embedded inference |
| **Web Server** | ESPAsyncWebServer | v1.2.3 |
| **WebSocket** | AsyncTCP | v1.1.1 |
| **JSON** | ArduinoJson | v6.21.3 |
| **IMU Driver** | electroniccats/MPU6050 | v1.3.0 |
| **File System** | SPIFFS | Dashboard storage |
| **Training** | Python + TensorFlow/Keras | Model development |
| **Export** | TFLite Converter + export_to_c.py | Model → C-array |

---

## Firmware Module Map

```
firmware/src/
├── main.cpp              ← Entry point, state machine, serial commands
├── config.h              ← All pins, thresholds, timing, enums
├── sensors.h/.cpp        ← MPU-6050 + ACS712 + voltage divider + EMA + calibration
├── ai_inference.h/.cpp   ← TFLite Micro wrapper + feature engineering (3→5)
├── protection_layers.h/.cpp ← 4-layer engine + IoU tracker + ISO verification
├── motor_control.h/.cpp  ← L298N driver + PWM + ramp + e-stop
├── web_server.h/.cpp     ← WiFi AP + HTTP + WebSocket + SPIFFS
└── model_data.h          ← Trained DAE model as C-array

firmware/data/
├── index.html            ← Dashboard UI (dark theme, glassmorphism)
├── style.css             ← Responsive layout, gauges
└── app.js                ← WebSocket client + Chart.js visualization
```
