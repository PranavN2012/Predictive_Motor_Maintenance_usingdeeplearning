# Context-Aware Predictive Maintenance System for DC Motors

An IoT-based predictive maintenance system featuring a **3-Layer Protection Architecture** with a generic Denoising Autoencoder that learns motor physics.

## 🏗️ Project Structure

```
3_year_ML_project/
├── python/                    # Training Pipeline
│   ├── requirements.txt
│   ├── chaos_dataset_generator.py
│   ├── denoising_autoencoder.py
│   ├── train_model.py
│   └── export_to_c.py
├── firmware/                  # ESP32 Firmware
│   ├── platformio.ini
│   ├── src/
│   │   ├── main.cpp
│   │   ├── config.h
│   │   ├── sensors.h / .cpp
│   │   ├── motor_control.h / .cpp
│   │   ├── ai_inference.h / .cpp
│   │   ├── protection_layers.h / .cpp
│   │   ├── web_server.h / .cpp
│   │   └── model_data.h
│   └── data/                  # Web Dashboard
│       ├── index.html
│       ├── style.css
│       └── app.js
└── README.md
```

## 🔧 Hardware Requirements

| Component | Model | Connection |
|-----------|-------|------------|
| Microcontroller | ESP32 DOIT DevKit V1 | - |
| Vibration Sensor | MPU-6050 | I2C (SDA: GPIO21, SCL: GPIO22) |
| Current Sensor | ACS712 (5A) | Analog (GPIO34) |
| Voltage Sensor | 0-25V Divider | Analog (GPIO35) |
| Motor Driver | L298N | ENA: GPIO25, IN1: GPIO26, IN2: GPIO27 |
| Motor | 12V DC (RS-775) | Via L298N |

## 🚀 Quick Start

### 1. Train the AI Model (Python)

```bash
cd python
pip install -r requirements.txt
python train_model.py
python export_to_c.py
```

### 2. Flash ESP32 Firmware

```bash
cd firmware
pio run --target upload
pio run --target uploadfs  # Upload web dashboard
```

### 3. Access Dashboard

Connect to ESP32's WiFi or same network, then open:
```
http://<ESP32_IP>/
```

## 🛡️ 3-Layer Protection Architecture

| Layer | Name | Function |
|-------|------|----------|
| **Layer 2** | Hard Safety Net | Immediate cutoff if vibration > ISO_LIMIT (4.5 mm/s) |
| **Layer 1.5** | Degradation Index | Early warning via efficiency score |
| **Layer 1** | AI Brain | Context-aware anomaly detection via DAE |

## 📊 Dashboard Features

- Real-time gauges (Voltage, Current, Vibration)
- Model accuracy/confidence score
- 3-Layer status with color indicators
- Degradation trend chart
- Anomaly event log
- Motor control (Start/Stop/Speed)

## 📝 License

MIT License - Free for educational and commercial use.
