"""
Quick Test Script - Verify model detects anomalies including rare/edge cases
Now includes current sensor (3rd input) and current-based fault detection
"""
import numpy as np
import json
from tensorflow import keras

# Load trained model and params
model = keras.models.load_model('output/model.keras')
with open('output/model_params.json', 'r') as f:
    params = json.load(f)

threshold = params['threshold']
voltage_max = params['voltage_max']
vibration_max = params['vibration_max']
current_max = params['current_max']

print(f"Threshold: {threshold:.6f}")
print(f"ISO Baseline Verification: {params.get('iso_verdict', 'N/A')} (Zone {params.get('iso_zone', 'N/A')})")
print("=" * 65)

# Generate test cases: Normal + Various Anomaly Types
# Format: (voltage, vibration, current)
test_cases = {
    # Normal operating conditions
    "Normal - Idle": (2.5, 0.1, 0.2),
    "Normal - Low load": (3.0, 0.3, 1.2),
    "Normal - Medium load": (3.5, 0.8, 1.4),
    "Normal - High load": (4.2, 1.2, 2.0),
    
    # Common anomalies
    "Anomaly - Overvoltage": (4.9, 0.5, 2.0),
    "Anomaly - Undervoltage": (1.0, 0.5, 0.3),
    "Anomaly - High vibration": (3.5, 3.5, 1.4),
    
    # Rare/Edge cases
    "RARE - Voltage spike + vibration": (5.0, 3.8, 4.0),
    "RARE - Near-zero voltage": (0.1, 0.2, 0.02),
    "RARE - Extreme vibration only": (3.0, 3.7, 1.2),
    "RARE - Voltage drop + high vibration": (1.5, 2.8, 0.4),
    "RARE - Unstable mid-range": (2.8, 2.2, 1.1),
    "EDGE - Max voltage, min vibration": (5.0, 0.0, 2.0),
    "EDGE - Min voltage, max vibration": (0.0, 3.8, 0.0),
    "EDGE - Both at maximum": (5.0, 3.8, 5.0),
    "EDGE - Both at minimum": (0.0, 0.0, 0.0),
    
    # NEW: Current-based anomalies
    "CURRENT - Short circuit": (3.5, 0.8, 4.5),
    "CURRENT - Open circuit": (4.0, 0.02, 0.01),
    "CURRENT - Overcurrent at idle": (2.5, 0.1, 4.0),
    "CURRENT - Mismatch low V high I": (2.0, 0.3, 3.8),
}

# Normalize and predict
results = []
for name, (voltage, vibration, current) in test_cases.items():
    # Normalize
    v_norm = voltage / voltage_max
    vib_norm = vibration / vibration_max
    i_norm = current / current_max
    X = np.array([[v_norm, vib_norm, i_norm]], dtype=np.float32)
    
    # Predict (autoencoder reconstruction)
    X_pred = model.predict(X, verbose=0)
    error = np.mean((X - X_pred) ** 2)
    
    is_anomaly = error > threshold
    expected_anomaly = "Anomaly" in name or "RARE" in name or "EDGE" in name or "CURRENT" in name
    correct = is_anomaly == expected_anomaly
    
    status = "✓" if correct else "✗"
    detection = "ANOMALY" if is_anomaly else "NORMAL"
    
    results.append((name, voltage, vibration, current, error, detection, correct))
    print(f"{status} {name:40} V={voltage:.1f} Vib={vibration:.1f} I={current:.2f} → {detection:8} (err={error:.6f})")

# Summary
print("\n" + "=" * 65)
correct_count = sum(1 for r in results if r[6])
total = len(results)
print(f"Detection Accuracy: {correct_count}/{total} ({100*correct_count/total:.1f}%)")

# Count by category
normal_correct = sum(1 for r in results if "Normal" in r[0] and r[6])
anomaly_correct = sum(1 for r in results if "Anomaly" in r[0] and r[6])
rare_correct = sum(1 for r in results if "RARE" in r[0] and r[6])
edge_correct = sum(1 for r in results if "EDGE" in r[0] and r[6])
current_correct = sum(1 for r in results if "CURRENT" in r[0] and r[6])

print(f"  Normal cases:    {normal_correct}/4")
print(f"  Common anomalies: {anomaly_correct}/3")
print(f"  Rare cases:      {rare_correct}/5")
print(f"  Edge cases:      {edge_correct}/4")
print(f"  Current faults:  {current_correct}/4")
