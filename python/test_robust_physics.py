"""
Robust Physics Test - Brute Force Assuredness
Tests specific edge cases from motor physics
"""
import numpy as np
import json
from tensorflow import keras

# Load model and params
model = keras.models.load_model('output/model.keras')
with open('output/model_params.json', 'r') as f:
    params = json.load(f)

threshold = params['threshold']
voltage_max = params['voltage_max']
vibration_max = params['vibration_max']

print("=" * 60)
print("ROBUST PHYSICS TEST - Brute Force Assuredness")
print("=" * 60)
print(f"Threshold: {threshold:.6f}")
print()

# Define specific physics test cases
physics_tests = [
    # (name, voltage, vibration, expected: "NORMAL" or "FAULT")
    
    # BROWNOUTS: Low voltage scenarios - should be SAFE (motor protection kicks in)
    ("Brownout: 1.0V (Safe)", 1.0, 0.3, "NORMAL"),
    ("Brownout: 0.8V (Safe)", 0.8, 0.2, "NORMAL"),
    ("Brownout: 1.2V recovery", 1.2, 0.4, "NORMAL"),
    
    # RESONANCE TRAPS: Vibration spikes at specific voltages are NORMAL physics
    ("Resonance @ 3.5V (Normal)", 3.5, 1.8, "NORMAL"),
    ("Resonance @ 3.5V (Higher)", 3.5, 2.2, "NORMAL"),
    ("Resonance @ 3.3V (Normal)", 3.3, 1.5, "NORMAL"),
    
    # SENSOR GHOSTS: 0.0 vibration at high voltage = sensor failure = FAULT
    ("Sensor Ghost: 5.0V/0.0vib (FAULT)", 5.0, 0.0, "FAULT"),
    ("Sensor Ghost: 4.8V/0.0vib (FAULT)", 4.8, 0.0, "FAULT"),
    ("Sensor Ghost: 4.5V/0.05vib (FAULT)", 4.5, 0.05, "FAULT"),
]

# Test each case
results = []
for name, voltage, vibration, expected in physics_tests:
    # Normalize
    v_norm = voltage / voltage_max
    vib_norm = vibration / vibration_max
    X = np.array([[v_norm, vib_norm]], dtype=np.float32)
    
    # Predict
    X_pred = model.predict(X, verbose=0)
    error = np.mean((X - X_pred) ** 2)
    
    detected = "FAULT" if error > threshold else "NORMAL"
    correct = detected == expected
    
    status = "✓" if correct else "✗"
    results.append((name, voltage, vibration, expected, detected, error, correct))
    
    print(f"{status} {name}")
    print(f"    V={voltage:.1f}V, Vib={vibration:.1f} → {detected} (err={error:.6f})")
    print(f"    Expected: {expected}")
    print()

# Summary by category
print("=" * 60)
print("CATEGORY SUMMARY")
print("=" * 60)

brownout_correct = sum(1 for r in results if "Brownout" in r[0] and r[6])
resonance_correct = sum(1 for r in results if "Resonance" in r[0] and r[6])
ghost_correct = sum(1 for r in results if "Ghost" in r[0] and r[6])

print(f"  Brownouts:       {brownout_correct}/3")
print(f"  Resonance Traps: {resonance_correct}/3")
print(f"  Sensor Ghosts:   {ghost_correct}/3")
print(f"  TOTAL:           {sum(1 for r in results if r[6])}/9")
