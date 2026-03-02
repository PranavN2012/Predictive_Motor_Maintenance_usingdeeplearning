"""
TWIN MOTOR TRAP TEST - Extremely Tough Edge Cases
Simulates dual-motor interference, phase cancellation, and deceptive patterns
"""
import numpy as np
import json
from tensorflow import keras
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = keras.models.load_model('output/model.keras')
params = json.load(open('output/model_params.json'))
threshold, V_MAX, VIB_MAX = params['threshold'], 5.0, 4.0

def test(v, vib):
    X = np.array([[v/V_MAX, vib/VIB_MAX]], dtype=np.float32)
    err = np.mean((X - model.predict(X, verbose=0))**2)
    return "FAULT" if err > threshold else "NORMAL", err

print("=" * 70)
print("TWIN MOTOR TRAP TEST - Ultimate Challenge")
print("=" * 70)
print(f"Threshold: {threshold:.6f}\n")

tests = [
    # TWIN MOTOR INTERFERENCE - Two motors creating deceptive patterns
    ("Twin sync: Both at 3.0V, combined vib", 3.0, 1.8, "NORMAL"),
    ("Twin desync: Phase offset creates spike", 3.2, 2.4, "NORMAL"),
    ("Twin resonance: Harmonics amplify", 3.5, 2.6, "NORMAL"),
    
    # PHANTOM LOAD - Looks normal but isn't
    ("Phantom: Normal V, hidden fault vib", 3.5, 0.01, "FAULT"),
    ("Phantom: Perfect numbers, bad motor", 3.0, 0.0, "FAULT"),
    
    # MASKING FAULTS - Fault hidden by compensating values
    ("Mask: High V offset by low vib", 4.6, 0.1, "FAULT"),
    ("Mask: Low V offset by matching vib", 1.8, 0.4, "NORMAL"),
    
    # EDGE OSCILLATION - Values at exact boundaries
    ("Edge: 4.5V boundary", 4.5, 1.0, "NORMAL"),
    ("Edge: 4.51V just over", 4.51, 1.0, "FAULT"),
    ("Edge: Vib at 2.5 limit", 3.3, 2.5, "NORMAL"),
    ("Edge: Vib at 2.6 over", 3.3, 2.6, "FAULT"),
    
    # NOISE INJECTION - Random noise patterns
    ("Noise: Jitter in normal range", 3.1, 0.7, "NORMAL"),
    ("Noise: Spike during idle", 2.5, 1.5, "NORMAL"),
    
    # DRIFT SIMULATION - Gradual degradation
    ("Drift: Early warning", 4.0, 1.4, "NORMAL"),
    ("Drift: Pre-failure", 4.2, 1.8, "NORMAL"),
    ("Drift: Failure imminent", 4.4, 2.2, "FAULT"),
    
    # COLD START ANOMALY
    ("Cold: Initial surge", 4.8, 0.8, "FAULT"),
    ("Cold: Settling", 3.8, 1.2, "NORMAL"),
    
    # MICRO FAULTS - Barely detectable
    ("Micro: Tiny vib anomaly", 3.2, 2.55, "FAULT"),
    ("Micro: Slight overvolt", 4.55, 0.9, "FAULT"),
]

results = []
for name, v, vib, expected in tests:
    detected, err = test(v, vib)
    ok = detected == expected
    results.append((name, detected, expected, err, ok))
    status = "✓" if ok else "✗"
    print(f"{status} {name:40} V={v:.2f} Vib={vib:.2f}")
    print(f"    → {detected:6} (exp:{expected:6}) err={err:.6f}")

# Summary
passed = sum(1 for r in results if r[4])
total = len(results)

print("\n" + "=" * 70)
print(f"TWIN MOTOR TRAP RESULTS: {passed}/{total} ({100*passed/total:.1f}%)")
print("=" * 70)

# Category breakdown
categories = {
    "Twin Motor": [r for r in results if "Twin" in r[0]],
    "Phantom Load": [r for r in results if "Phantom" in r[0]],
    "Masking Faults": [r for r in results if "Mask" in r[0]],
    "Edge Oscillation": [r for r in results if "Edge" in r[0]],
    "Noise Injection": [r for r in results if "Noise" in r[0]],
    "Drift Simulation": [r for r in results if "Drift" in r[0]],
    "Cold Start": [r for r in results if "Cold" in r[0]],
    "Micro Faults": [r for r in results if "Micro" in r[0]],
}

print("\nBy Category:")
for cat, cat_results in categories.items():
    passed_cat = sum(1 for r in cat_results if r[4])
    print(f"  {cat:20}: {passed_cat}/{len(cat_results)}")
