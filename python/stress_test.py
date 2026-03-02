"""
EXHAUSTIVE STRESS TEST - All Worst-Case Scenarios
Tests model against every possible edge case and rare physics situation
Now includes current sensor (3rd input) and current-based fault detection
"""
import numpy as np
import json
from tensorflow import keras
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = keras.models.load_model('output/model.keras')
with open('output/model_params.json', 'r') as f:
    params = json.load(f)

threshold = params['threshold']
V_MAX, VIB_MAX, I_MAX = 5.0, 4.0, 5.0

def test(name, v, vib, cur, expected):
    X = np.array([[v/V_MAX, vib/VIB_MAX, cur/I_MAX]], dtype=np.float32)
    err = np.mean((X - model.predict(X, verbose=0))**2)
    detected = "FAULT" if err > threshold else "NORMAL"
    ok = detected == expected
    return (name, v, vib, cur, expected, detected, err, ok)

print("=" * 75)
print("EXHAUSTIVE MODEL STRESS TEST (3-Input: Voltage + Vibration + Current)")
print("=" * 75)

tests = []

# ===== CATEGORY 1: BROWNOUT SCENARIOS (all should be NORMAL) =====
tests.append(("BROWNOUT: Critical low 0.5V", 0.5, 0.2, 0.15, "NORMAL"))
tests.append(("BROWNOUT: Recovery 1.0V", 1.0, 0.3, 0.3, "NORMAL"))
tests.append(("BROWNOUT: Marginal 1.5V", 1.5, 0.4, 0.5, "NORMAL"))
tests.append(("BROWNOUT: Flickering 0.8V", 0.8, 0.15, 0.2, "NORMAL"))

# ===== CATEGORY 2: RESONANCE TRAPS (all should be NORMAL) =====
tests.append(("RESONANCE: 3.5V peak", 3.5, 2.0, 1.4, "NORMAL"))
tests.append(("RESONANCE: 3.3V harmonic", 3.3, 1.8, 1.3, "NORMAL"))
tests.append(("RESONANCE: 3.7V overtone", 3.7, 2.3, 1.5, "NORMAL"))
tests.append(("RESONANCE: 3.4V with 2.5 vib", 3.4, 2.5, 1.4, "NORMAL"))

# ===== CATEGORY 3: SENSOR GHOSTS (all should be FAULT) =====
tests.append(("GHOST: 5.0V/0.0vib", 5.0, 0.0, 2.0, "FAULT"))
tests.append(("GHOST: 4.8V/0.02vib", 4.8, 0.02, 1.9, "FAULT"))
tests.append(("GHOST: 4.5V/0.05vib", 4.5, 0.05, 1.8, "FAULT"))
tests.append(("GHOST: 4.3V/0.08vib", 4.3, 0.08, 1.7, "FAULT"))

# ===== CATEGORY 4: EXTREME BOUNDARIES =====
tests.append(("EXTREME: Both at absolute zero", 0.0, 0.0, 0.0, "FAULT"))
tests.append(("EXTREME: Max voltage, max vib", 5.0, 4.0, 4.5, "FAULT"))
tests.append(("EXTREME: Max voltage only", 5.0, 1.0, 2.0, "FAULT"))
tests.append(("EXTREME: Max vibration only", 3.0, 4.0, 1.2, "FAULT"))

# ===== CATEGORY 5: RARE PHYSICS FAILURES =====
tests.append(("RARE: Voltage collapse + shake", 0.3, 2.5, 0.1, "FAULT"))
tests.append(("RARE: Near-zero + high vib", 0.2, 3.0, 0.05, "FAULT"))
tests.append(("RARE: Overvolt + resonance", 4.9, 2.8, 3.5, "FAULT"))
tests.append(("RARE: Surge + mechanical fail", 4.7, 3.5, 4.0, "FAULT"))

# ===== CATEGORY 6: NORMAL OPERATING RANGE =====
tests.append(("NORMAL: Idle", 2.5, 0.1, 0.2, "NORMAL"))
tests.append(("NORMAL: Light load", 3.0, 0.4, 1.2, "NORMAL"))
tests.append(("NORMAL: Medium load", 3.5, 0.8, 1.4, "NORMAL"))
tests.append(("NORMAL: High load", 4.2, 1.2, 2.0, "NORMAL"))
tests.append(("NORMAL: Peak efficiency", 3.8, 1.0, 1.6, "NORMAL"))

# ===== CATEGORY 7: TRANSITION BOUNDARIES =====
tests.append(("BOUNDARY: Just below overvolt", 4.4, 0.9, 1.8, "NORMAL"))
tests.append(("BOUNDARY: Just above brownout", 1.6, 0.5, 0.5, "NORMAL"))
tests.append(("BOUNDARY: Just below fault vib", 3.5, 1.5, 1.4, "NORMAL"))
tests.append(("BOUNDARY: Near resonance edge", 3.2, 1.4, 1.3, "NORMAL"))

# ===== CATEGORY 8: SHORT CIRCUIT (NEW - current-based) =====
tests.append(("SHORTCIRCUIT: High I at 3V", 3.0, 0.5, 4.5, "FAULT"))
tests.append(("SHORTCIRCUIT: Max I at 3.5V", 3.5, 0.8, 5.0, "FAULT"))
tests.append(("SHORTCIRCUIT: High I at 4V", 4.0, 1.0, 4.2, "FAULT"))
tests.append(("SHORTCIRCUIT: Extreme I at idle", 2.5, 0.2, 4.8, "FAULT"))

# ===== CATEGORY 9: OPEN CIRCUIT (NEW - current-based) =====
tests.append(("OPENCIRCUIT: No I at 3.5V", 3.5, 0.05, 0.02, "FAULT"))
tests.append(("OPENCIRCUIT: No I at 4.0V", 4.0, 0.03, 0.01, "FAULT"))
tests.append(("OPENCIRCUIT: No I at 4.5V", 4.5, 0.02, 0.0, "FAULT"))
tests.append(("OPENCIRCUIT: No I at 3.0V", 3.0, 0.1, 0.03, "FAULT"))

# ===== CATEGORY 10: CURRENT MISMATCH (NEW) =====
tests.append(("MISMATCH: Low V, high I", 2.0, 0.3, 3.5, "FAULT"))
tests.append(("MISMATCH: High V, very low I", 4.5, 1.0, 0.1, "FAULT"))
tests.append(("MISMATCH: Normal V, extreme I", 3.5, 0.5, 4.8, "FAULT"))

# ===== CATEGORY 11: CHAOTIC/RANDOM STRESS =====
np.random.seed(123)
for i in range(5):
    v = np.random.uniform(0, 5)
    vib = np.random.uniform(0, 4)
    cur = np.random.uniform(0, 5)
    # Heuristic: fault if extreme voltage, vibration, current, or mismatches
    is_fault = ((v < 0.4) or (v > 4.5) or (vib > 2.5) or 
                (v > 4.2 and vib < 0.1) or (cur > 3.5) or 
                (v > 3.0 and cur < 0.05))
    exp = "FAULT" if is_fault else "NORMAL"
    tests.append((f"RANDOM_{i}: V={v:.2f} Vib={vib:.2f} I={cur:.2f}", v, vib, cur, exp))

# Run all tests
results = [test(*t) for t in tests]

# Print results by category
categories = ["BROWNOUT", "RESONANCE", "GHOST", "EXTREME", "RARE", "NORMAL", 
              "BOUNDARY", "SHORTCIRCUIT", "OPENCIRCUIT", "MISMATCH", "RANDOM"]
for cat in categories:
    cat_results = [r for r in results if cat in r[0]]
    passed = sum(1 for r in cat_results if r[7])
    total = len(cat_results)
    print(f"\n{cat}: {passed}/{total}")
    for r in cat_results:
        status = "✓" if r[7] else "✗"
        print(f"  {status} {r[0]:42} → {r[5]:6} (exp:{r[4]:6}) err={r[6]:.6f}")

# Final summary
total_passed = sum(1 for r in results if r[7])
total_tests = len(results)
print("\n" + "=" * 75)
print(f"TOTAL: {total_passed}/{total_tests} ({100*total_passed/total_tests:.1f}%)")
print("=" * 75)
