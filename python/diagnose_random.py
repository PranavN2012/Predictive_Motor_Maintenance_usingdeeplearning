"""
Diagnose which random test cases are failing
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
V_MAX, VIB_MAX = 5.0, 4.0

print("=" * 70)
print("RANDOM TEST CASE DIAGNOSIS")
print("=" * 70)
print(f"Threshold: {threshold:.6f}")
print()

# Same random seed as stress_test.py
np.random.seed(123)

for i in range(5):
    v = np.random.uniform(0, 5)
    vib = np.random.uniform(0, 4)
    
    # Heuristic from stress test
    is_fault = (v < 0.4) or (v > 4.5) or (vib > 2.5) or (v > 4.2 and vib < 0.1)
    expected = "FAULT" if is_fault else "NORMAL"
    
    # Model prediction
    X = np.array([[v/V_MAX, vib/VIB_MAX]], dtype=np.float32)
    err = np.mean((X - model.predict(X, verbose=0))**2)
    detected = "FAULT" if err > threshold else "NORMAL"
    
    correct = detected == expected
    status = "✓" if correct else "✗ FAILED"
    
    print(f"Random {i}: V={v:.3f}V, Vib={vib:.3f}")
    print(f"  Heuristic reason: v<0.4={v<0.4}, v>4.5={v>4.5}, vib>2.5={vib>2.5}, ghost={v>4.2 and vib<0.1}")
    print(f"  Expected: {expected}, Detected: {detected}, Error: {err:.6f}")
    print(f"  {status}")
    print()
