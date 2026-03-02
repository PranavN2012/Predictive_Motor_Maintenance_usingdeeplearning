"""
Test saved model against independently generated dataset.
Writes all results to independent_results.txt
Now with feature engineering (5 inputs).
"""
import os, sys, numpy as np, pandas as pd, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow import keras
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Feature engineering — must match training
VI_RATIO_MAX = 5.0

def engineer_features(X_raw):
    V   = X_raw[:, 0]
    Vib = X_raw[:, 1]
    I   = X_raw[:, 2]
    vi_ratio = np.where(I > 0.02, V / I, VI_RATIO_MAX)
    vi_ratio = np.clip(vi_ratio, 0, VI_RATIO_MAX) / VI_RATIO_MAX
    power = V * I
    return np.column_stack([V, Vib, I, vi_ratio, power]).astype(np.float32)

class Tee:
    def __init__(self, fname):
        self.file = open(fname, 'w', encoding='utf-8')
        self.stdout = sys.stdout
    def write(self, text):
        self.file.write(text)
        self.stdout.write(text)
    def flush(self):
        self.file.flush()
        self.stdout.flush()

sys.stdout = Tee('independent_results.txt')

df = pd.read_csv('independent_test.csv')
print(f"Independent Dataset: {len(df)} samples")
print(f"Normal: {(df['is_fault']==0).sum()}, Anomaly: {(df['is_fault']==1).sum()}")

model = keras.models.load_model('output/model.keras')
with open('output/model_params.json') as f:
    params = json.load(f)

# Normalize raw values
X_raw = np.column_stack([
    df['voltage'].values / 5.0,
    df['vibration'].values / 10.0,  # Independent generator uses VIB_MAX=10
    df['current'].values / 5.0
]).astype(np.float32)

# Apply feature engineering
X = engineer_features(X_raw)
y = df['is_fault'].values.astype(int)

preds = model.predict(X, verbose=0)
errors = np.mean((X - preds)**2, axis=1)

tl = params['threshold_low']
th = params['threshold_high']

nz = int(np.sum(errors <= tl))
uz = int(np.sum((errors > tl) & (errors <= th)))
az = int(np.sum(errors > th))

print(f"\nZONE DISTRIBUTION:")
print(f"  NORMAL:    {nz} ({nz/len(y)*100:.1f}%)")
print(f"  UNCERTAIN: {uz} ({uz/len(y)*100:.1f}%)")
print(f"  ANOMALY:   {az} ({az/len(y)*100:.1f}%)")

for label, thr in [("LOW", tl), ("HIGH", th)]:
    yp = (errors > thr).astype(int)
    a = accuracy_score(y, yp)
    p = precision_score(y, yp, zero_division=0)
    r = recall_score(y, yp, zero_division=0)
    f = f1_score(y, yp, zero_division=0)
    cm = confusion_matrix(y, yp)
    print(f"\n--- {label} THRESHOLD ({thr:.6f}) ---")
    print(f"  Accuracy:  {a*100:.1f}%")
    print(f"  Precision: {p*100:.1f}%")
    print(f"  Recall:    {r*100:.1f}%")
    print(f"  F1 Score:  {f*100:.1f}%")
    print(f"  TP={cm[1][1]} FP={cm[0][1]} FN={cm[1][0]} TN={cm[0][0]}")

print("\nDONE")
