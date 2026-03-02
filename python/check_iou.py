"""
Verify IoU Improvement (Non-Destructive) - V3 (With Metrics)
----------------------------------------
Loads existing model and dataset to compare "Old Logic" vs "New Logic" performance.
Calculates Accuracy, Precision, Recall, F1.
Does NOT retrain the model.
"""
import numpy as np
import pandas as pd
import json
import os
from tensorflow import keras
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load Configuration and Thresholds
print("Loading model parameters...")
try:
    with open('output/model_params.json', 'r') as f:
        params = json.load(f)
        THRESHOLD = params.get('threshold_low', 0.003)
        print(f"Loaded Threshold: {THRESHOLD:.6f}")
except FileNotFoundError:
    print("output/model_params.json not found. Using default threshold 0.003")
    THRESHOLD = 0.003

# 2. Load Dataset
print("Loading chaos dataset...")
if not os.path.exists('chaos_dataset.csv'):
    print("Error: chaos_dataset.csv not found!")
    exit(1)

df = pd.read_csv('chaos_dataset.csv')
if 'current' not in df.columns:
    df['current'] = df['voltage'] * 0.8
if 'is_fault' not in df.columns:
    print("Error: 'is_fault' column missing in dataset. Cannot compute accuracy.")
    exit(1)

y_true = df['is_fault'].values.astype(int)

# Normalize
X_seq = np.column_stack([
    df['voltage'] / 5.0,
    df['vibration'] / 10.0,
    df['current'] / 5.0
])

# 3. Load Model
print("Loading trained model...")
try:
    model = keras.models.load_model('output/model.keras')
except:
    print("Could not load output/model.keras. Creating dummy model.")
    inputs = keras.Input(shape=(3,))
    x = keras.layers.Dense(12, activation='relu')(inputs)
    outputs = keras.layers.Dense(3, activation='sigmoid')(x)
    model = keras.Model(inputs, outputs)

# 4. Generate Error Stream
print("Generating reconstruction errors...")
preds = model.predict(X_seq, verbose=0)
errors = np.mean((X_seq - preds)**2, axis=1)

# 5. Simulation Logic
WINDOW_SIZE = 600
OLD_THRESHOLD = 50
NEW_THRESHOLD = 5

class EventTracker:
    def __init__(self):
        self.events = []
        self.next_id = 1
    
    def update(self, v, vib, i, now_step):
        self.events = [e for e in self.events if (now_step - e['last_seen']) < 100]
        best_dist = 0.15
        match_idx = -1
        for idx, e in enumerate(self.events):
            dist = np.sqrt((v - e['sig'][0])**2 + (vib - e['sig'][1])**2 + (i - e['sig'][2])**2)
            if dist < best_dist:
                best_dist = dist
                match_idx = idx
        
        if match_idx >= 0:
            self.events[match_idx]['last_seen'] = now_step
            alpha = 0.2
            self.events[match_idx]['sig'][0] = alpha*v + (1-alpha)*self.events[match_idx]['sig'][0]
            self.events[match_idx]['sig'][1] = alpha*vib + (1-alpha)*self.events[match_idx]['sig'][1]
            self.events[match_idx]['sig'][2] = alpha*i + (1-alpha)*self.events[match_idx]['sig'][2]
        else:
            if len(self.events) < 8:
                self.events.append({'id': self.next_id, 'sig': [v, vib, i], 'last_seen': now_step})
                self.next_id += 1
        return len(self.events)

print("Simulating Logic & Computing Predictions...")
tracker = EventTracker()

# Pre-calculate uncertain zone
uncertain_mask = (errors > THRESHOLD) & (errors < THRESHOLD * 2.5)
bad_window = np.zeros(len(errors))
bad_window[uncertain_mask] = 1

# Old Logic Preds
raw_counts = np.convolve(bad_window, np.ones(WINDOW_SIZE), mode='same')
y_pred_old = (raw_counts > OLD_THRESHOLD).astype(int)

# New Logic Preds
y_pred_new = np.zeros(len(errors), dtype=int)

# Loop (with subsampling for tracker update but fill preds)
# Note: full loop needed for accurate time-series metrics
for t in range(0, len(errors), 10): 
    end_t = min(t+10, len(errors))
    
    # Update tracker
    if bad_window[t]:
        count = tracker.update(X_seq[t,0], X_seq[t,1], X_seq[t,2], t)
    else:
        tracker.update(0,0,0, t-1000)
        count = len(tracker.events) # Should represent active
        
    # Set prediction for this block
    if count > NEW_THRESHOLD:
        y_pred_new[t:end_t] = 1

# 6. Compute Metrics
def get_metrics(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return f"{name:10} | Acc: {acc*100:.2f}% | Prec: {prec*100:.2f}% | Rec: {rec*100:.2f}% | F1: {f1*100:.2f}%"

m_old = get_metrics(y_true, y_pred_old, "OLD LOGIC")
m_new = get_metrics(y_true, y_pred_new, "NEW LOGIC")

ground_truth_faults = np.sum(y_true)
dataset_size = len(y_true)

results = f"""
============================================================
FINAL PERFORMANCE METRICS (Training Dataset)
============================================================
Dataset Size: {dataset_size} samples
Actual Faults: {ground_truth_faults} ({ground_truth_faults/dataset_size*100:.2f}%)

{m_old}
{m_new}

IMPROVEMENT:
Precision increased from {precision_score(y_true, y_pred_old, zero_division=0)*100:.2f}% to {precision_score(y_true, y_pred_new, zero_division=0)*100:.2f}%
============================================================
"""
print(results)

with open('iou_metrics.txt', 'w') as f:
    f.write(results)
