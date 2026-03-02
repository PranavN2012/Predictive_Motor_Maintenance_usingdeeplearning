"""
Diagnose WHY the model drops on independent data.
"""
import os, numpy as np, pandas as pd, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow import keras

# Load training data
X_train = np.load('X_comprehensive.npy').astype(np.float32)
y_train = np.load('y_comprehensive.npy')

# Load independent data (normalize same way)
df = pd.read_csv('independent_test.csv')
X_ind = np.column_stack([df['voltage']/5.0, df['vibration']/10.0, df['current']/5.0]).astype(np.float32)
y_ind = df['is_fault'].values

# Load model
model = keras.models.load_model('output/model.keras')
with open('output/model_params.json') as f:
    params = json.load(f)
tl = params['threshold_low']
th = params['threshold_high']

out = []
def p(s):
    out.append(s)
    print(s)

p("="*60)
p("DISTRIBUTION COMPARISON: TRAINING vs INDEPENDENT")
p("="*60)

names = ['Voltage(norm)', 'Vibration(norm)', 'Current(norm)']

p("\n--- NORMAL samples ---")
Xn_tr = X_train[y_train==0]
Xn_in = X_ind[y_ind==0]
p(f"{'Feature':<18} {'Train mean':>10} {'Train std':>10} {'Indep mean':>10} {'Indep std':>10} {'GAP':>8}")
for i, nm in enumerate(names):
    gap = abs(Xn_tr[:,i].mean() - Xn_in[:,i].mean())
    p(f"{nm:<18} {Xn_tr[:,i].mean():>10.3f} {Xn_tr[:,i].std():>10.3f} {Xn_in[:,i].mean():>10.3f} {Xn_in[:,i].std():>10.3f} {gap:>8.3f}")

p("\n--- ANOMALY samples ---")
Xa_tr = X_train[y_train==1]
Xa_in = X_ind[y_ind==1]
p(f"{'Feature':<18} {'Train mean':>10} {'Train std':>10} {'Indep mean':>10} {'Indep std':>10} {'GAP':>8}")
for i, nm in enumerate(names):
    gap = abs(Xa_tr[:,i].mean() - Xa_in[:,i].mean())
    p(f"{nm:<18} {Xa_tr[:,i].mean():>10.3f} {Xa_tr[:,i].std():>10.3f} {Xa_in[:,i].mean():>10.3f} {Xa_in[:,i].std():>10.3f} {gap:>8.3f}")

# V/I ratios
p("\n--- V/I Ratio (Normal) ---")
mask_tr = Xn_tr[:,2] > 0.02
mask_in = Xn_in[:,2] > 0.02
vi_tr = Xn_tr[mask_tr,0] / Xn_tr[mask_tr,2]
vi_in = Xn_in[mask_in,0] / Xn_in[mask_in,2]
p(f"  Training: mean={vi_tr.mean():.3f} std={vi_tr.std():.3f}")
p(f"  Independent: mean={vi_in.mean():.3f} std={vi_in.std():.3f}")

# Error analysis on independent normals vs train normals
p("\n--- Reconstruction Error on NORMAL samples ---")
err_tr_n = np.mean((Xn_tr - model.predict(Xn_tr, verbose=0))**2, axis=1)
err_in_n = np.mean((Xn_in - model.predict(Xn_in, verbose=0))**2, axis=1)
p(f"  Training normals:     mean={err_tr_n.mean():.6f} std={err_tr_n.std():.6f}")
p(f"  Independent normals:  mean={err_in_n.mean():.6f} std={err_in_n.std():.6f}")
p(f"  Ratio: {err_in_n.mean()/err_tr_n.mean():.1f}x higher on independent data")
p(f"  Train normals flagged at low thr: {(err_tr_n > tl).sum()}/{len(err_tr_n)} ({(err_tr_n > tl).sum()/len(err_tr_n)*100:.1f}%)")
p(f"  Indep normals flagged at low thr: {(err_in_n > tl).sum()}/{len(err_in_n)} ({(err_in_n > tl).sum()/len(err_in_n)*100:.1f}%)")

# Find which independent normals get wrongly flagged
p("\n--- WHERE FALSE POSITIVES COME FROM ---")
fp_mask = (err_in_n > tl)
fp_data = Xn_in[fp_mask]
ok_data = Xn_in[~fp_mask]
p(f"  FP normals (flagged wrong): {fp_mask.sum()} samples")
p(f"  OK normals (correctly passed): {(~fp_mask).sum()} samples")
p(f"  FP mean voltage:   {fp_data[:,0].mean():.3f} vs OK: {ok_data[:,0].mean():.3f}")
p(f"  FP mean vibration: {fp_data[:,1].mean():.3f} vs OK: {ok_data[:,1].mean():.3f}")
p(f"  FP mean current:   {fp_data[:,2].mean():.3f} vs OK: {ok_data[:,2].mean():.3f}")

# Check idle samples specifically
p("\n--- IDLE/LOW-V NORMAL SAMPLES (root cause?) ---")
idle_tr = Xn_tr[Xn_tr[:,0] < 0.15]  # Voltage < 0.75V raw
idle_in = Xn_in[Xn_in[:,0] < 0.15]
p(f"  Training idle samples (<0.75V): {len(idle_tr)}")
p(f"  Independent idle samples (<0.75V): {len(idle_in)}")
if len(idle_in) > 0:
    err_idle = np.mean((idle_in - model.predict(idle_in, verbose=0))**2, axis=1)
    p(f"  Idle error: mean={err_idle.mean():.6f} (threshold={tl:.6f})")
    p(f"  Idle flagged: {(err_idle > tl).sum()}/{len(idle_in)} ({(err_idle > tl).sum()/len(idle_in)*100:.1f}%)")

# Degradation anomalies (hardest)
p("\n--- DEGRADATION ANOMALIES (hardest to detect) ---")
# These have vibration in 1.6-2.2mm/s raw = 0.16-0.22 normalized
deg_mask = (Xa_in[:,1] > 0.15) & (Xa_in[:,1] < 0.25) & (Xa_in[:,0] > 0.3)
deg_data = Xa_in[deg_mask]
if len(deg_data) > 0:
    err_deg = np.mean((deg_data - model.predict(deg_data, verbose=0))**2, axis=1)
    p(f"  Degradation-like anomalies: {len(deg_data)}")
    p(f"  Error: mean={err_deg.mean():.6f}")
    p(f"  Detected at low thr: {(err_deg > tl).sum()}/{len(deg_data)} ({(err_deg > tl).sum()/len(deg_data)*100:.1f}%)")
    p(f"  Detected at high thr: {(err_deg > th).sum()}/{len(deg_data)} ({(err_deg > th).sum()/len(deg_data)*100:.1f}%)")

with open('diagnosis_results.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out))
