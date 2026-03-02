"""
Final Model Test - Fresh accuracy/precision/recall/F1 scores
"""
import os, numpy as np, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedKFold

X = np.load('X_comprehensive.npy').astype(np.float32)
y = np.load('y_comprehensive.npy')

print(f"Dataset: {X.shape[0]} samples, Normal: {np.sum(y==0)}, Anomaly: {np.sum(y==1)}")

# Load saved model
model = keras.models.load_model('output/model.keras')

with open('output/model_params.json') as f:
    params = json.load(f)

X_pred = model.predict(X, verbose=0)
errors = np.mean((X - X_pred)**2, axis=1)

threshold_low = params['threshold_low']
threshold_high = params['threshold_high']

# Single threshold metrics
preds = (errors > threshold_low).astype(int)
tp = np.sum((preds==1)&(y==1)); tn = np.sum((preds==0)&(y==0))
fp = np.sum((preds==1)&(y==0)); fn = np.sum((preds==0)&(y==1))
acc = (tp+tn)/len(y)
prec = tp/(tp+fp) if (tp+fp)>0 else 0
rec = tp/(tp+fn) if (tp+fn)>0 else 0
f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0

print(f"\n{'='*55}")
print("SAVED MODEL — SINGLE THRESHOLD METRICS")
print(f"{'='*55}")
print(f"Threshold (Low):  {threshold_low:.6f}")
print(f"Threshold (High): {threshold_high:.6f}")
print(f"Accuracy:  {acc*100:.1f}%")
print(f"Precision: {prec*100:.1f}%")
print(f"Recall:    {rec*100:.1f}%")
print(f"F1 Score:  {f1*100:.1f}%")
print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")

# Two-threshold zone
normal_count = np.sum(errors <= threshold_low)
uncertain_count = np.sum((errors > threshold_low) & (errors <= threshold_high))
anomaly_count = np.sum(errors > threshold_high)
print(f"\n{'='*55}")
print("TWO-THRESHOLD ZONE DISTRIBUTION")
print(f"{'='*55}")
print(f"NORMAL    (err <= {threshold_low:.6f}): {normal_count} ({normal_count/len(y)*100:.1f}%)")
print(f"UNCERTAIN (between):                   {uncertain_count} ({uncertain_count/len(y)*100:.1f}%)")
print(f"ANOMALY   (err > {threshold_high:.6f}): {anomaly_count} ({anomaly_count/len(y)*100:.1f}%)")

# 5-Fold CV
print(f"\n{'='*55}")
print("5-FOLD CROSS-VALIDATION (fresh training each fold)")
print(f"{'='*55}")
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc, cv_prec, cv_rec, cv_f1 = [], [], [], []

for fold, (tr_idx, te_idx) in enumerate(kfold.split(X, y), 1):
    Xtr, Xte = X[tr_idx], X[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    Xn = Xtr[ytr == 0]
    Xnn = np.clip(Xn + 0.1 * np.random.normal(size=Xn.shape), 0, 1)
    
    inp = keras.Input(shape=(3,))
    e = layers.Dense(12, activation='relu')(inp)
    e = layers.Dense(6, activation='relu')(e)
    d = layers.Dense(12, activation='relu')(e)
    out = layers.Dense(3, activation='sigmoid')(d)
    m = keras.Model(inp, out)
    m.compile(optimizer='adam', loss='mse')
    m.fit(Xnn, Xn, epochs=50, batch_size=64, verbose=0)
    
    vp = m.predict(Xn, verbose=0)
    ve = np.mean((Xn - vp)**2, axis=1)
    thr = np.percentile(ve, 95)
    
    tp2 = m.predict(Xte, verbose=0)
    te2 = np.mean((Xte - tp2)**2, axis=1)
    yp = (te2 > thr).astype(int)
    
    t = np.sum((yp==1)&(yte==1))
    n = np.sum((yp==0)&(yte==0))
    f = np.sum((yp==1)&(yte==0))
    fn2 = np.sum((yp==0)&(yte==1))
    
    a = (t+n)/len(yte)
    p = t/(t+f) if (t+f)>0 else 0
    r = t/(t+fn2) if (t+fn2)>0 else 0
    f1v = 2*p*r/(p+r) if (p+r)>0 else 0
    
    cv_acc.append(a); cv_prec.append(p); cv_rec.append(r); cv_f1.append(f1v)
    print(f"  Fold {fold}: Acc={a*100:.1f}%  Prec={p*100:.1f}%  Rec={r*100:.1f}%  F1={f1v*100:.1f}%")

print(f"\n{'='*55}")
print("FINAL 5-FOLD CV AVERAGES")
print(f"{'='*55}")
print(f"Accuracy:  {np.mean(cv_acc)*100:.1f}% +/- {np.std(cv_acc)*100:.1f}%")
print(f"Precision: {np.mean(cv_prec)*100:.1f}% +/- {np.std(cv_prec)*100:.1f}%")
print(f"Recall:    {np.mean(cv_rec)*100:.1f}% +/- {np.std(cv_rec)*100:.1f}%")
print(f"F1 Score:  {np.mean(cv_f1)*100:.1f}% +/- {np.std(cv_f1)*100:.1f}%")
print(f"{'='*55}")
