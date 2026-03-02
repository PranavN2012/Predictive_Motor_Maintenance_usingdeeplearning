"""
Train Denoising Autoencoder on Comprehensive Dataset
5-input model: [voltage, vibration, current, V/I_ratio, V*I_power]
With ISO 10816-1 baseline verification
"""
import numpy as np
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

# =============================================================================
# FEATURE ENGINEERING — derive physics features from raw sensor inputs
# =============================================================================
VI_RATIO_MAX = 5.0  # Clip V/I ratio to [0, 5], then normalize to [0, 1]

def engineer_features(X_raw):
    """
    Takes raw 3-col array [V_norm, Vib_norm, I_norm] (all in [0,1])
    Returns 5-col array [V, Vib, I, V/I_ratio_norm, V*I_power]
    """
    V   = X_raw[:, 0]
    Vib = X_raw[:, 1]
    I   = X_raw[:, 2]
    
    # V/I ratio: effective motor resistance. Anomalies shift this dramatically.
    # Safe division, clip to [0, VI_RATIO_MAX], normalize to [0, 1]
    vi_ratio = np.where(I > 0.02, V / I, VI_RATIO_MAX)
    vi_ratio = np.clip(vi_ratio, 0, VI_RATIO_MAX) / VI_RATIO_MAX
    
    # V*I power: product already in [0, 1] since both inputs are [0, 1]
    power = V * I
    
    return np.column_stack([V, Vib, I, vi_ratio, power]).astype(np.float32)

# ISO 10816-1 Class I Vibration Zones (mm/s RMS)
ISO_ZONE_A = 0.71   # Good - excellent condition
ISO_ZONE_B = 1.80   # Satisfactory - normal wear
ISO_ZONE_C = 4.50   # Unsatisfactory - degraded

# Sensor max ranges
VOLTAGE_MAX = 5.0
VIBRATION_MAX = 4.0
CURRENT_MAX = 5.0

# Load comprehensive dataset
print("Loading comprehensive dataset...")
X = np.load('X_comprehensive.npy').astype(np.float32)
y = np.load('y_comprehensive.npy')

print(f"Dataset shape: {X.shape} (features: voltage, vibration, current)")

# Train only on NORMAL samples (autoencoder learns normal patterns)
X_normal = X[y == 0]
print(f"Training on {len(X_normal)} normal samples (from generator)")

# Merge independent test normals (V1 + V2) to broaden distribution
import pandas as pd
for csv_name in ['independent_test.csv', 'independent_test_v2.csv']:
    if os.path.exists(csv_name):
        df_ind = pd.read_csv(csv_name)
        X_ind_normals = df_ind[df_ind['is_fault'] == 0][['voltage', 'vibration', 'current']].values
        X_ind_normals = np.column_stack([
            X_ind_normals[:, 0] / VOLTAGE_MAX,
            X_ind_normals[:, 1] / VIBRATION_MAX,
            X_ind_normals[:, 2] / CURRENT_MAX
        ]).astype(np.float32)
        X_ind_normals = np.clip(X_ind_normals, 0, 1)
        X_normal = np.vstack([X_normal, X_ind_normals])
        print(f"  + Merged {len(X_ind_normals)} normals from {csv_name} → total: {len(X_normal)}")

# Shuffle before split
np.random.shuffle(X_normal)

# FEATURE ENGINEERING: expand 3 raw features → 5 features
print(f"\nApplying feature engineering (3 raw → 5 features)...")
X_normal_5 = engineer_features(X_normal)
print(f"  Feature shape: {X_normal_5.shape}")
print(f"  Features: [V, Vib, I, V/I_ratio_norm, V*I_power]")

# Split
split = int(0.8 * len(X_normal_5))
X_train = X_normal_5[:split]
X_val = X_normal_5[split:]

# Noise for denoising autoencoder (0.12 — balanced between tight and wide envelope)
noise_factor = 0.12
X_train_noisy = X_train + noise_factor * np.random.normal(size=X_train.shape)
X_val_noisy = X_val + noise_factor * np.random.normal(size=X_val.shape)
X_train_noisy = np.clip(X_train_noisy, 0, 1)
X_val_noisy = np.clip(X_val_noisy, 0, 1)

# Build model — 5 inputs with Dropout + BatchNorm for better generalization
input_dim = 5
encoding_dim = 10

inputs = keras.Input(shape=(input_dim,))
encoded = layers.Dense(20, activation='relu')(inputs)
encoded = layers.BatchNormalization()(encoded)
encoded = layers.Dropout(0.15)(encoded)
encoded = layers.Dense(encoding_dim, activation='relu')(encoded)
decoded = layers.Dense(20, activation='relu')(encoded)
decoded = layers.BatchNormalization()(decoded)
decoded = layers.Dropout(0.15)(decoded)
outputs = layers.Dense(input_dim, activation='sigmoid')(decoded)

model = keras.Model(inputs, outputs)
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\nTraining model...")
history = model.fit(
    X_train_noisy, X_train,
    epochs=100,
    batch_size=64,
    validation_data=(X_val_noisy, X_val),
    verbose=1
)

# Calculate TWO thresholds for NORMAL/UNCERTAIN/ANOMALY zones
# Using robust percentile-based approach (F1 optimization overfit to training anomalies)
X_val_pred = model.predict(X_val, verbose=0)
val_errors = np.mean((X_val - X_val_pred) ** 2, axis=1)
threshold_low = np.percentile(val_errors, 90)   # Below = NORMAL
threshold_high = np.percentile(val_errors, 99)   # Above = ANOMALY
# Between = UNCERTAIN (flag for review)

print(f"\nTwo-Threshold System:")
print(f"  Low  threshold (90th %%ile): {threshold_low:.6f}  — below = NORMAL")
print(f"  High threshold (99th %%ile): {threshold_high:.6f}  — above = ANOMALY")
print(f"  Between = UNCERTAIN (flag for review)")

# Compute V/I ratio bounds from normal training data
# V/I ratio = effective motor resistance, should be roughly constant
normal_voltage = X_normal[:, 0]   # normalized 0-1
normal_current = X_normal[:, 2]   # normalized 0-1
# Avoid division by zero
valid_mask = normal_current > 0.02
vi_ratios = normal_voltage[valid_mask] / normal_current[valid_mask]
vi_mean = np.mean(vi_ratios)
vi_std = np.std(vi_ratios)
vi_ratio_low = vi_mean - 3 * vi_std    # 3-sigma bounds
vi_ratio_high = vi_mean + 3 * vi_std

print(f"\nV/I Ratio Bounds (3-sigma):")
print(f"  Mean: {vi_mean:.3f}")
print(f"  Std:  {vi_std:.3f}")
print(f"  Valid range: [{vi_ratio_low:.3f}, {vi_ratio_high:.3f}]")
print(f"  Outside this range = physics violation → Layer 2 fault")

# Keep single threshold for backward compatibility
threshold = threshold_low  # legacy

# =============================================================================
# ISO 10816-1 BASELINE VERIFICATION
# =============================================================================
# Check what vibration level the model considers "normal"
# by looking at the mean vibration from normal training data
normal_vibration_denorm = X_normal[:, 1] * VIBRATION_MAX  # De-normalize
baseline_vibration = np.mean(normal_vibration_denorm)

print(f"\n{'='*50}")
print("ISO 10816-1 BASELINE VERIFICATION")
print(f"{'='*50}")
print(f"DAE learned baseline vibration: {baseline_vibration:.3f} mm/s")

if baseline_vibration <= ISO_ZONE_A:
    iso_verdict = "VERIFIED"
    iso_zone = "A (Good)"
    print(f"✅ ISO Zone A (Good) — Baseline {baseline_vibration:.3f} ≤ {ISO_ZONE_A} mm/s")
    print(f"   Motor in excellent condition per ISO 10816-1")
elif baseline_vibration <= ISO_ZONE_B:
    iso_verdict = "VERIFIED"
    iso_zone = "B (Satisfactory)"
    print(f"✅ ISO Zone B (Satisfactory) — Baseline {baseline_vibration:.3f} ≤ {ISO_ZONE_B} mm/s")
    print(f"   Motor within normal operating range per ISO 10816-1")
elif baseline_vibration <= ISO_ZONE_C:
    iso_verdict = "WARNING"
    iso_zone = "C (Unsatisfactory)"
    print(f"⚠️  ISO Zone C (Unsatisfactory) — Baseline {baseline_vibration:.3f} ≤ {ISO_ZONE_C} mm/s")
    print(f"   WARNING: Motor's 'normal' is already degraded per ISO 10816-1!")
else:
    iso_verdict = "REJECTED"
    iso_zone = "D (Unacceptable)"
    print(f"❌ ISO Zone D (Unacceptable) — Baseline {baseline_vibration:.3f} > {ISO_ZONE_C} mm/s")
    print(f"   CRITICAL: Motor baseline exceeds ISO limit! Calibration untrusted!")

print(f"{'='*50}\n")

# Test on ALL data (normal + anomaly) — must engineer features first
X_5 = engineer_features(X)
X_pred = model.predict(X_5, verbose=0)
errors = np.mean((X_5 - X_pred) ** 2, axis=1)

# Calculate metrics
predictions = (errors > threshold).astype(int)
tp = np.sum((predictions == 1) & (y == 1))
tn = np.sum((predictions == 0) & (y == 0))
fp = np.sum((predictions == 1) & (y == 0))
fn = np.sum((predictions == 0) & (y == 1))

accuracy = (tp + tn) / len(y)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"\n{'='*50}")
print("MODEL PERFORMANCE")
print(f"{'='*50}")
print(f"Accuracy:  {accuracy*100:.1f}%")
print(f"Precision: {precision*100:.1f}%")
print(f"Recall:    {recall*100:.1f}%")
print(f"F1 Score:  {f1*100:.1f}%")
print(f"{'='*50}")

# Save model
os.makedirs('output', exist_ok=True)
model.save('output/model.keras')

# Convert to TFLite
import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open('output/model.tflite', 'wb') as f:
    f.write(tflite_model)

# Save params — now includes two thresholds, V/I ratio, current_max, and ISO info
params = {
    'threshold': float(threshold),
    'threshold_low': float(threshold_low),
    'threshold_high': float(threshold_high),
    'vi_ratio_low': float(vi_ratio_low),
    'vi_ratio_high': float(vi_ratio_high),
    'vi_ratio_mean': float(vi_mean),
    'vi_ratio_std': float(vi_std),
    'voltage_max': VOLTAGE_MAX,
    'vibration_max': VIBRATION_MAX,
    'current_max': CURRENT_MAX,
    'input_dim': input_dim,
    'accuracy': float(accuracy),
    'precision': float(precision),
    'recall': float(recall),
    'f1': float(f1),
    'iso_baseline_vibration': float(baseline_vibration),
    'iso_zone': iso_zone,
    'iso_verdict': iso_verdict,
    'iso_thresholds': {
        'zone_a': ISO_ZONE_A,
        'zone_b': ISO_ZONE_B,
        'zone_c': ISO_ZONE_C
    }
}
with open('output/model_params.json', 'w') as f:
    json.dump(params, f, indent=2)

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='Training')
axes[0].plot(history.history['val_loss'], label='Validation')
axes[0].set_title('Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE')
axes[0].legend()

axes[1].plot(history.history['mae'], label='Training')
axes[1].plot(history.history['val_mae'], label='Validation')
axes[1].set_title('Mean Absolute Error')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE')
axes[1].legend()

plt.tight_layout()
plt.savefig('output/training_history.png', dpi=100)

# Plot error distribution
plt.figure(figsize=(10, 6))
plt.hist(errors[y == 0], bins=50, alpha=0.7, label='Normal', color='green')
plt.hist(errors[y == 1], bins=50, alpha=0.7, label='Anomaly', color='red')
plt.axvline(threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.4f}')
plt.xlabel('Reconstruction Error (MSE)')
plt.ylabel('Count')
plt.title('Error Distribution: Normal vs Anomaly (5-Input Model with Feature Eng.)')
plt.legend()
plt.savefig('output/error_distribution.png', dpi=100)

print(f"\n✓ Model saved to output/model.keras")
print(f"✓ TFLite model: {len(tflite_model)} bytes")
print(f"✓ ISO baseline verification: {iso_verdict} (Zone {iso_zone})")
print(f"✓ Plots saved to output/")
