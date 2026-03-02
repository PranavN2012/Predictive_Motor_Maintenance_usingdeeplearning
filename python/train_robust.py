"""Train on Robust Physics Dataset"""
import numpy as np
import json
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2

print("Loading robust physics dataset...")
X = np.load('X_robust.npy').astype(np.float32)
y = np.load('y_robust.npy')
X_normal = X[y == 0]
print(f"Training on {len(X_normal)} normal samples")

split = int(0.8 * len(X_normal))
X_train, X_val = X_normal[:split], X_normal[split:]

noise = 0.1
X_train_n = np.clip(X_train + noise * np.random.normal(size=X_train.shape), 0, 1)
X_val_n = np.clip(X_val + noise * np.random.normal(size=X_val.shape), 0, 1)

# L2 Regularization to prevent overfitting
reg = l2(0.0001)

model = keras.Sequential([
    layers.Input(shape=(2,)),
    layers.Dense(8, activation='relu', kernel_regularizer=reg),
    layers.Dense(4, activation='relu', kernel_regularizer=reg),
    layers.Dense(8, activation='relu', kernel_regularizer=reg),
    layers.Dense(2, activation='sigmoid')
])
model.compile(optimizer='adam', loss='mse')

# Callbacks for better training
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint('output/best_model.keras', monitor='val_loss', save_best_only=True, verbose=1)
]

print("Training with Early Stopping and L2 Regularization...")
model.fit(
    X_train_n, X_train, 
    epochs=100, 
    batch_size=64, 
    validation_data=(X_val_n, X_val), 
    callbacks=callbacks,
    verbose=1
)

# Load best model for evaluation
model = keras.models.load_model('output/best_model.keras')

errors = np.mean((X_val - model.predict(X_val, verbose=0))**2, axis=1)
threshold = np.percentile(errors, 95)
print(f"\nThreshold: {threshold:.6f}")

preds = (np.mean((X - model.predict(X, verbose=0))**2, axis=1) > threshold).astype(int)
tp = np.sum((preds==1) & (y==1))
tn = np.sum((preds==0) & (y==0))
fp = np.sum((preds==1) & (y==0))
fn = np.sum((preds==0) & (y==1))

acc = (tp+tn)/len(y)
prec = tp/(tp+fp) if (tp+fp)>0 else 0
recall = tp/(tp+fn) if (tp+fn)>0 else 0
f1 = 2*prec*recall/(prec+recall) if (prec+recall)>0 else 0

print(f"\nAccuracy:  {acc*100:.1f}%")
print(f"Precision: {prec*100:.1f}%")
print(f"Recall:    {recall*100:.1f}%")
print(f"F1:        {f1*100:.1f}%")

model.save('output/model.keras')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite = converter.convert()
with open('output/model.tflite', 'wb') as f: f.write(tflite)

with open('output/model_params.json', 'w') as f:
    json.dump({'threshold': float(threshold), 'voltage_max': 5.0, 'vibration_max': 4.0, 'accuracy': float(acc), 'precision': float(prec), 'recall': float(recall), 'f1': float(f1)}, f, indent=2)

print(f"\n✓ Model saved ({len(tflite)} bytes TFLite)")
