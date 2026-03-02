"""
Training Script
Orchestrates dataset generation, model training, evaluation, and export.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import argparse

from chaos_dataset_generator import ChaosDatasetGenerator
from denoising_autoencoder import DenoisingAutoencoder


def train_model(
    days: int = 35,
    samples_per_day: int = 1000,
    epochs: int = 100,
    batch_size: int = 32,
    test_mode: bool = False,
    output_dir: str = 'output'
):
    """
    Complete training pipeline:
    1. Generate chaos dataset
    2. Train denoising autoencoder
    3. Evaluate on normal and fault data
    4. Export to TFLite
    """
    
    print("=" * 70)
    print("Context-Aware Predictive Maintenance - Model Training")
    print("=" * 70)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # =========================================================================
    # Step 1: Generate Dataset
    # =========================================================================
    print("\n[1/5] Generating Chaos Dataset...")
    
    if test_mode:
        days = 5
        samples_per_day = 100
        epochs = 10
    
    generator = ChaosDatasetGenerator(days=days, samples_per_day=samples_per_day)
    X, y_fault, df = generator.generate_normalized(include_faults=True)
    
    print(f"  Total samples: {len(X):,}")
    print(f"  Normal samples: {int((1-y_fault).sum()):,}")
    print(f"  Fault samples: {int(y_fault.sum()):,}")
    
    # Save dataset visualization
    generator.plot_dataset(df, save_path=os.path.join(output_dir, 'dataset_visualization.png'))
    
    # =========================================================================
    # Step 2: Prepare Training Data
    # =========================================================================
    print("\n[2/5] Preparing Training Data...")
    
    # Use only NORMAL data for training (autoencoder learns normal patterns)
    X_normal = X[y_fault == 0]
    X_fault = X[y_fault == 1]
    
    # Split normal data into train/val/test
    X_train, X_temp = train_test_split(X_normal, test_size=0.3, random_state=42)
    X_val, X_test_normal = train_test_split(X_temp, test_size=0.5, random_state=42)
    
    print(f"  Training samples: {len(X_train):,}")
    print(f"  Validation samples: {len(X_val):,}")
    print(f"  Test (normal) samples: {len(X_test_normal):,}")
    print(f"  Test (fault) samples: {len(X_fault):,}")
    
    # =========================================================================
    # Step 3: Train Model
    # =========================================================================
    print("\n[3/5] Training Denoising Autoencoder...")
    
    dae = DenoisingAutoencoder(
        input_dim=2,
        encoding_dim=4,
        noise_factor=0.1,
        learning_rate=0.001
    )
    dae.build_model()
    
    print("\nModel Architecture:")
    print(dae.get_model_summary())
    
    history = dae.train(
        X_train,
        X_val=X_val,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Plot training history
    plot_training_history(history, os.path.join(output_dir, 'training_history.png'))
    
    # =========================================================================
    # Step 4: Evaluate Model
    # =========================================================================
    print("\n[4/5] Evaluating Model...")
    
    # Set threshold based on validation data
    dae.set_threshold(X_val, percentile=95)
    
    # Evaluate on test sets
    errors_normal = dae.calculate_reconstruction_error(X_test_normal)
    errors_fault = dae.calculate_reconstruction_error(X_fault)
    
    # Calculate metrics
    is_anomaly_normal, conf_normal = dae.predict_anomaly(X_test_normal)
    is_anomaly_fault, conf_fault = dae.predict_anomaly(X_fault)
    
    # Accuracy metrics
    true_negatives = (~is_anomaly_normal).sum()
    false_positives = is_anomaly_normal.sum()
    true_positives = is_anomaly_fault.sum()
    false_negatives = (~is_anomaly_fault).sum()
    
    accuracy = (true_positives + true_negatives) / (len(is_anomaly_normal) + len(is_anomaly_fault))
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n  Performance Metrics:")
    print(f"    Accuracy: {accuracy:.2%}")
    print(f"    Precision: {precision:.2%}")
    print(f"    Recall: {recall:.2%}")
    print(f"    F1 Score: {f1:.2%}")
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives: {true_negatives}")
    print(f"    False Positives: {false_positives}")
    print(f"    True Positives: {true_positives}")
    print(f"    False Negatives: {false_negatives}")
    print(f"\n  Confidence Scores:")
    print(f"    Normal data avg confidence: {conf_normal.mean():.2%}")
    print(f"    Fault data avg confidence: {conf_fault.mean():.2%}")
    
    # Plot error distributions
    plot_error_distribution(
        errors_normal, errors_fault, dae.threshold,
        os.path.join(output_dir, 'error_distribution.png')
    )
    
    # =========================================================================
    # Step 5: Export Model
    # =========================================================================
    print("\n[5/5] Exporting Model...")
    
    # Save Keras model
    keras_path = os.path.join(output_dir, 'model.keras')
    dae.save_model(keras_path)
    
    # Export to TFLite
    tflite_path = os.path.join(output_dir, 'model.tflite')
    dae.export_to_tflite(tflite_path, quantize=True)
    
    # Save threshold and normalization params
    save_model_params(
        output_dir,
        threshold=dae.threshold,
        voltage_max=generator.normalization_params['voltage_max'],
        vibration_max=generator.normalization_params['vibration_max'],
        accuracy=accuracy,
        f1=f1
    )
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"\nOutput files in '{output_dir}':")
    for f in os.listdir(output_dir):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"  - {f} ({size:,} bytes)")
    
    return dae, generator


def plot_training_history(history, save_path: str):
    """Plot and save training history."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Training MAE')
    if 'val_mae' in history.history:
        axes[1].plot(history.history['val_mae'], label='Validation MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].set_title('Mean Absolute Error')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training history saved to {save_path}")


def plot_error_distribution(errors_normal, errors_fault, threshold, save_path: str):
    """Plot reconstruction error distributions."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot histograms
    ax.hist(errors_normal, bins=50, alpha=0.7, label='Normal', color='green', density=True)
    ax.hist(errors_fault, bins=50, alpha=0.7, label='Fault', color='red', density=True)
    
    # Plot threshold
    ax.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
    
    ax.set_xlabel('Reconstruction Error (MSE)')
    ax.set_ylabel('Density')
    ax.set_title('Reconstruction Error Distribution: Normal vs Fault')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Error distribution saved to {save_path}")


def save_model_params(output_dir: str, **params):
    """Save model parameters for ESP32 deployment."""
    import json
    
    params_path = os.path.join(output_dir, 'model_params.json')
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    
    # Also create a C header snippet
    header_snippet = f"""
// Model Parameters (auto-generated)
#define AI_THRESHOLD {params['threshold']:.6f}f
#define VOLTAGE_MAX {params['voltage_max']:.2f}f
#define VIBRATION_MAX {params['vibration_max']:.4f}f
#define MODEL_ACCURACY {params['accuracy']:.4f}f
#define MODEL_F1_SCORE {params['f1']:.4f}f
"""
    
    snippet_path = os.path.join(output_dir, 'model_params_snippet.h')
    with open(snippet_path, 'w') as f:
        f.write(header_snippet)
    
    print(f"  Model parameters saved to {params_path}")
    print(f"  C header snippet saved to {snippet_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Predictive Maintenance Model')
    parser.add_argument('--days', type=int, default=35, help='Days of simulated data')
    parser.add_argument('--samples-per-day', type=int, default=1000, help='Samples per day')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--test', action='store_true', help='Quick test mode')
    parser.add_argument('--output', type=str, default='output', help='Output directory')
    
    args = parser.parse_args()
    
    train_model(
        days=args.days,
        samples_per_day=args.samples_per_day,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_mode=args.test,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
