"""
Denoising Autoencoder Model
Context-aware DAE that learns the physics relationship between Voltage, Vibration, and Current.

The model learns:
- Normal physics: High voltage → High vibration, Current correlates with load
- Resonance patterns: Natural vibration bumps at specific frequencies
- Anomalies: Impossible physics (e.g., 0 vibration at high voltage, overcurrent)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Tuple, Optional
import json


class DenoisingAutoencoder:
    """
    Lightweight Denoising Autoencoder for motor anomaly detection.
    Designed for deployment on ESP32 with TensorFlow Lite Micro.
    """
    
    def __init__(
        self,
        input_dim: int = 3,  # [voltage, vibration, current]
        encoding_dim: int = 6,
        noise_factor: float = 0.1,
        learning_rate: float = 0.001
    ):
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.noise_factor = noise_factor
        self.learning_rate = learning_rate
        self.model: Optional[Model] = None
        self.encoder: Optional[Model] = None
        self.decoder: Optional[Model] = None
        self.threshold: float = 0.0
        
    def build_model(self) -> Model:
        """
        Build a lightweight autoencoder suitable for microcontroller deployment.
        
        Architecture:
        Input (3) → Dense (12) → Dense (6) → Dense (12) → Output (3)
        
        Total parameters: ~250 (fits easily on ESP32)
        """
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,), name='input')
        
        # Encoder
        x = layers.Dense(12, activation='relu', name='encoder_1')(inputs)
        encoded = layers.Dense(self.encoding_dim, activation='relu', name='encoded')(x)
        
        # Decoder
        x = layers.Dense(12, activation='relu', name='decoder_1')(encoded)
        decoded = layers.Dense(self.input_dim, activation='sigmoid', name='output')(x)
        
        # Full autoencoder
        self.model = Model(inputs, decoded, name='denoising_autoencoder')
        
        # Separate encoder model (for latent space analysis)
        self.encoder = Model(inputs, encoded, name='encoder')
        
        # Compile with MSE loss
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return self.model
    
    def add_noise(self, X: np.ndarray) -> np.ndarray:
        """Add Gaussian noise for denoising training."""
        noise = np.random.normal(0, self.noise_factor, X.shape)
        X_noisy = X + noise
        return np.clip(X_noisy, 0, 1)
    
    def train(
        self,
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the denoising autoencoder.
        
        The model learns to reconstruct clean data from noisy input,
        which helps it learn the underlying physics patterns.
        """
        if self.model is None:
            self.build_model()
        
        # Add noise to training data
        X_train_noisy = self.add_noise(X_train)
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        validation_data = None
        if X_val is not None:
            X_val_noisy = self.add_noise(X_val)
            validation_data = (X_val_noisy, X_val)
        
        history = self.model.fit(
            X_train_noisy, X_train,  # Learn to reconstruct clean from noisy
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return history
    
    def calculate_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Calculate per-sample reconstruction error (MSE)."""
        X_reconstructed = self.model.predict(X, verbose=0)
        mse = np.mean((X - X_reconstructed) ** 2, axis=1)
        return mse
    
    def set_threshold(self, X_normal: np.ndarray, percentile: float = 95.0):
        """
        Set anomaly detection threshold based on normal data.
        
        Uses percentile of reconstruction errors on known-good data
        to establish the boundary between normal and anomalous.
        """
        errors = self.calculate_reconstruction_error(X_normal)
        self.threshold = np.percentile(errors, percentile)
        
        print(f"Anomaly threshold set to: {self.threshold:.6f}")
        print(f"  Mean error on normal data: {errors.mean():.6f}")
        print(f"  Std error on normal data: {errors.std():.6f}")
        print(f"  Max error on normal data: {errors.max():.6f}")
        
        return self.threshold
    
    def predict_anomaly(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict if samples are anomalies.
        
        Returns:
            is_anomaly: Boolean array
            confidence: Confidence scores (higher = more anomalous)
        """
        errors = self.calculate_reconstruction_error(X)
        is_anomaly = errors > self.threshold
        
        # Calculate confidence as inverse of normalized error
        # High error = low confidence in "normal" prediction
        max_error = max(errors.max(), self.threshold * 2)
        confidence = 1.0 - np.clip(errors / max_error, 0, 1)
        
        return is_anomaly, confidence
    
    def get_model_summary(self) -> str:
        """Get model architecture summary."""
        if self.model is None:
            return "Model not built yet"
        
        summary_lines = []
        self.model.summary(print_fn=lambda x: summary_lines.append(x))
        return '\n'.join(summary_lines)
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save. Build and train first.")
        
        self.model.save(filepath)
        
        # Save threshold and config separately
        config = {
            'input_dim': self.input_dim,
            'encoding_dim': self.encoding_dim,
            'noise_factor': self.noise_factor,
            'threshold': float(self.threshold)
        }
        config_path = filepath.replace('.h5', '_config.json').replace('.keras', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Model saved to: {filepath}")
        print(f"Config saved to: {config_path}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        self.model = keras.models.load_model(filepath)
        
        # Load config
        config_path = filepath.replace('.h5', '_config.json').replace('.keras', '_config.json')
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            self.threshold = config.get('threshold', 0.0)
            print(f"Model loaded. Threshold: {self.threshold:.6f}")
        except FileNotFoundError:
            print("Warning: Config file not found. Using default threshold.")
    
    def export_to_tflite(self, output_path: str = 'model.tflite', quantize: bool = True):
        """
        Export model to TensorFlow Lite format for ESP32 deployment.
        
        Args:
            output_path: Path to save the .tflite file
            quantize: If True, apply int8 quantization for smaller model size
        """
        if self.model is None:
            raise ValueError("No model to export. Build and train first.")
        
        # Create converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        if quantize:
            # Full integer quantization for ESP32
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        
        # Convert
        tflite_model = converter.convert()
        
        # Save
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        original_size = sum(
            np.prod(v.shape) * 4 for v in self.model.trainable_variables
        )
        tflite_size = len(tflite_model)
        
        print(f"\nTFLite model exported to: {output_path}")
        print(f"  Original model size: ~{original_size:,} bytes")
        print(f"  TFLite model size: {tflite_size:,} bytes")
        print(f"  Compression ratio: {original_size/tflite_size:.1f}x")
        
        return output_path


def create_model(
    input_dim: int = 3,
    encoding_dim: int = 6,
    noise_factor: float = 0.1
) -> DenoisingAutoencoder:
    """Factory function to create a DAE instance."""
    dae = DenoisingAutoencoder(
        input_dim=input_dim,
        encoding_dim=encoding_dim,
        noise_factor=noise_factor
    )
    dae.build_model()
    return dae


if __name__ == "__main__":
    # Quick test
    print("Testing Denoising Autoencoder...")
    
    # Create sample data
    np.random.seed(42)
    X_test = np.random.rand(100, 3)  # [voltage, vibration, current]
    
    # Build and summarize model
    dae = create_model()
    print("\nModel Architecture:")
    print(dae.get_model_summary())
    
    # Quick training test
    print("\nRunning quick training test...")
    dae.train(X_test, epochs=10, verbose=0)
    
    # Test reconstruction
    errors = dae.calculate_reconstruction_error(X_test)
    print(f"Mean reconstruction error: {errors.mean():.6f}")
    
    print("\nTest complete!")
