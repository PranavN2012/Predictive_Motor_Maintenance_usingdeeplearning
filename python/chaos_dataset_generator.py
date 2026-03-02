"""
Chaos Dataset Generator
Generates synthetic 35-day motor life simulation with NASA-style run-to-failure curves.

Features:
- Variable speed patterns (1V - 5V)
- Exponential wear (degradation over time)
- Injected faults: Brownouts, Resonance bumps, Sensor ghosts
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless operation
import matplotlib.pyplot as plt


class ChaosDatasetGenerator:
    """Generates synthetic motor data for training the Denoising Autoencoder."""
    
    def __init__(
        self,
        days: int = 35,
        samples_per_day: int = 1000,
        voltage_range: Tuple[float, float] = (0.0, 5.0),
        seed: int = 42
    ):
        self.days = days
        self.samples_per_day = samples_per_day
        self.voltage_min, self.voltage_max = voltage_range
        self.seed = seed
        np.random.seed(seed)
        
        # Physics constants for voltage-vibration relationship
        self.base_vibration_coefficient = 0.5  # Linear relationship base
        self.resonance_voltage = 3.5  # Natural resonance frequency
        self.resonance_amplitude = 0.3  # Resonance bump amplitude
        self.resonance_width = 0.3  # Resonance peak width
        
    def _voltage_to_vibration(self, voltage: np.ndarray, wear_factor: float = 1.0) -> np.ndarray:
        """
        Physics model: Convert voltage to expected vibration.
        Higher voltage = higher speed = higher vibration (with wear amplification).
        """
        # Base linear relationship
        base_vibration = self.base_vibration_coefficient * voltage * wear_factor
        
        # Add resonance bump at specific voltage (natural frequency)
        resonance_bump = self.resonance_amplitude * np.exp(
            -((voltage - self.resonance_voltage) ** 2) / (2 * self.resonance_width ** 2)
        )
        
        return base_vibration + resonance_bump
    
    def _generate_wear_curve(self, total_samples: int) -> np.ndarray:
        """
        NASA-style run-to-failure exponential wear curve.
        Starts at 1.0 (healthy) and exponentially increases to ~1.5 (degraded).
        """
        t = np.linspace(0, 1, total_samples)
        # Exponential degradation: slow at first, accelerates near end
        wear = 1.0 + 0.5 * (np.exp(3 * t) - 1) / (np.exp(3) - 1)
        return wear
    
    def _inject_brownouts(self, voltages: np.ndarray, probability: float = 0.02) -> np.ndarray:
        """Inject random brownouts (voltage drops to ~1V)."""
        brownout_mask = np.random.random(len(voltages)) < probability
        voltages_copy = voltages.copy()
        voltages_copy[brownout_mask] = np.random.uniform(0.5, 1.0, np.sum(brownout_mask))
        return voltages_copy
    
    def _inject_sensor_ghosts(
        self, 
        voltages: np.ndarray, 
        vibrations: np.ndarray, 
        probability: float = 0.005
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Inject sensor ghost faults: 0 vibration at high voltage (impossible physics).
        Returns: voltages, vibrations, fault_labels
        """
        ghost_mask = (voltages > 4.0) & (np.random.random(len(voltages)) < probability)
        vibrations_copy = vibrations.copy()
        vibrations_copy[ghost_mask] = 0.0
        
        # Create fault labels (1 = fault, 0 = normal)
        fault_labels = ghost_mask.astype(float)
        return voltages, vibrations_copy, fault_labels
    
    def generate(self, include_faults: bool = True) -> pd.DataFrame:
        """
        Generate the complete chaos dataset.
        
        Returns:
            DataFrame with columns: voltage, vibration, wear_factor, day, is_fault
        """
        total_samples = self.days * self.samples_per_day
        
        # Generate random voltage patterns (simulating variable speed operation)
        voltages = np.random.uniform(self.voltage_min, self.voltage_max, total_samples)
        
        # Add some structured patterns (slow ramps, holds)
        for i in range(0, total_samples, self.samples_per_day):
            # Every day has a startup ramp
            ramp_length = min(100, self.samples_per_day // 10)
            voltages[i:i+ramp_length] = np.linspace(0, voltages[i+ramp_length], ramp_length)
        
        # Generate wear curve
        wear_factors = self._generate_wear_curve(total_samples)
        
        # Calculate base vibration from physics model
        vibrations = self._voltage_to_vibration(voltages, wear_factors)
        
        # Add realistic noise
        noise = np.random.normal(0, 0.05, total_samples)
        vibrations += noise
        vibrations = np.clip(vibrations, 0, None)  # No negative vibrations
        
        # Track fault labels
        fault_labels = np.zeros(total_samples)
        
        if include_faults:
            # Inject brownouts (these are NORMAL - motor handles them)
            voltages = self._inject_brownouts(voltages)
            # Recalculate vibration for brownout regions
            vibrations = self._voltage_to_vibration(voltages, wear_factors)
            vibrations += noise
            vibrations = np.clip(vibrations, 0, None)
            
            # Inject sensor ghosts (these are FAULTS - impossible physics)
            voltages, vibrations, ghost_faults = self._inject_sensor_ghosts(
                voltages, vibrations
            )
            fault_labels = np.logical_or(fault_labels, ghost_faults).astype(float)
        
        # Create day labels
        days = np.repeat(np.arange(self.days), self.samples_per_day)
        
        # Build DataFrame
        df = pd.DataFrame({
            'voltage': voltages,
            'vibration': vibrations,
            'wear_factor': wear_factors,
            'day': days,
            'is_fault': fault_labels
        })
        
        return df
    
    def generate_normalized(self, include_faults: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate normalized dataset ready for model training.
        
        Returns:
            X: normalized [voltage, vibration] pairs
            y_fault: fault labels
            df: original DataFrame for reference
        """
        df = self.generate(include_faults)
        
        # Normalize to 0-1 range
        voltage_norm = df['voltage'].values / self.voltage_max
        vibration_max = df['vibration'].max()
        vibration_norm = df['vibration'].values / vibration_max
        
        X = np.column_stack([voltage_norm, vibration_norm])
        y_fault = df['is_fault'].values
        
        # Store normalization parameters
        self.normalization_params = {
            'voltage_max': self.voltage_max,
            'vibration_max': vibration_max
        }
        
        return X, y_fault, df
    
    def plot_dataset(self, df: pd.DataFrame, save_path: str = None):
        """Visualize the generated dataset."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Voltage vs Vibration scatter
        ax1 = axes[0, 0]
        scatter = ax1.scatter(
            df['voltage'], df['vibration'], 
            c=df['day'], cmap='viridis', alpha=0.3, s=1
        )
        ax1.set_xlabel('Voltage (V)')
        ax1.set_ylabel('Vibration (mm/s)')
        ax1.set_title('Voltage vs Vibration (colored by day)')
        plt.colorbar(scatter, ax=ax1, label='Day')
        
        # Wear curve
        ax2 = axes[0, 1]
        daily_wear = df.groupby('day')['wear_factor'].mean()
        ax2.plot(daily_wear.index, daily_wear.values, 'r-', linewidth=2)
        ax2.set_xlabel('Day')
        ax2.set_ylabel('Wear Factor')
        ax2.set_title('NASA-style Degradation Curve')
        ax2.grid(True, alpha=0.3)
        
        # Vibration distribution over time
        ax3 = axes[1, 0]
        daily_vib = df.groupby('day')['vibration'].mean()
        ax3.plot(daily_vib.index, daily_vib.values, 'b-', linewidth=2)
        ax3.fill_between(daily_vib.index, daily_vib.values, alpha=0.3)
        ax3.set_xlabel('Day')
        ax3.set_ylabel('Mean Vibration (mm/s)')
        ax3.set_title('Vibration Trend Over Motor Life')
        ax3.grid(True, alpha=0.3)
        
        # Fault injection points
        ax4 = axes[1, 1]
        faults = df[df['is_fault'] == 1]
        ax4.scatter(df['voltage'], df['vibration'], c='blue', alpha=0.1, s=1, label='Normal')
        ax4.scatter(faults['voltage'], faults['vibration'], c='red', s=10, label='Fault')
        ax4.set_xlabel('Voltage (V)')
        ax4.set_ylabel('Vibration (mm/s)')
        ax4.set_title('Fault Injection Points')
        ax4.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Dataset visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    """Generate and save the chaos dataset."""
    print("=" * 60)
    print("Chaos Dataset Generator")
    print("=" * 60)
    
    generator = ChaosDatasetGenerator(days=35, samples_per_day=1000)
    
    # Generate normalized data
    X, y_fault, df = generator.generate_normalized(include_faults=True)
    
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(df):,}")
    print(f"  Days simulated: {generator.days}")
    print(f"  Voltage range: {df['voltage'].min():.2f}V - {df['voltage'].max():.2f}V")
    print(f"  Vibration range: {df['vibration'].min():.2f} - {df['vibration'].max():.2f} mm/s")
    print(f"  Fault samples: {int(y_fault.sum())} ({100*y_fault.mean():.2f}%)")
    print(f"  Wear range: {df['wear_factor'].min():.2f} - {df['wear_factor'].max():.2f}")
    
    # Save dataset
    df.to_csv('chaos_dataset.csv', index=False)
    np.save('X_normalized.npy', X)
    np.save('y_fault.npy', y_fault)
    
    print(f"\nFiles saved:")
    print(f"  - chaos_dataset.csv")
    print(f"  - X_normalized.npy")
    print(f"  - y_fault.npy")
    
    # Visualize
    generator.plot_dataset(df, save_path='dataset_visualization.png')
    
    print("\n" + "=" * 60)
    print("Dataset generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
