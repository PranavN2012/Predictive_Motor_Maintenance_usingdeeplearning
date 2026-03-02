import numpy as np
import csv

def generate_dataset():
    # 1. Setup
    # Using a seed different from 42 as requested
    np.random.seed(99)
    
    TOTAL_SAMPLES = 10000
    NORMAL_RATIO = 0.7
    
    n_normal = int(TOTAL_SAMPLES * NORMAL_RATIO)
    n_anomaly = TOTAL_SAMPLES - n_normal
    
    # Storage for data: [voltage, vibration, current, is_fault]
    data = []

    # --- Helper Functions for Physics ---
    
    def get_normal_current(v):
        # Current correlates with voltage (V * 0.3 to V * 0.6)
        # Add noise sigma=0.05
        load_factor = np.random.uniform(0.3, 0.6)
        noise = np.random.normal(0, 0.05)
        current = (v * load_factor) + noise
        return max(0, current) # Current can't be negative

    def get_normal_vibration(v, speed_factor=0.3):
        # Vibration is byproduct of rotation (proportional to V)
        # Normal range ~0.3 - 1.5 mm/s at operating speeds
        # Base vibration even at low speed due to ambient/motor hum
        base_vib = 0.1 
        # Vib increases with voltage
        vib_val = base_vib + (v * np.random.uniform(0.2, 0.35))
        noise = np.random.normal(0, 0.05)
        return max(0, vib_val + noise)

    # --- 2. GENERATE NORMAL DATA (~70%) ---
    # Conditions: Idle, Low, Med, High, Ramping
    
    print(f"Generating {n_normal} Normal samples...")
    
    for _ in range(n_normal):
        # Pick a random operating state
        state = np.random.choice(['idle', 'low', 'med', 'high', 'ramp'])
        
        if state == 'idle':
            v = np.random.uniform(0, 0.5)
        elif state == 'low':
            v = np.random.uniform(1.0, 2.0)
        elif state == 'med':
            v = np.random.uniform(2.0, 3.5)
        elif state == 'high':
            v = np.random.uniform(3.5, 5.0)
        elif state == 'ramp':
            # Ramping implies a continuous range
            v = np.random.uniform(0.5, 5.0)
            
        i = get_normal_current(v)
        vib = get_normal_vibration(v)
        
        # Clip to physical limits
        v = np.clip(v, 0, 5)
        i = np.clip(i, 0, 5)
        vib = np.clip(vib, 0, 10)
        
        data.append([v, vib, i, 0])

    # --- 3. GENERATE ANOMALY DATA (~30%) ---
    # Types: Bearing, Misalignment, Overcurrent, Open Circuit, Ghost, V/I Mismatch, Degradation
    
    print(f"Generating {n_anomaly} Anomaly samples...")
    
    anomaly_types = [
        'bearing_wear', 'misalignment', 'overcurrent', 
        'open_circuit', 'sensor_ghost', 'mismatch', 
        'degradation', 'intermittent'
    ]
    
    for _ in range(n_anomaly):
        a_type = np.random.choice(anomaly_types)
        
        # Base voltage for the anomaly (usually operating voltage 2-5V)
        v_base = np.random.uniform(2.0, 5.0)
        
        v = v_base
        i = get_normal_current(v)
        vib = get_normal_vibration(v)
        
        if a_type == 'bearing_wear':
            # Normal V/I, but Vibration is 2-3x higher
            # Subtle edge cases: multiply by 1.8-2.0 (harder to detect)
            # Obvious cases: multiply by 2.5-3.5
            severity = np.random.uniform(1.8, 3.5)
            vib = vib * severity
            
        elif a_type == 'misalignment':
            # Vib spikes significantly, slight current increase
            vib = vib * np.random.uniform(3.0, 5.0)
            i = i * np.random.uniform(1.1, 1.2) # Friction adds load
            
        elif a_type == 'overcurrent':
            # Short circuit: Current > 4A, Voltage might sag or be normal
            i = np.random.uniform(4.0, 5.5) # Allow slightly over 5 to be clipped later
            # Voltage might dip due to load
            v = v * np.random.uniform(0.7, 1.0)
            
        elif a_type == 'open_circuit':
            # Voltage exists (>2V) but no current flow (or near zero)
            # No current = no rotation = no vibration (just ambient)
            i = np.random.uniform(0, 0.05)
            vib = np.random.uniform(0, 0.05) 
            
        elif a_type == 'sensor_ghost':
            # High voltage, zero vibration (sensor disconnected or stuck)
            v = np.random.uniform(3.0, 5.0)
            vib = 0.0
            # Current might be normal if motor is actually running but vib sensor dead,
            # OR current is 0 if V sensor is ghosting high. Let's do V sensor ghost (motor off).
            i = np.random.uniform(0, 0.1)
            
        elif a_type == 'mismatch':
            # V/I Ratio way off. 
            # Case 1: High V, Low I (High Resistance) - handled by Open Circuit partly, but let's do intermediate
            # Case 2: Low V, High I (High Load/Stall)
            if np.random.random() > 0.5:
                v = np.random.uniform(0.5, 1.5)
                i = np.random.uniform(2.5, 4.0) # High current for low voltage
            else:
                v = np.random.uniform(4.0, 5.0)
                i = np.random.uniform(0.5, 1.0) # Too low current for high voltage (slipping?)
                
        elif a_type == 'degradation':
            # Gradual wear. Hard to detect. 
            # Vibration is just slightly above the normal threshold.
            # Normal max vib is roughly 1.5 + noise. 
            # We generate values in the 1.6 - 2.2 range.
            vib = np.random.uniform(1.6, 2.2)
            
        elif a_type == 'intermittent':
            # Brief spikes. Represented as a single sample with unexplainable high vib
            # without current correlation of misalignment.
            vib = np.random.uniform(4.0, 8.0)
        
        # Final Clipping to sensor limits
        v = np.clip(v, 0, 5)
        i = np.clip(i, 0, 5)
        vib = np.clip(vib, 0, 10)
        
        data.append([v, vib, i, 1])

    # --- 4. SHUFFLE AND SAVE ---
    
    # Shuffle data to mix anomalies with normal data
    np.random.shuffle(data)
    data = np.array(data)
    
    # Save to CSV
    filename = 'independent_test.csv'
    header = ['voltage', 'vibration', 'current', 'is_fault']
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)
        
    print(f"\nDataset generated: {filename}")
    print("-" * 30)
    print(f"Total Samples: {len(data)}")
    print(f"Normal Samples: {n_normal}")
    print(f"Anomaly Samples: {n_anomaly}")
    print("-" * 30)
    
    # Verify Anomaly Difficulty (Print a few edge cases)
    print("Sample generated data (first 5 rows):")
    print("V(v) | Vib(mm/s) | I(A) | Fault?")
    for row in data[:5]:
        print(f"{row[0]:.2f} | {row[1]:.2f}      | {row[2]:.2f} | {int(row[3])}")

if __name__ == "__main__":
    generate_dataset()
