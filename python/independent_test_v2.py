"""
Independent Test Dataset V2 — COMPLETELY DIFFERENT generation approach
Uses state-machine motor simulation instead of random sampling.
Generates 10,000 samples of a motor running through realistic operating scenarios.
"""
import numpy as np
import csv

np.random.seed(77)  # Different seed from all previous

TOTAL = 10000
data = []

# =============================================================================
# APPROACH: State-machine simulation — motor transitions between operating states
# Each state has its own physics model. This is fundamentally different from
# the previous generator which sampled independently from distributions.
# =============================================================================

# Motor physical model constants
WINDING_RESISTANCE = 2.5   # Ohms (V/I relationship)
BACK_EMF_CONST = 0.8       # V per rad/s
FRICTION_COEFF = 0.002     # Vibration per RPM
INERTIA = 0.5              # Controls acceleration rate

# State durations (in samples, ~10Hz)
state_duration = 0

# Motor state variables
rpm = 0.0
temperature = 25.0  # Celsius, affects resistance
supply_voltage = 0.0
load_torque = 0.0
bearing_health = 1.0  # 1.0=perfect, 0.0=seized
winding_health = 1.0

# Running mode
mode = 'normal'  # 'normal' or 'fault'
fault_type = None
samples_in_mode = 0
normal_samples = 0
fault_samples = 0

def motor_physics(v_supply, rpm, temp, load, bearing_h, winding_h):
    """Compute current and vibration from motor physics"""
    # Resistance changes with temperature and winding health
    R = WINDING_RESISTANCE * (1 + 0.004 * (temp - 25)) / max(winding_h, 0.3)
    
    # Back-EMF proportional to speed
    back_emf = BACK_EMF_CONST * (rpm / 1000.0)
    
    # Current = (V - back_EMF) / R
    current = max(0, (v_supply - back_emf) / R)
    
    # Add load current
    current += load * 0.3
    
    # Vibration: base from rotation + bearing degradation + resonance
    base_vib = FRICTION_COEFF * rpm * (2.0 - bearing_h)
    # Resonance near 2000 RPM
    resonance = 0.3 * np.exp(-((rpm - 2000)**2) / 200000)
    vibration = base_vib + resonance
    
    return current, vibration

for i in range(TOTAL):
    # Decide whether to switch modes
    if state_duration <= 0:
        if mode == 'normal':
            # After enough normal samples, maybe inject a fault
            if normal_samples > 50 and np.random.random() < 0.40:
                mode = 'fault'
                fault_type = np.random.choice([
                    'bearing_degradation', 'overcurrent', 'open_circuit',
                    'sensor_stuck', 'voltage_sag', 'overload',
                    'intermittent', 'thermal_runaway'
                ])
                state_duration = np.random.randint(30, 120)
                samples_in_mode = 0
            else:
                # Pick a normal operating state
                op_state = np.random.choice(['idle', 'accelerating', 'steady_low', 
                                             'steady_med', 'steady_high', 'decelerating'])
                if op_state == 'idle':
                    supply_voltage = np.random.uniform(0, 0.3)
                    load_torque = 0
                    state_duration = np.random.randint(30, 100)
                elif op_state == 'accelerating':
                    supply_voltage = np.random.uniform(2.5, 5.0)
                    load_torque = np.random.uniform(0, 0.5)
                    state_duration = np.random.randint(20, 60)
                elif op_state == 'steady_low':
                    supply_voltage = np.random.uniform(1.0, 2.5)
                    load_torque = np.random.uniform(0.1, 0.3)
                    state_duration = np.random.randint(50, 150)
                elif op_state == 'steady_med':
                    supply_voltage = np.random.uniform(2.5, 3.5)
                    load_torque = np.random.uniform(0.2, 0.5)
                    state_duration = np.random.randint(50, 150)
                elif op_state == 'steady_high':
                    supply_voltage = np.random.uniform(3.5, 5.0)
                    load_torque = np.random.uniform(0.3, 0.8)
                    state_duration = np.random.randint(50, 150)
                elif op_state == 'decelerating':
                    supply_voltage = np.random.uniform(0.5, 2.0)
                    load_torque = np.random.uniform(0, 0.2)
                    state_duration = np.random.randint(20, 60)
                
                bearing_health = 1.0
                winding_health = 1.0
        else:
            # End fault, return to normal
            mode = 'normal'
            fault_type = None
            state_duration = np.random.randint(50, 200)
            bearing_health = 1.0
            winding_health = 1.0
            temperature = max(25, temperature - 5)
    
    state_duration -= 1
    samples_in_mode += 1
    
    # --- Motor dynamics ---
    # RPM response to voltage (first-order lag)
    target_rpm = max(0, (supply_voltage / 5.0) * 3000 - load_torque * 500)
    rpm = rpm + (target_rpm - rpm) * 0.1  # Exponential approach
    
    # Temperature slowly rises during operation
    if supply_voltage > 1.0:
        temperature += 0.02
    else:
        temperature = max(25, temperature - 0.01)
    
    # --- Apply faults ---
    is_fault = 0
    v = supply_voltage
    
    if mode == 'fault':
        is_fault = 1
        
        if fault_type == 'bearing_degradation':
            # Bearing slowly degrades, vibration increases
            bearing_health = max(0.3, 1.0 - samples_in_mode * 0.01)
            
        elif fault_type == 'overcurrent':
            # Winding short — current spikes, might trip breaker
            winding_health = np.random.uniform(0.3, 0.6)
            load_torque = np.random.uniform(1.0, 2.0)
            
        elif fault_type == 'open_circuit':
            # Open circuit — no current flows
            v = supply_voltage  # Voltage measured but no current
            winding_health = 100.0  # Infinite resistance
            
        elif fault_type == 'sensor_stuck':
            # Vibration sensor stuck at a value
            pass  # Handled below
            
        elif fault_type == 'voltage_sag':
            # Supply voltage drops unexpectedly
            v = supply_voltage * np.random.uniform(0.3, 0.6)
            
        elif fault_type == 'overload':
            # Mechanical overload — high current, high vibration
            load_torque = np.random.uniform(1.5, 3.0)
            bearing_health = np.random.uniform(0.5, 0.8)
            
        elif fault_type == 'intermittent':
            # Random spikes
            if np.random.random() < 0.3:
                bearing_health = np.random.uniform(0.2, 0.5)
            else:
                bearing_health = 1.0
                is_fault = 0  # Not every sample in intermittent is faulty
                
        elif fault_type == 'thermal_runaway':
            # Temperature rises fast, resistance changes
            temperature += 0.5
            winding_health = max(0.5, 1.0 - (temperature - 50) * 0.01)
            if temperature < 50:
                is_fault = 0  # Not yet in fault territory
    
    # Compute physics
    current, vibration = motor_physics(v, rpm, temperature, load_torque, 
                                        bearing_health, winding_health)
    
    # Sensor noise (ADC noise, EMI)
    v_measured = v + np.random.normal(0, 0.05)
    current_measured = current + np.random.normal(0, 0.03)
    vibration_measured = vibration + np.random.normal(0, 0.02)
    
    # Handle sensor_stuck fault
    if mode == 'fault' and fault_type == 'sensor_stuck':
        vibration_measured = 0.5  # Stuck at fixed value regardless of actual
    
    # Clip to sensor ranges
    v_measured = np.clip(v_measured, 0, 5.0)
    current_measured = np.clip(current_measured, 0, 5.0)
    vibration_measured = np.clip(vibration_measured, 0, 10.0)
    
    data.append([v_measured, vibration_measured, current_measured, is_fault])
    
    if is_fault:
        fault_samples += 1
    else:
        normal_samples += 1

# Shuffle
np.random.shuffle(data)
data = np.array(data)

# Save
with open('independent_test_v2.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['voltage', 'vibration', 'current', 'is_fault'])
    writer.writerows(data)

print(f"Dataset V2 (State-Machine Motor Simulation)")
print(f"{'='*50}")
print(f"Total:   {len(data)}")
print(f"Normal:  {normal_samples} ({normal_samples/len(data)*100:.1f}%)")
print(f"Fault:   {fault_samples} ({fault_samples/len(data)*100:.1f}%)")
print(f"{'='*50}")
print(f"Saved to independent_test_v2.csv")
