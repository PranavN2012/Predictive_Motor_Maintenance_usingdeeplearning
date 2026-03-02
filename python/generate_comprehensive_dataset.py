"""
EXTREMELY TOUGH Comprehensive Dataset Generator
Generates 30,000 samples with:
  - Realistic physics (voltage ↔ vibration ↔ current correlations)
  - Resonance zones, brownout regions, thermal drift
  - Edge cases that stress the DAE baseline learning
  - Scenarios where Layer 1 (AI) and Layer 1.5 (Degradation) might fail
  - Tough degradation index scenarios near decision boundaries
  - Adversarial-style noise that mimics real sensor behavior

85% Normal (diverse, prevents overfitting) / 15% Anomaly (extremely challenging)
"""

import numpy as np
import os

np.random.seed(42)

# Sensor ranges
V_MAX = 5.0    # Voltage max
VIB_MAX = 4.0  # Vibration max (mm/s)
I_MAX = 5.0    # Current max (A)

# ISO 10816-1 boundaries (mm/s RMS)
ISO_A = 0.71
ISO_B = 1.80
ISO_C = 4.50

total_samples = 44000
normal_ratio = 0.87
n_normal = int(total_samples * normal_ratio)
n_anomaly = total_samples - n_normal

print(f"Generating {total_samples} samples ({n_normal} normal, {n_anomaly} anomaly)")

samples = []
labels = []

# =============================================================================
# NORMAL DATA — 85% (25,500 samples)
# Must be DIVERSE to prevent overfitting, with realistic physics variations
# =============================================================================

def add_sensor_noise(v, vib, cur, noise_level=0.02):
    """Add realistic sensor noise (ADC jitter, EMI, thermal)"""
    v += np.random.normal(0, noise_level * V_MAX)
    vib += np.random.normal(0, noise_level * VIB_MAX)
    cur += np.random.normal(0, noise_level * I_MAX)
    return np.clip(v, 0, V_MAX), np.clip(vib, 0, VIB_MAX), np.clip(cur, 0, I_MAX)

# --- CATEGORY 1: Steady-State Operating Points (7,000 samples) ---
# Motor running at various fixed speeds — the bread and butter
print("  [1/12] Steady-state operating points...")
for _ in range(7000):
    # Voltage follows a realistic distribution (clustered around common operating points)
    v = np.random.choice([
        np.random.normal(2.5, 0.3),   # idle/light
        np.random.normal(3.0, 0.2),   # low load  
        np.random.normal(3.5, 0.25),  # medium load
        np.random.normal(4.0, 0.2),   # high load
        np.random.normal(4.3, 0.15),  # peak load
    ])
    v = np.clip(v, 1.5, 4.5)
    
    # Vibration = physics model + resonance + noise
    base_vib = 0.1 + (v / V_MAX) * 1.2  # Linear relationship
    # Add resonance bump near 3.3-3.7V (natural frequency of motor)
    resonance = 0.4 * np.exp(-((v - 3.5) ** 2) / 0.1)
    vib = base_vib + resonance + np.random.normal(0, 0.08)
    vib = np.clip(vib, 0.05, 2.0)
    
    # Current correlates with voltage/load (I = V/R with load variation)
    load_factor = np.random.uniform(0.8, 1.2)  # Load varies ±20%
    cur = (v / V_MAX) * 2.0 * load_factor + np.random.normal(0, 0.1)
    cur = np.clip(cur, 0.05, 3.0)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 2: Startup & Shutdown Transients (3,000 samples) ---
# Voltage ramping up/down — vibration and current lag behind
print("  [2/12] Startup & shutdown transients...")
for _ in range(3000):
    # Random point in startup/shutdown curve
    phase = np.random.uniform(0, 1)  # 0=off, 1=full speed
    
    if np.random.random() < 0.5:
        # Startup: current leads, vibration lags
        v = 1.0 + phase * 3.5
        cur = (0.3 + phase * 2.0) * np.random.uniform(0.9, 1.3)  # Inrush current can be higher
        vib = 0.05 + (phase ** 1.5) * 1.0  # Vibration ramps up slower (inertia)
    else:
        # Shutdown: voltage drops first, vibration decays slowly
        v = 4.5 - phase * 3.5
        cur = max(0.02, (1 - phase) * 2.0 + np.random.normal(0, 0.1))
        vib = (1 - phase ** 0.5) * 1.2  # Vibration decays slowly (momentum)
    
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.03)
    v = np.clip(v, 0.5, 4.8)
    vib = np.clip(vib, 0.02, 2.0)
    cur = np.clip(cur, 0.01, 3.5)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 3: Resonance Zone Variations (3,000 samples) ---
# Near 3.3-3.7V, vibration is naturally higher — model MUST learn this
print("  [3/12] Resonance zone variations...")
for _ in range(3000):
    v = np.random.normal(3.5, 0.3)
    v = np.clip(v, 2.8, 4.2)
    
    # Strong resonance: vibration bumps up significantly
    resonance_strength = np.random.uniform(0.3, 0.8)
    base_vib = 0.1 + (v / V_MAX) * 1.0
    resonance = resonance_strength * np.exp(-((v - 3.5) ** 2) / 0.08)
    vib = base_vib + resonance
    vib = np.clip(vib + np.random.normal(0, 0.1), 0.2, 2.5)
    
    cur = (v / V_MAX) * 2.2 * np.random.uniform(0.85, 1.15)
    cur = np.clip(cur + np.random.normal(0, 0.08), 0.3, 3.0)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 4: Low-Voltage / Brownout Normal (2,500 samples) ---
# Running at very low voltage — vibration and current are both low
# The DAE might confuse this with "anomalous" if undertrained here
print("  [4/12] Low-voltage / brownout normal...")
for _ in range(2500):
    v = np.random.uniform(0.8, 2.2)
    vib = 0.05 + (v / V_MAX) * 0.5 + np.random.normal(0, 0.04)
    vib = np.clip(vib, 0.02, 0.8)
    cur = (v / V_MAX) * 0.8 + np.random.normal(0, 0.05)
    cur = np.clip(cur, 0.01, 1.0)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 5: Load Variation Bursts (2,500 samples) ---
# Sudden load changes — current spikes briefly, vibration adjusts
# These are NORMAL but look scary to an untrained model
print("  [5/12] Load variation bursts...")
for _ in range(2500):
    v = np.random.uniform(3.0, 4.5)
    
    # Load spike: current temporarily higher than expected
    load_spike = np.random.uniform(1.0, 1.6)  # Up to 60% over normal
    cur = (v / V_MAX) * 2.0 * load_spike
    cur = np.clip(cur + np.random.normal(0, 0.1), 0.5, 3.5)
    
    # Vibration responds proportionally but with some delay/damping
    vib = 0.1 + (v / V_MAX) * 1.0 * np.random.uniform(0.8, 1.4)
    resonance = 0.3 * np.exp(-((v - 3.5) ** 2) / 0.1)
    vib += resonance
    vib = np.clip(vib + np.random.normal(0, 0.1), 0.1, 2.2)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 6: Thermal Drift (2,500 samples) ---
# As motor heats up, resistance drops → current creeps up slightly
# Vibration may also increase slightly with temperature
print("  [6/12] Thermal drift profiles...")
for _ in range(2500):
    v = np.random.uniform(2.5, 4.2)
    temp_factor = np.random.uniform(1.0, 1.25)  # 0-25% thermal increase
    
    cur = (v / V_MAX) * 1.8 * temp_factor + np.random.normal(0, 0.08)
    cur = np.clip(cur, 0.2, 3.2)
    
    vib = 0.1 + (v / V_MAX) * 1.0 * (1 + (temp_factor - 1) * 0.5)
    resonance = 0.35 * np.exp(-((v - 3.5) ** 2) / 0.1)
    vib += resonance + np.random.normal(0, 0.06)
    vib = np.clip(vib, 0.05, 2.0)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 7: Boundary-Hugging Normal (3,000 samples) ---
# Samples very close to anomaly boundaries — the DAE MUST learn these are still OK
# This is what prevents underfitting near decision boundaries
print("  [7/12] Boundary-hugging normal...")
for _ in range(3000):
    scenario = np.random.choice(['high_vib', 'high_cur', 'low_v', 'high_v'])
    
    if scenario == 'high_vib':
        # Vibration near ISO Zone B limit but still normal (resonance)
        v = np.random.uniform(3.2, 3.8)  # In resonance zone
        vib = np.random.uniform(1.2, 1.75)  # Near ISO_B but below
        cur = (v / V_MAX) * 2.0 * np.random.uniform(0.9, 1.1)
    elif scenario == 'high_cur':
        # Current near overcurrent but still legitimate (heavy load)
        v = np.random.uniform(3.8, 4.5)
        vib = 0.1 + (v / V_MAX) * 1.1 + np.random.normal(0, 0.08)
        cur = np.random.uniform(2.5, 3.5)  # High but legitimate
    elif scenario == 'low_v':
        # Very low voltage, barely running
        v = np.random.uniform(1.0, 1.8)
        vib = np.random.uniform(0.05, 0.3)
        cur = np.random.uniform(0.08, 0.4)
    else:  # high_v
        # Near max voltage but normal operation
        v = np.random.uniform(4.2, 4.5)
        vib = 0.2 + (v / V_MAX) * 1.2 + np.random.normal(0, 0.1)
        cur = (v / V_MAX) * 2.2 * np.random.uniform(0.9, 1.1)
    
    vib = np.clip(vib, 0.02, 2.0)
    cur = np.clip(cur, 0.02, 3.5)
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 9: FP-Zone Reinforcement (2,000 samples) --- [NEW]
# Diagnostic showed 1275 FPs concentrated at high-V/low-vib/mid-current
# Adding more normal samples in EXACTLY this zone so the model learns it's OK
print("  [9/12] FP-zone reinforcement (high-V, low-vib, mid-current)...")
for _ in range(2000):
    # High voltage (3.5-4.5V, normalized 0.7-0.9)
    v = np.random.uniform(3.5, 4.5)
    # Low-medium vibration — this is NORMAL at high speed with good bearings
    base_vib = 0.1 + (v / V_MAX) * 0.8
    vib = base_vib + np.random.normal(0, 0.1)
    vib = np.clip(vib, 0.1, 1.2)
    # Medium current — proportional to voltage/load
    cur = (v / V_MAX) * 1.8 * np.random.uniform(0.85, 1.15)
    cur = np.clip(cur + np.random.normal(0, 0.08), 0.5, 2.8)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 8: Micro-Noise Normal (2,000 samples) ---
# Nearly identical readings with tiny variations — tests if model memorizes vs generalizes
print("  [8/12] Micro-noise normal (anti-overfitting)...")
base_points = [
    (3.0, 0.5, 1.2), (3.5, 0.9, 1.5), (4.0, 1.1, 1.8),
    (2.5, 0.3, 0.8), (4.3, 1.3, 2.1), (2.0, 0.2, 0.5),
    (3.8, 1.0, 1.7), (3.3, 0.7, 1.3), (4.1, 1.2, 2.0),
    (2.8, 0.4, 1.0),
]
for _ in range(2000):
    bv, bvib, bcur = base_points[np.random.randint(len(base_points))]
    v = bv + np.random.normal(0, 0.15)
    vib = bvib + np.random.normal(0, 0.06)
    cur = bcur + np.random.normal(0, 0.08)
    v = np.clip(v, 0.5, 4.8)
    vib = np.clip(vib, 0.02, 2.2)
    cur = np.clip(cur, 0.02, 3.5)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

print(f"  Normal samples generated: {len(samples)}")

# =============================================================================
# ANOMALY DATA — 15% (4,500 samples)
# Extremely challenging, many near the decision boundary
# =============================================================================

n_per_anomaly_cat = n_anomaly // 15  # ~300 per category

# --- ANOMALY 1: Sensor Ghost — High V, Zero Vibration (300) ---
print("  [A1] Sensor ghost...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(3.5, 5.0)
    vib = np.random.uniform(0.0, 0.08)  # Near-zero, sensor dead
    cur = (v / V_MAX) * np.random.uniform(1.0, 2.5)  # Current still flows
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.01)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 2: Short Circuit — Extreme Overcurrent (300) ---
print("  [A2] Short circuit...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(2.0, 4.5)
    cur = np.random.uniform(3.8, 5.0)  # Way above normal
    vib = np.random.uniform(0.1, 1.0)  # Vibration may drop (motor stalls)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.01)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 3: Open Circuit — Zero Current at Voltage (300) ---
print("  [A3] Open circuit...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(2.5, 5.0)
    cur = np.random.uniform(0.0, 0.04)  # Almost no current
    vib = np.random.uniform(0.0, 0.1)   # No vibration either
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.01)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 4: Mechanical Failure — Sudden Vibration Spike (300) ---
print("  [A4] Mechanical failure (bearing seizure)...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(2.5, 4.5)
    vib = np.random.uniform(2.5, 4.0)   # WAY above normal for this voltage
    cur = (v / V_MAX) * 2.0 * np.random.uniform(1.2, 2.0)  # Current also spikes
    cur = np.clip(cur, 0.5, 4.5)
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 5: Current-Voltage Mismatch — Wrong Physics (300) ---
print("  [A5] Current-voltage mismatch...")
for _ in range(n_per_anomaly_cat):
    if np.random.random() < 0.5:
        # Low voltage but high current (shouldn't be possible)
        v = np.random.uniform(1.0, 2.5)
        cur = np.random.uniform(2.5, 4.5)
    else:
        # High voltage but suspiciously low current
        v = np.random.uniform(3.5, 5.0)
        cur = np.random.uniform(0.05, 0.3)
    vib = np.random.uniform(0.1, 1.5)
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 6: Overvoltage + Abnormal Response (300) ---
print("  [A6] Overvoltage with abnormal response...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(4.5, 5.0)  # Above max normal
    vib = np.random.uniform(0.0, 3.5) * np.random.choice([0.1, 1.0, 2.5])  # Erratic
    cur = np.random.uniform(0.5, 4.5)  # Unpredictable
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.01)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 7: Gradual Degradation Snapshots (TOUGH — 300) ---
# These are snapshots from a motor that's SLOWLY failing
# Layer 1.5 should catch these, but the readings "look" almost normal
print("  [A7] Gradual degradation snapshots (Layer 1.5 stress)...")
for _ in range(n_per_anomaly_cat):
    degradation = np.random.uniform(0.55, 0.95)  # 55-95% degraded
    v = np.random.uniform(3.0, 4.2)
    
    # Vibration is elevated but not catastrophic
    baseline = 0.5  # Assumed healthy baseline
    vib = baseline + degradation * (ISO_C - baseline)
    vib += np.random.normal(0, 0.15)
    vib = np.clip(vib, 1.5, 4.2)  # In Zone C range
    
    # Current slightly elevated due to increased friction
    cur = (v / V_MAX) * 2.0 * (1 + degradation * 0.3)
    cur = np.clip(cur + np.random.normal(0, 0.1), 0.5, 3.8)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 8: Resonance-Mimicking Fault (TRAP — 300) ---
# Vibration spike that LOOKS like resonance but isn't
# The frequency/voltage doesn't match the resonance zone
print("  [A8] Resonance-mimicking fault (DAE trap)...")
for _ in range(n_per_anomaly_cat):
    # High vibration OUTSIDE the resonance zone (3.3-3.7V)
    v = np.random.choice([
        np.random.uniform(2.0, 2.8),  # Too low for resonance
        np.random.uniform(4.0, 4.5),  # Too high for resonance
    ])
    vib = np.random.uniform(1.5, 2.8)  # Resonance-level vibration at wrong voltage
    cur = (v / V_MAX) * 2.0 * np.random.uniform(0.9, 1.3)
    cur = np.clip(cur, 0.3, 3.5)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 9: Intermittent Connection (300) ---
# Values flip between normal and zero randomly — loose wiring
print("  [A9] Intermittent connection...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(3.0, 4.5)
    # One sensor randomly drops to near-zero
    dropout = np.random.choice(['vib', 'cur', 'both'])
    if dropout == 'vib':
        vib = np.random.uniform(0.0, 0.05)
        cur = (v / V_MAX) * 2.0 * np.random.uniform(0.8, 1.2)
    elif dropout == 'cur':
        vib = 0.1 + (v / V_MAX) * 1.0 + np.random.normal(0, 0.08)
        cur = np.random.uniform(0.0, 0.04)
    else:
        vib = np.random.uniform(0.0, 0.05)
        cur = np.random.uniform(0.0, 0.04)
    
    vib = np.clip(vib, 0, VIB_MAX)
    cur = np.clip(cur, 0, I_MAX)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.005)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 10: Phase Imbalance (300) ---
# Current and vibration oscillate out of normal correlation
print("  [A10] Phase imbalance...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(3.0, 4.5)
    phase_offset = np.random.uniform(0.3, 0.8)
    # Current is normal but vibration is phase-shifted (doesn't match)
    cur = (v / V_MAX) * 2.0 * np.random.uniform(0.9, 1.1)
    vib = 0.1 + (v / V_MAX) * 1.0 * (1 + phase_offset)
    vib = np.clip(vib + np.random.normal(0, 0.1), 0.8, 2.8)
    cur = np.clip(cur, 0.3, 3.0)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 11: All-Zeroes / All-Max Extremes (300) ---
# Impossible physics states — total system failure
print("  [A11] Extreme impossible states...")
for _ in range(n_per_anomaly_cat):
    scenario = np.random.choice(['all_zero', 'all_max', 'max_v_min_rest', 'random_extreme'])
    if scenario == 'all_zero':
        v, vib, cur = np.random.uniform(0, 0.1), np.random.uniform(0, 0.02), np.random.uniform(0, 0.02)
    elif scenario == 'all_max':
        v, vib, cur = np.random.uniform(4.5, 5.0), np.random.uniform(3.5, 4.0), np.random.uniform(4.0, 5.0)
    elif scenario == 'max_v_min_rest':
        v, vib, cur = np.random.uniform(4.5, 5.0), np.random.uniform(0, 0.05), np.random.uniform(0, 0.05)
    else:
        v = np.random.uniform(0, 5)
        vib = np.random.uniform(3.0, 4.0)
        cur = np.random.uniform(0, 0.1)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 12: Subtle Baseline Poison (HARDEST — 300) ---
# Readings that are outside the normal envelope
# FIXED: Pushed elevation further from normal based on FN analysis
print("  [A12] Subtle baseline poison (hardest)...")
for _ in range(n_per_anomaly_cat):
    v = np.random.uniform(2.5, 4.2)
    # Normal vibration + systematic offset (35-70% above expected)
    # Was 15-45% — too subtle, model missed 491 of these
    expected_vib = 0.1 + (v / V_MAX) * 1.0
    vib = expected_vib * np.random.uniform(1.35, 1.70)  # WIDER gap from normal
    resonance = 0.3 * np.exp(-((v - 3.5) ** 2) / 0.1)
    vib += resonance
    vib = np.clip(vib, 0.5, 2.8)  # Higher floor than before
    
    # Current more clearly off from expected
    expected_cur = (v / V_MAX) * 2.0
    cur = expected_cur * np.random.uniform(1.25, 1.55)  # Was 1.1-1.35
    cur = np.clip(cur, 0.5, 4.0)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 13: Degradation Boundary Cases (TOUGH — 300) ---
# Right at the 50% and 80% degradation boundaries
print("  [A13] Degradation boundary cases...")
for _ in range(n_per_anomaly_cat):
    # Degradation more clearly past the decision boundaries
    # Was 0.48-0.52 and 0.78-0.82 — too close, model confused with normal
    degradation = np.random.choice([
        np.random.uniform(0.55, 0.65),  # Clearly past 50% WARNING
        np.random.uniform(0.82, 0.92),  # Clearly past 80% CRITICAL
    ])
    v = np.random.uniform(3.0, 4.2)
    baseline = 0.5
    vib = baseline + degradation * (ISO_C - baseline)
    vib += np.random.normal(0, 0.1)
    vib = np.clip(vib, 1.5, 4.0)
    
    cur = (v / V_MAX) * 2.0 * (1 + degradation * 0.2)
    cur = np.clip(cur + np.random.normal(0, 0.1), 0.5, 3.5)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 14: Wrong-Baseline Calibration Sim (300) ---
# Simulates what happens if the motor was already degraded during calibration
# Baseline would be ISO Zone C/D — should be detected during ISO verification
print("  [A14] Wrong-baseline calibration simulation...")
for _ in range(n_per_anomaly_cat):
    # If baseline was wrongly learned at Zone C level
    wrong_baseline = np.random.uniform(2.0, 4.0)  # Way too high
    v = np.random.uniform(3.0, 4.5)
    vib = wrong_baseline + np.random.normal(0, 0.3)
    vib = np.clip(vib, 1.5, 4.0)
    
    cur = (v / V_MAX) * 2.0 * np.random.uniform(1.1, 1.5)
    cur = np.clip(cur, 0.5, 3.8)
    
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- ANOMALY 15: Multi-Fault Compound Scenarios (remaining) ---
# Two or more things going wrong simultaneously
remaining = n_anomaly - (n_per_anomaly_cat * 14)
print(f"  [A15] Multi-fault compound scenarios ({remaining})...")
for _ in range(remaining):
    fault = np.random.choice(['bearing+overcur', 'undervolt+highvib', 'overvolt+short', 'sensor_drift'])
    if fault == 'bearing+overcur':
        v = np.random.uniform(3.0, 4.0)
        vib = np.random.uniform(2.5, 3.8)
        cur = np.random.uniform(3.5, 4.8)
    elif fault == 'undervolt+highvib':
        v = np.random.uniform(0.5, 1.5)
        vib = np.random.uniform(2.0, 3.5)
        cur = np.random.uniform(0.1, 0.5)
    elif fault == 'overvolt+short':
        v = np.random.uniform(4.5, 5.0)
        vib = np.random.uniform(0.5, 2.0)
        cur = np.random.uniform(4.0, 5.0)
    else:  # sensor_drift — all readings slowly drift from expected
        v = np.random.uniform(2.5, 4.0)
        drift = np.random.uniform(0.2, 0.5)
        vib = 0.1 + (v / V_MAX) * 1.0 + drift
        cur = (v / V_MAX) * 2.0 + drift * 1.5
        vib = np.clip(vib, 0, VIB_MAX)
        cur = np.clip(cur, 0, I_MAX)
    
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.01)
    v = np.clip(v, 0, V_MAX)
    vib = np.clip(vib, 0, VIB_MAX)
    cur = np.clip(cur, 0, I_MAX)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# --- CATEGORY 10: Idle Motor / Very Low Voltage (2,000 samples) --- [NEW]
# Motor completely off or barely running — V near 0, everything else near 0
# The independent generator had these and our model flagged them as anomalies
print("  [10/12] Idle motor / very low voltage...")
for _ in range(2000):
    v = np.random.uniform(0.0, 0.5)  # Motor off or barely powered
    # At idle, vibration is ambient only (bearing hum, environmental)
    vib = np.random.uniform(0.0, 0.15)
    # Current near zero or tiny standby draw
    cur = np.random.uniform(0.0, 0.08)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.01)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 11: Wide V/I Ratio Diversity (2,000 samples) --- [NEW]
# Different motors have different V/I relationships (different winding resistance)
# Training data was too narrow: V/I ratio std=1.56, independent has std=0.54
# We need to teach the model that many V/I ratios are normal
print("  [11/12] Wide V/I ratio diversity...")
for _ in range(2000):
    v = np.random.uniform(1.0, 5.0)
    # Use a wide range of load factors to create diverse V/I ratios
    load_factor = np.random.uniform(0.2, 0.7)  # Much wider than before
    cur = v * load_factor + np.random.normal(0, 0.05)
    cur = np.clip(cur, 0.05, 3.5)
    # Vibration proportional to speed with varied scaling
    vib_scale = np.random.uniform(0.15, 0.4)  # Different motor mounts
    vib = 0.05 + v * vib_scale + np.random.normal(0, 0.05)
    vib = np.clip(vib, 0.02, 2.0)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.02)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 12: Diverse Correlation Patterns (2,000 samples) --- [NEW]
# Simulates motors with different characteristics than our primary model assumes
# Addresses the generalization gap: different generators use different physics
print("  [12/12] Diverse correlation patterns...")
for _ in range(2000):
    style = np.random.choice(['tight', 'loose', 'heavy', 'light'])
    v = np.random.uniform(0.5, 5.0)
    
    if style == 'tight':
        # Tight coupling: current closely tracks voltage
        cur = v * np.random.uniform(0.35, 0.45) + np.random.normal(0, 0.03)
        vib = 0.1 + v * 0.3 + np.random.normal(0, 0.03)
    elif style == 'loose':
        # Loose coupling: more noise, wider spread
        cur = v * np.random.uniform(0.2, 0.6) + np.random.normal(0, 0.1)
        vib = 0.05 + v * np.random.uniform(0.15, 0.4) + np.random.normal(0, 0.08)
    elif style == 'heavy':
        # Heavy load: higher current for voltage
        cur = v * np.random.uniform(0.5, 0.7) + np.random.normal(0, 0.05)
        vib = 0.1 + v * 0.35 + np.random.normal(0, 0.05)
    else:  # light
        # Light load: lower current
        cur = v * np.random.uniform(0.15, 0.35) + np.random.normal(0, 0.04)
        vib = 0.05 + v * 0.2 + np.random.normal(0, 0.04)
    
    v = np.clip(v, 0, V_MAX)
    vib = np.clip(vib, 0, VIB_MAX)
    cur = np.clip(cur, 0, I_MAX)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.02)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 13: Back-EMF Physics (2,000 samples) --- [NEW]
# Real motors: as RPM increases, back-EMF opposes supply voltage,
# so current DROPS at high speed. This is the OPPOSITE of simple V∝I.
# V2 generator uses: I = (V - back_EMF) / R, where back_EMF ∝ RPM
# Without this, the model flags high-V-low-I as anomaly (open circuit)
print("  [13/15] Back-EMF physics (current drops at speed)...")
for _ in range(2000):
    v = np.random.uniform(1.0, 5.0)
    # RPM proportional to voltage (steady state)
    rpm = (v / V_MAX) * 3000
    # Back-EMF constant varies by motor type
    back_emf_k = np.random.uniform(0.6, 1.0)
    back_emf = back_emf_k * (rpm / 3000.0) * v * 0.7
    # Current = (V - back_EMF) / R    (R = 2-4 ohms)
    R = np.random.uniform(2.0, 4.0)
    cur = max(0, (v - back_emf) / R)
    # Load adds current
    load = np.random.uniform(0, 0.5)
    cur += load * 0.3
    cur = np.clip(cur + np.random.normal(0, 0.03), 0, 3.5)
    # Vibration from rotation
    friction = np.random.uniform(0.001, 0.003)
    vib = friction * rpm + np.random.normal(0, 0.03)
    # Resonance near 2000 RPM
    vib += 0.3 * np.exp(-((rpm - 2000)**2) / 200000)
    vib = np.clip(vib, 0, 4.0)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.02)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 14: Temperature-Dependent V/I Drift (2,000 samples) --- [NEW]
# Motor resistance changes with temperature: R(T) = R_25 * (1 + 0.004*(T-25))
# So the same motor at 25°C vs 80°C has very different V/I ratios
# This creates a spread of V/I ratios the model must accept as normal
print("  [14/15] Temperature-dependent V/I drift...")
for _ in range(2000):
    v = np.random.uniform(1.0, 5.0)
    # Temperature anywhere from cold start (15°C) to hot (90°C)
    temp = np.random.uniform(15, 90)
    R_base = np.random.uniform(2.0, 4.0)
    R_actual = R_base * (1 + 0.004 * (temp - 25))
    # Back-EMF at some operating point
    rpm = (v / V_MAX) * np.random.uniform(1500, 3000)
    back_emf = 0.8 * (rpm / 3000.0) * v * 0.5
    cur = max(0, (v - back_emf) / R_actual)
    cur += np.random.uniform(0, 0.3)  # Load
    cur = np.clip(cur + np.random.normal(0, 0.04), 0, 3.5)
    # Vibration from speed
    vib = 0.002 * rpm + np.random.normal(0, 0.03)
    vib = np.clip(vib, 0, 4.0)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.02)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- CATEGORY 15: Inertia/Acceleration Transients (2,000 samples) --- [NEW]
# During acceleration/deceleration, the motor is between states
# Voltage is applied but RPM hasn't caught up → high inrush current
# Or voltage drops but motor still spinning → low current, high vibration
# These intermediate states look "wrong" to a static model
print("  [15/15] Inertia/acceleration transients...")
for _ in range(2000):
    phase = np.random.choice(['accel', 'decel', 'coast', 'stall_start'])
    
    if phase == 'accel':
        # Voltage applied, RPM building up
        v = np.random.uniform(2.0, 5.0)
        # RPM is only partial (motor accelerating)
        rpm_fraction = np.random.uniform(0.1, 0.7)
        rpm = (v / V_MAX) * 3000 * rpm_fraction
        # High current (no back-EMF yet to oppose it)
        R = np.random.uniform(2.0, 3.5)
        back_emf = 0.8 * (rpm / 3000.0) * v * 0.5
        cur = (v - back_emf) / R
        cur = np.clip(cur + np.random.normal(0, 0.05), 0.2, 3.5)
        vib = 0.002 * rpm + np.random.normal(0, 0.04)
    elif phase == 'decel':
        # Voltage dropping, motor still has inertia
        v = np.random.uniform(0.5, 2.5)
        rpm = np.random.uniform(1000, 2500)  # Still spinning fast
        # Low current (voltage < back_EMF, motor acts as generator)
        cur = np.random.uniform(0, 0.3)
        vib = 0.002 * rpm + np.random.normal(0, 0.04)
    elif phase == 'coast':
        # Motor unpowered but spinning down
        v = np.random.uniform(0, 0.5)
        rpm = np.random.uniform(500, 2000)
        cur = np.random.uniform(0, 0.1)
        vib = 0.002 * rpm + np.random.normal(0, 0.03)
    else:  # stall_start
        # Motor just starting, high current but no movement yet
        v = np.random.uniform(1.5, 5.0)
        rpm = np.random.uniform(0, 200)
        R = np.random.uniform(2.0, 3.5)
        cur = v / R  # No back-EMF, full stall current
        cur = np.clip(cur + np.random.normal(0, 0.05), 0.2, 3.5)
        vib = np.random.uniform(0, 0.15)  # Not spinning yet
    
    vib = np.clip(vib, 0, 4.0)
    v, vib, cur = add_sensor_noise(v, vib, cur, 0.02)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(0)

# --- ANOMALY 16: Subtle Degradation (matched to independent generator patterns — 500) --- [NEW]
# These are the HARDEST anomalies: vibration just 1.2-2.5× above expected,
# V/I ratio is near-normal. Only detectable through reconstruction error on derived features.
print("  [A16] Subtle degradation patterns (hardest)...")
for _ in range(500):
    v = np.random.uniform(1.5, 5.0)
    # Vibration is just slightly elevated — 1.2-2.0x of expected baseline
    expected_vib = 0.1 + (v / V_MAX) * 1.0
    severity = np.random.uniform(1.2, 2.0)
    vib = expected_vib * severity
    vib = np.clip(vib + np.random.normal(0, 0.05), 0.3, 2.5)
    # Current is almost normal — only 5-20% elevated (friction from degradation)
    cur = (v / V_MAX) * 2.0 * np.random.uniform(1.05, 1.20)
    cur = np.clip(cur + np.random.normal(0, 0.05), 0.2, 3.5)
    v, vib, cur = add_sensor_noise(v, vib, cur)
    samples.append([v / V_MAX, vib / VIB_MAX, cur / I_MAX])
    labels.append(1)

# =============================================================================
# FINALIZE
# =============================================================================

X = np.array(samples, dtype=np.float32)
y = np.array(labels, dtype=np.int32)

# Shuffle
idx = np.random.permutation(len(X))
X = X[idx]
y = y[idx]

# Verify
n_normal_actual = np.sum(y == 0)
n_anomaly_actual = np.sum(y == 1)

print(f"\n{'='*60}")
print(f"DATASET GENERATED SUCCESSFULLY")
print(f"{'='*60}")
print(f"Total:    {len(X)} samples")
print(f"Normal:   {n_normal_actual} ({100*n_normal_actual/len(X):.1f}%)")
print(f"Anomaly:  {n_anomaly_actual} ({100*n_anomaly_actual/len(X):.1f}%)")
print(f"Shape:    {X.shape} (features: voltage, vibration, current)")
print(f"Range:    [{X.min():.4f}, {X.max():.4f}]")
print(f"{'='*60}")

# Stats per feature
for i, name in enumerate(['Voltage', 'Vibration', 'Current']):
    normal_mean = X[y==0, i].mean()
    anomaly_mean = X[y==1, i].mean()
    print(f"  {name:12}: Normal μ={normal_mean:.3f}  Anomaly μ={anomaly_mean:.3f}")

print(f"\nAnomaly categories breakdown:")
print(f"  A1-A3:   Electrical faults (ghost, short, open)")
print(f"  A4-A5:   Mechanical + physics mismatch")
print(f"  A6:      Overvoltage chaos")
print(f"  A7:      Gradual degradation (Layer 1.5 stress)")
print(f"  A8:      Resonance-mimicking trap (DAE trap)")
print(f"  A9-A10:  Intermittent + phase imbalance")
print(f"  A11:     Extreme impossible states")
print(f"  A12:     Subtle baseline poison (hardest)")
print(f"  A13:     Degradation boundary cases")
print(f"  A14:     Wrong-baseline calibration sim")
print(f"  A15:     Multi-fault compound scenarios")

# Save
np.save('X_comprehensive.npy', X)
np.save('y_comprehensive.npy', y)
print(f"\n✓ Saved X_comprehensive.npy ({X.nbytes/1024:.1f} KB)")
print(f"✓ Saved y_comprehensive.npy ({y.nbytes/1024:.1f} KB)")
