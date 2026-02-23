import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import os

print("=" * 70)
print("WEEK 3: MECHANISTIC HYPOTHESIS TESTING")
print("=" * 70)

# Load Week 2 results
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
results_path = os.path.join(script_dir, 'week2_results.csv')
earthquakes_path = os.path.join(parent_dir, 'earthquakes_2013-2021.csv')
results = pd.read_csv(results_path)
earthquakes = pd.read_csv(earthquakes_path)

print(f"\nLoaded {len(results)} bird-earthquake pairs from Week 2")

# ========================================================================
# TEST 1: DISTANCE DEPENDENCE
# ========================================================================
print("\n" + "=" * 70)
print("TEST 1: DISTANCE DEPENDENCE")
print("=" * 70)
print("\nQuestion: Do birds closer to epicenters show STRONGER slowdown?")
print("If YES → Birds sense proximity (distance-dependent detection)")
print("If NO → Birds sense global signal (distance-independent detection)")

# Create distance bins
results['distance_bin'] = pd.cut(
    results['distance_km'],
    bins=[0, 100, 200, 300, 400, 500],
    labels=['0-100km', '100-200km', '200-300km', '300-400km', '400-500km']
)

# Calculate mean speed change per distance bin
distance_analysis = results.groupby('distance_bin', observed=False).agg({
    'speed_change_percent': ['mean', 'median', 'std', 'count'],
    'pre_eq_speed': 'mean',
    'baseline_speed': 'mean'
}).round(3)

print("\nSpeed change by distance to epicenter:")
print(distance_analysis)

# Statistical test: Spearman correlation (non-parametric)
results_clean = results.dropna(subset=['distance_km', 'speed_change_percent'])
corr_distance, p_distance = stats.spearmanr(
    results_clean['distance_km'],
    results_clean['speed_change_percent']
)

print(f"\nSpearman correlation (distance vs. speed change):")
print(f"  Correlation coefficient: {corr_distance:.4f}")
print(f"  p-value: {p_distance:.6f}")

if p_distance < 0.05:
    if corr_distance < 0:
        print(f"  ✅ SIGNIFICANT: Birds closer to epicenter show STRONGER slowdown")
        print(f"     (closer = more negative speed change)")
    else:
        print(f"  ✅ SIGNIFICANT: Birds farther from epicenter show STRONGER slowdown")
        print(f"     (unexpected direction)")
else:
    print(f"  ❌ NOT SIGNIFICANT: Distance does not predict slowdown magnitude")
    print(f"     (suggests global signal, not proximity-dependent)")

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))
distance_bins_data = results.groupby('distance_bin')['speed_change_percent'].apply(list)
ax.boxplot([distance_bins_data[bin] for bin in ['0-100km', '100-200km', '200-300km', '300-400km', '400-500km']],
           labels=['0-100km', '100-200km', '200-300km', '300-400km', '400-500km'])
ax.set_xlabel('Distance to Epicenter')
ax.set_ylabel('Speed Change Before Earthquake (%)')
ax.set_title('TEST 1: Does closeness to epicenter affect slowdown?')
ax.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='No change')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('test1_distance_dependence.png', dpi=300, bbox_inches='tight')
print(f"\n✅ Saved: test1_distance_dependence.png")
plt.close()

# ========================================================================
# TEST 2: MAGNITUDE DEPENDENCE
# ========================================================================
print("\n" + "=" * 70)
print("TEST 2: MAGNITUDE DEPENDENCE")
print("=" * 70)
print("\nQuestion: Do LARGER earthquakes trigger STRONGER slowdown?")
print("If YES → Bigger quakes have stronger precursor signals")
print("If NO → All earthquakes trigger same response regardless of size")

# Results already has magnitude from Week 2 - just use it directly
results_merged = results.copy()

# Create magnitude bins
results_merged['magnitude_bin'] = pd.cut(
    results_merged['magnitude'],
    bins=[4.0, 4.5, 5.0, 5.5, 6.0, 10.0],
    labels=['M4.0-4.5', 'M4.5-5.0', 'M5.0-5.5', 'M5.5-6.0', 'M6.0+']
)

# Calculate mean speed change per magnitude bin
magnitude_analysis = results_merged.groupby('magnitude_bin', observed=False).agg({
    'speed_change_percent': ['mean', 'median', 'std', 'count'],
    'pre_eq_speed': 'mean',
    'baseline_speed': 'mean'
}).round(3)

print("\nSpeed change by earthquake magnitude:")
print(magnitude_analysis)

# Statistical test: Spearman correlation
results_mag_clean = results_merged.dropna(subset=['magnitude', 'speed_change_percent'])
corr_mag, p_mag = stats.spearmanr(
    results_mag_clean['magnitude'],
    results_mag_clean['speed_change_percent']
)

print(f"\nSpearman correlation (magnitude vs. speed change):")
print(f"  Correlation coefficient: {corr_mag:.4f}")
print(f"  p-value: {p_mag:.6f}")

if p_mag < 0.05:
    if corr_mag < 0:
        print(f"  ✅ SIGNIFICANT: LARGER earthquakes trigger STRONGER slowdown")
        print(f"     (magnitude increase → more negative speed change)")
    else:
        print(f"  ✅ SIGNIFICANT: SMALLER earthquakes trigger STRONGER slowdown")
        print(f"     (unexpected inverse relationship)")
else:
    print(f"  ❌ NOT SIGNIFICANT: Magnitude does not predict slowdown strength")
    print(f"     (suggests threshold effect, not magnitude-dependent)")

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))
mag_bins_data = results_merged.groupby('magnitude_bin')['speed_change_percent'].apply(list)
ax.boxplot([mag_bins_data[m] for m in ['M4.0-4.5', 'M4.5-5.0', 'M5.0-5.5', 'M5.5-6.0', 'M6.0+']],
           labels=['M4.0-4.5', 'M4.5-5.0', 'M5.0-5.5', 'M5.5-6.0', 'M6.0+'])
ax.set_xlabel('Earthquake Magnitude')
ax.set_ylabel('Speed Change Before Earthquake (%)')
ax.set_title('TEST 2: Do larger earthquakes trigger stronger slowdown?')
ax.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='No change')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('test2_magnitude_dependence.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: test2_magnitude_dependence.png")
plt.close()

# ========================================================================
# TEST 3: TIME WINDOW SPECIFICITY
# ========================================================================
print("\n" + "=" * 70)
print("TEST 3: TIME WINDOW SPECIFICITY")
print("=" * 70)
print("\nQuestion: WHEN does slowdown occur?")
print("If 1-2 days before: Fast precursor (EM signals, foreshocks)")
print("If 3-5 days before: Moderate precursor (stress buildup)")
print("If 5-7 days before: Slow precursor (larger-scale EM effects)")

# Recalculate with multiple time windows
from math import radians, cos, sin, asin, sqrt

def haversine(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return 6371 * c

# Load cleaned stork data
storks_path = os.path.join(script_dir, 'whitestorks_cleaned.csv')
storks = pd.read_csv(storks_path)
storks['timestamp'] = pd.to_datetime(storks['timestamp'])
earthquakes['timestamp'] = pd.to_datetime(earthquakes['timestamp'])

# Reset index to avoid pandas issues
storks = storks.reset_index(drop=True)
earthquakes = earthquakes.reset_index(drop=True)

# Baseline speeds from Week 2
baseline_speeds = {}
for bird_id in storks['tag-local-identifier'].unique():
    bird_data = storks[storks['tag-local-identifier'] == bird_id]
    baseline_speeds[bird_id] = bird_data['speed_kmh'].mean()

print("\nAnalyzing multiple time windows before earthquakes...")
print("(This may take a few minutes with large datasets...)\n")

time_window_results = []
bird_ids = storks['tag-local-identifier'].unique()

for window_idx, window_days in enumerate([1, 2, 3, 5, 7]):
    print(f"  Processing {window_days}-day window ({window_idx+1}/5)...")
    pre_eq_speeds = []
    baseline_speeds_list = []
    
    for eq_idx, (_, eq) in enumerate(earthquakes.iterrows()):
        if pd.isna(eq['latitude']) or pd.isna(eq['longitude']):
            continue
        
        eq_time = pd.Timestamp(eq['timestamp'])
        pre_start = eq_time - pd.Timedelta(days=window_days)
        pre_end = eq_time
        
        # Find all stork data in time window (vectorized)
        time_mask = (storks['timestamp'] >= pre_start) & (storks['timestamp'] < pre_end)
        pre_window_storks = storks[time_mask].copy().reset_index(drop=True)
        
        if pre_window_storks.empty:
            continue
        
        # Calculate distances for all storks (vectorized)
        lats1 = np.radians(pre_window_storks['location-lat'].values)
        lons1 = np.radians(pre_window_storks['location-long'].values)
        lat2 = np.radians(eq['latitude'])
        lon2 = np.radians(eq['longitude'])
        
        dlat = lat2 - lats1
        dlon = lon2 - lons1
        a = np.sin(dlat/2)**2 + np.cos(lats1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        distances = 6371 * c
        pre_window_storks['distance'] = distances
        
        # Filter to birds within 500km and group by bird in one pass
        near_storks = pre_window_storks[pre_window_storks['distance'] < 500]
        
        if near_storks.empty:
            continue
        
        # Group by bird and calculate stats at once
        for bird_id, bird_group in near_storks.groupby('tag-local-identifier'):
            window_speed = bird_group['speed_kmh'].mean()
            baseline = baseline_speeds.get(bird_id, np.nan)
            
            if not pd.isna(baseline) and baseline > 0 and not np.isnan(window_speed):
                pre_eq_speeds.append(window_speed)
                baseline_speeds_list.append(baseline)
    
    if len(pre_eq_speeds) > 1:
        mean_pre = np.mean(pre_eq_speeds)
        mean_base = np.mean(baseline_speeds_list)
        pct_change = ((mean_pre - mean_base) / mean_base * 100) if mean_base > 0 else np.nan
        
        # Statistical test
        stat, p_val = stats.mannwhitneyu(pre_eq_speeds, baseline_speeds_list)
        
        if not np.isnan(pct_change):
            time_window_results.append({
                'window_days': window_days,
                'n_pairs': len(pre_eq_speeds),
                'mean_pre_speed': mean_pre,
                'mean_baseline': mean_base,
                'pct_change': pct_change,
                'p_value': p_val
            })

time_window_df = pd.DataFrame(time_window_results)
print("\nSpeed change by pre-event time window:")
print(time_window_df.to_string(index=False))

# Create visualization
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_window_df['window_days'], time_window_df['pct_change'], 
        marker='o', linewidth=2, markersize=10, color='darkred')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Days Before Earthquake')
ax.set_ylabel('Speed Change (%)')
ax.set_title('TEST 3: When do storks slow down before earthquakes?')
ax.set_xticks([1, 2, 3, 5, 7])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('test3_time_window.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: test3_time_window.png")
plt.close()

# ========================================================================
# TEST 4: INDIVIDUAL VARIATION
# ========================================================================
print("\n" + "=" * 70)
print("TEST 4: INDIVIDUAL VARIATION")
print("=" * 70)
print("\nQuestion: Do ALL birds show slowdown, or just some?")
print("If ALL birds: Robust biological response (shared mechanism)")
print("If SOME birds: Individual sensitivity variation")

individual_analysis = results.groupby('bird_id').agg({
    'speed_change_percent': ['mean', 'median', 'count'],
    'pre_eq_speed': 'mean',
    'baseline_speed': 'mean'
}).round(3)

print("\nPer-bird analysis:")
print(individual_analysis)

# Count how many birds show negative speed change (slowdown)
birds_with_slowdown = results.groupby('bird_id').apply(
    lambda x: (x['speed_change_percent'] < 0).sum() / len(x) * 100
).sort_values(ascending=False)

print("\nPercent of observations with slowdown, by bird:")
for bird_id, pct in birds_with_slowdown.items():
    print(f"  Bird {bird_id}: {pct:.1f}% of observations slower")

# Statistical test per bird
individual_results = []
for bird_id in results['bird_id'].unique():
    bird_results = results[results['bird_id'] == bird_id]
    bird_pre_speeds = bird_results['pre_eq_speed'].dropna()
    bird_baseline_speeds = bird_results['baseline_speed'].dropna()
    
    if len(bird_pre_speeds) > 1:
        stat, p_val = stats.mannwhitneyu(bird_pre_speeds, bird_baseline_speeds)
        mean_change = ((bird_pre_speeds.mean() - bird_baseline_speeds.mean()) 
                      / bird_baseline_speeds.mean() * 100)
    else:
        stat, p_val = np.nan, np.nan
        mean_change = np.nan
    
    individual_results.append({
        'bird_id': bird_id,
        'n_pairs': len(bird_results),
        'mean_speed_change_%': mean_change,
        'p_value': p_val,
        'significant': 'Yes' if p_val < 0.05 else 'No' if not np.isnan(p_val) else 'N/A'
    })

individual_df = pd.DataFrame(individual_results).sort_values('n_pairs', ascending=False)
print("\nStatistical test per individual bird:")
print(individual_df.to_string(index=False))

# Count birds with significant slowdown
sig_birds = sum(individual_df['significant'] == 'Yes')
total_birds = len(individual_df)
print(f"\nBirds showing SIGNIFICANT slowdown: {sig_birds}/{total_birds} ({sig_birds/total_birds*100:.1f}%)")

# Create visualization
fig, ax = plt.subplots(figsize=(12, 6))
bird_ids = individual_df['bird_id'].astype(str)
changes = individual_df['mean_speed_change_%']
colors = ['red' if sig == 'Yes' else 'gray' for sig in individual_df['significant']]
ax.bar(range(len(individual_df)), changes, color=colors, alpha=0.7)
ax.set_xticks(range(len(individual_df)))
ax.set_xticklabels(bird_ids, rotation=45)
ax.set_ylabel('Mean Speed Change Before Earthquakes (%)')
ax.set_title('TEST 4: Do all birds show slowdown? (red=significant, gray=not significant)')
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('test4_individual_variation.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: test4_individual_variation.png")
plt.close()

# ========================================================================
# SUMMARY & CONCLUSIONS
# ========================================================================
print("\n" + "=" * 70)
print("WEEK 3 SUMMARY")
print("=" * 70)

print("\n✅ TEST 1 (Distance Dependence):")
if p_distance < 0.05:
    print(f"   SIGNIFICANT (p={p_distance:.6f})")
    if corr_distance < 0:
        print("   → Birds closer to epicenter show STRONGER slowdown")
        print("   → Interpretation: Distance-dependent detection mechanism")
    else:
        print(f"   → Unexpected: Farther birds show stronger slowdown")
else:
    print(f"   NOT SIGNIFICANT (p={p_distance:.6f})")
    print("   → Distance does not predict slowdown")
    print("   → Interpretation: Global signal (not proximity-dependent)")

print("\n✅ TEST 2 (Magnitude Dependence):")
if p_mag < 0.05:
    print(f"   SIGNIFICANT (p={p_mag:.6f})")
    if corr_mag < 0:
        print("   → Larger earthquakes trigger STRONGER slowdown")
        print("   → Interpretation: Magnitude-dependent precursor strength")
    else:
        print(f"   → Unexpected: Smaller earthquakes trigger stronger slowdown")
else:
    print(f"   NOT SIGNIFICANT (p={p_mag:.6f})")
    print("   → Magnitude does not predict slowdown")
    print("   → Interpretation: Threshold effect or saturation")

print("\n✅ TEST 3 (Time Window Specificity):")
fastest_window = time_window_df.loc[time_window_df['pct_change'].idxmin()]
print(f"   Strongest slowdown: {int(fastest_window['window_days'])} days before (- {abs(fastest_window['pct_change']):.1f}%)")
if fastest_window['window_days'] <= 2:
    print("   → Fast precursor signal (EM, foreshocks)")
elif fastest_window['window_days'] <= 4:
    print("   → Moderate precursor signal (stress buildup)")
else:
    print("   → Slow precursor signal (large-scale EM changes)")

print("\n✅ TEST 4 (Individual Variation):")
print(f"   {sig_birds}/{total_birds} birds show significant slowdown ({sig_birds/total_birds*100:.1f}%)")
if sig_birds >= total_birds * 0.7:
    print("   → Robust biological response (shared mechanism across birds)")
else:
    print("   → Individual variation in sensitivity")

# Save summary
summary_df = pd.DataFrame({
    'Test': ['Distance Dependence', 'Magnitude Dependence', 'Time Window', 'Individual Variation'],
    'Result': [
        f"{'Sig' if p_distance < 0.05 else 'Not Sig'} (p={p_distance:.4f})",
        f"{'Sig' if p_mag < 0.05 else 'Not Sig'} (p={p_mag:.4f})",
        f"Peak at {int(fastest_window['window_days'])} days",
        f"{sig_birds}/{total_birds} birds significant"
    ],
    'Interpretation': [
        'Distance-dependent' if p_distance < 0.05 else 'Global signal',
        'Magnitude-dependent' if p_mag < 0.05 else 'Threshold effect',
        'Moderate-speed precursor' if fastest_window['window_days'] <= 4 else 'Slow precursor',
        'Robust response' if sig_birds >= total_birds * 0.7 else 'Variable sensitivity'
    ]
})

summary_path = os.path.join(script_dir, 'week3_summary.csv')
summary_df.to_csv(summary_path, index=False)
print("\n✅ Saved: week3_summary.csv")

print("\n" + "=" * 70)
print("END WEEK 3 ANALYSIS")
print("=" * 70)
print("\nVisualizations saved:")
print("  - test1_distance_dependence.png")
print("  - test2_magnitude_dependence.png")
print("  - test3_time_window.png")
print("  - test4_individual_variation.png")
