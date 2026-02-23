import pandas as pd
import numpy as np
from scipy import stats
from math import radians, cos, sin, asin, sqrt
import os

print("=" * 70)
print("WEEK 2: NULL MODEL VALIDATION")
print("=" * 70)

# Load cleaned data
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
storks_path = os.path.join(script_dir, 'whitestorks_cleaned.csv')
earthquakes_path = os.path.join(parent_dir, 'earthquakes_2013-2021.csv')
storks = pd.read_csv(storks_path).reset_index(drop=True)
earthquakes = pd.read_csv(earthquakes_path).reset_index(drop=True)

# Convert timestamps
storks['timestamp'] = pd.to_datetime(storks['timestamp'])
earthquakes['timestamp'] = pd.to_datetime(earthquakes['timestamp'])

# Validate data - check for missing values in critical columns
print("\nData validation:")
print(f"  Storks: {len(storks)} rows, {storks[['location-lat', 'location-long', 'timestamp', 'speed_kmh']].isna().sum().sum()} NaN values")
print(f"  Earthquakes: {len(earthquakes)} rows, {earthquakes[['latitude', 'longitude', 'timestamp', 'magnitude']].isna().sum().sum()} NaN values")

# Remove rows with NaN in critical columns
storks = storks.dropna(subset=['location-lat', 'location-long', 'timestamp', 'speed_kmh']).reset_index(drop=True)
earthquakes = earthquakes.dropna(subset=['latitude', 'longitude', 'timestamp', 'magnitude']).reset_index(drop=True)

print(f"  After cleanup: {len(storks)} stork records, {len(earthquakes)} earthquake records")

# Haversine distance function
def haversine(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return 6371 * c  # km

print("\n[1/3] Calculating baseline speeds (normal days)...")

# Calculate baseline speeds per bird (use mean of all non-zero speeds)
baseline_speeds = storks[storks['speed_kmh'] > 0].groupby('tag-local-identifier')['speed_kmh'].mean().to_dict()

print(f"Calculated baseline speeds for {len(baseline_speeds)} birds")

print("\n[2/3] Finding bird-earthquake pairs (within 500km)...")

# More efficient vectorized approach
results = []
bird_ids = storks['tag-local-identifier'].unique()

print(f"Processing {len(earthquakes)} earthquakes with {len(bird_ids)} birds...")

for eq_idx, (_, eq) in enumerate(earthquakes.iterrows()):
    if eq_idx % 1000 == 0:
        print(f"  Earthquake {eq_idx}/{len(earthquakes)}... ({len(results)} pairs so far)")
    
    # Skip if earthquake has NaN values
    if pd.isna(eq['latitude']) or pd.isna(eq['longitude']) or pd.isna(eq['magnitude']):
        continue
    
    eq_time = pd.Timestamp(eq['timestamp'])
    pre_start = eq_time - pd.Timedelta(days=7)
    pre_end = eq_time
    
    # Find all stork data within time window
    time_mask = (storks['timestamp'] >= pre_start) & (storks['timestamp'] < pre_end)
    pre_eq_storks = storks[time_mask].copy()
    
    if pre_eq_storks.empty:
        continue
    
    # Calculate distances for all stork positions at once (vectorized)
    lats1 = np.radians(pre_eq_storks['location-lat'].values)
    lons1 = np.radians(pre_eq_storks['location-long'].values)
    lat2 = np.radians(eq['latitude'])
    lon2 = np.radians(eq['longitude'])
    
    dlat = lat2 - lats1
    dlon = lon2 - lons1
    a = np.sin(dlat/2)**2 + np.cos(lats1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    distances = 6371 * c
    
    pre_eq_storks['distance'] = distances
    
    # Filter to birds within 500km and calculate their mean distance
    for bird_id in bird_ids:
        bird_pre_eq = pre_eq_storks[pre_eq_storks['tag-local-identifier'] == bird_id]
        
        if bird_pre_eq.empty:
            continue
        
        mean_dist = bird_pre_eq['distance'].mean()
        
        if mean_dist < 500 and not np.isnan(mean_dist):
            pre_speed = bird_pre_eq['speed_kmh'].mean()
            baseline = baseline_speeds.get(bird_id, np.nan)
            
            # Skip if data is invalid
            if pd.isna(baseline) or baseline <= 0 or pd.isna(pre_speed) or pre_speed < 0:
                continue
            
            results.append({
                'earthquake_idx': eq_idx,
                'bird_id': bird_id,
                'magnitude': eq['magnitude'],
                'distance_km': mean_dist,
                'pre_eq_speed': pre_speed,
                'baseline_speed': baseline,
                'speed_change_percent': ((pre_speed - baseline) / baseline * 100) if baseline > 0 else 0
            })

print(f"Found {len(results)} bird-earthquake pairs within 500km")

print("\n[3/3] Statistical comparison...")

# Extract speeds from results
pre_eq_speeds = [r['pre_eq_speed'] for r in results]
baseline_speeds_list = [r['baseline_speed'] for r in results]

# Verify we have data
if len(pre_eq_speeds) == 0:
    print("ERROR: No valid bird-earthquake pairs found!")
    exit(1)

print(f"\nPre-earthquake speeds (n={len(pre_eq_speeds)}):")
print(f"  Mean: {np.mean(pre_eq_speeds):.3f} km/h")
print(f"  Median: {np.median(pre_eq_speeds):.3f} km/h")
print(f"  Std: {np.std(pre_eq_speeds):.3f} km/h")
print(f"  Min: {np.min(pre_eq_speeds):.3f} km/h")
print(f"  Max: {np.max(pre_eq_speeds):.3f} km/h")

print(f"\nBaseline speeds (n={len(baseline_speeds_list)}):")
print(f"  Mean: {np.mean(baseline_speeds_list):.3f} km/h")
print(f"  Median: {np.median(baseline_speeds_list):.3f} km/h")
print(f"  Std: {np.std(baseline_speeds_list):.3f} km/h")
print(f"  Min: {np.min(baseline_speeds_list):.3f} km/h")
print(f"  Max: {np.max(baseline_speeds_list):.3f} km/h")

# Mann-Whitney U test (non-parametric test)
if len(pre_eq_speeds) > 1:
    stat, p_value = stats.mannwhitneyu(pre_eq_speeds, baseline_speeds_list)
    print(f"\nMann-Whitney U Test:")
    print(f"  Test statistic: {stat:.0f}")
    print(f"  p-value: {p_value:.6f}")
    
    if p_value < 0.05:
        print(f"  Result: ✅ SIGNIFICANT difference (p < 0.05)")
        print(f"  Interpretation: Storks move DIFFERENTLY before earthquakes")
    else:
        print(f"  Result: ❌ NO significant difference (p >= 0.05)")
        print(f"  Interpretation: Stork speeds are similar to baseline")
else:
    print("Not enough data for statistical test")

# Save results
results_df = pd.DataFrame(results)
output_path = os.path.join(script_dir, 'week2_results.csv')
results_df.to_csv(output_path, index=False)
print(f"\nSaved {len(results_df)} results to: {output_path}")

print("\n" + "=" * 70)
print("END WEEK 2 ANALYSIS")
print("=" * 70)
