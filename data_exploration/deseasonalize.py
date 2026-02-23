import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

print("=" * 80)
print("DE-SEASONALIZATION: Remove Hour-of-Day Effects")
print("=" * 80)

# Resolve paths relative to script
data_file = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "Wikelski_Data", "unified_animal_earthquake_data.csv"))
if not os.path.exists(data_file):
    raise FileNotFoundError(f"Data file not found: {data_file}")

# Load data
df = pd.read_csv(data_file)
if 'datetime' not in df.columns:
    raise KeyError("Required column 'datetime' not found in data")
df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
df = df[df['datetime'].notna()].reset_index(drop=True)
df['hour'] = df['datetime'].dt.hour

# Identify activity column robustly
activity_candidates = ['odbasum_mean', 'odba_mean', 'odba_sum', 'activity', 'activity_deseasonal']
activity_col = next((c for c in activity_candidates if c in df.columns), None)
if activity_col is None:
    raise KeyError(f"No activity column found. Tried: {activity_candidates}. Available: {df.columns.tolist()}")

print(f"\nActivity column: {activity_col}")
print(f"Total observations: {len(df)}")

# Step 1 & 2: Vectorized de-seasonalization (z-score within each hour)
print("\nComputing hour-of-day statistics and de-seasonalizing (vectorized)")
group = df.groupby('hour')[activity_col]
# use ddof=0 for population std to avoid NaN when count=1
mean_by_hour = group.transform('mean')
std_by_hour = group.transform(lambda x: x.std(ddof=0))
# compute z-score; where std is 0 or NaN, set z to 0
df['activity_deseasonal'] = (df[activity_col] - mean_by_hour) / std_by_hour.replace(0, np.nan)
df['activity_deseasonal'] = df['activity_deseasonal'].fillna(0)

print(f"De-seasonalization complete!")
print(f"\nDe-seasonalized activity statistics:")
print(f"Mean: {df['activity_deseasonal'].mean():.4f} (should be ~0)")
print(f"Std: {df['activity_deseasonal'].std():.4f} (should be ~1)")
print(f"Min: {df['activity_deseasonal'].min():.4f}")
print(f"Max: {df['activity_deseasonal'].max():.4f}")

# Step 3: Visualize the difference
print("\nCreating visualization...")
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Original activity by hour
hour_means_orig = df.groupby('hour')[activity_col].mean().reindex(range(24))
axes[0].plot(range(24), hour_means_orig, marker='o', linewidth=2, markersize=8)
axes[0].set_xlabel('Hour of Day')
axes[0].set_ylabel('Mean Activity (Original)')
axes[0].set_title('Original Activity Shows Strong Daily Rhythm')
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(range(0, 24, 2))

# De-seasonalized activity by hour
hour_means_deseasonal = df.groupby('hour')['activity_deseasonal'].mean().reindex(range(24))
axes[1].plot(range(24), hour_means_deseasonal, marker='o', linewidth=2, markersize=8, color='orange')
axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero line')
axes[1].set_xlabel('Hour of Day')
axes[1].set_ylabel('Mean De-seasonalized Activity')
axes[1].set_title('After De-seasonalization: Daily Rhythm Removed')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(range(0, 24, 2))

plt.tight_layout()
out_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'data_exploration'))
os.makedirs(out_dir, exist_ok=True)
plot_path = os.path.join(out_dir, 'deseasonalization_check.png')
plt.savefig(plot_path, dpi=150)
print(f"OK Saved: {os.path.relpath(plot_path)}")

# Step 4: Save de-seasonalized data
output_file = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'Wikelski_Data', 'unified_deseasonal.csv'))
os.makedirs(os.path.dirname(output_file), exist_ok=True)
df.to_csv(output_file, index=False)
print(f"\nOK Saved de-seasonalized data to: {output_file}")

print("\nNEXT STEP: Run the 4 anomaly detection methods on this de-seasonalized data")
