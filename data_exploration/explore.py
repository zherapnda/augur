import pandas as pd
import numpy as np
from pathlib import Path

# Load the unified data using absolute path
script_dir = Path(__file__).parent
df = pd.read_csv(script_dir.parent / "Wikelski_Data" / "unified_animal_earthquake_data.csv")
df['datetime'] = pd.to_datetime(df['datetime'])

print("=" * 80)
print("FULL DATA EXPLORATION")
print("=" * 80)

# 1. Date range
print(f"\n📅 DATE RANGE:")
print(f"   Start: {df['datetime'].min()}")
print(f"   End:   {df['datetime'].max()}")
print(f"   Total duration: {(df['datetime'].max() - df['datetime'].min()).days} days")

# 2. Data completeness
print(f"\n📊 DATA COMPLETENESS (non-null counts):")
for col in ['cow_mean', 'dog_mean', 'sheep_mean', 'cow_sum_mean', 'dog_sum_mean', 'sheep_sum_mean']:
    non_null = df[col].notna().sum()
    print(f"   {col}: {non_null} rows ({100*non_null/len(df):.1f}%)")

# 3. Earthquake labels
print(f"\n🌍 EARTHQUAKE LABELS:")
print(f"   Total rows: {len(df)}")
print(f"   Rows with earthquake in next 24h: {df['has_earthquake_next_24h'].sum()}")
print(f"   Percentage with upcoming earthquake: {100*df['has_earthquake_next_24h'].mean():.1f}%")

# 4. Earthquake magnitude distribution
eq_rows = df[df['earthquake_magnitude'].notna()]
print(f"\n📈 EARTHQUAKE MAGNITUDES:")
print(f"   Min magnitude: {eq_rows['earthquake_magnitude'].min():.1f}")
print(f"   Max magnitude: {eq_rows['earthquake_magnitude'].max():.1f}")
print(f"   Mean magnitude: {eq_rows['earthquake_magnitude'].mean():.1f}")

# 5. Count earthquakes by magnitude bins
print(f"\n📊 EARTHQUAKES BY MAGNITUDE:")
mag_bins = [0, 2, 3, 4, 5, 7]
for i in range(len(mag_bins)-1):
    count = ((df['earthquake_magnitude'] >= mag_bins[i]) & 
             (df['earthquake_magnitude'] < mag_bins[i+1])).sum()
    print(f"   M{mag_bins[i]}-{mag_bins[i+1]}: {count} rows")

# 6. Hours to earthquake distribution
print(f"\n⏰ HOURS TO EARTHQUAKE (when earthquake coming):")
hours = df[df['hours_to_earthquake'].notna()]['hours_to_earthquake']
print(f"   Min: {hours.min():.1f} hours")
print(f"   Max: {hours.max():.1f} hours")
print(f"   Mean: {hours.mean():.1f} hours")

# 7. Identify the two time periods
print(f"\n📆 TIME PERIODS:")
period1 = df[df['cow_mean'].notna()]
period2 = df[df['cow_sum_mean'].notna()]
print(f"   Period 1 (Oct-Nov 2016): {period1['datetime'].min()} to {period1['datetime'].max()}")
print(f"   Period 1 rows: {len(period1)}")
print(f"   Period 2 (Jan-Apr 2017): {period2['datetime'].min()} to {period2['datetime'].max()}")
print(f"   Period 2 rows: {len(period2)}")

# 8. Check for overlap or gap
print(f"\n🔍 GAP BETWEEN PERIODS:")
gap_start = period1['datetime'].max()
gap_end = period2['datetime'].min()
print(f"   Gap from {gap_start} to {gap_end}")
print(f"   Gap duration: {(gap_end - gap_start).days} days")

# 9. Sample of earthquake events
print(f"\n🌋 SAMPLE EARTHQUAKE EVENTS (M >= 4.0):")
big_eq = df[df['earthquake_magnitude'] >= 4.0][['datetime', 'earthquake_magnitude', 'hours_to_earthquake']].drop_duplicates()
print(big_eq.head(10).to_string())

print("\n" + "=" * 80)