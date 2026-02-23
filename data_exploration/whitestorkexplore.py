import pandas as pd
import numpy as np
import os

# Load your data
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'Variability of White Stork flight patterns prior to earthquakes.csv')
df = pd.read_csv(csv_path)

# 1. Basic shape
print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print()

# 2. Column names and types
print("=" * 60)
print("COLUMNS & DATA TYPES")
print("=" * 60)
print(df.dtypes)
print()

# 3. First few rows
print("=" * 60)
print("FIRST 5 ROWS (ALL COLUMNS)")
print("=" * 60)
print(df.head())
print()

# 4. Data completeness
print("=" * 60)
print("MISSING DATA")
print("=" * 60)
print(df.isnull().sum())
print()

# 5. Unique values for key columns
print("=" * 60)
print("UNIQUE VALUES")
print("=" * 60)
print(f"Unique timestamps: {df['timestamp'].nunique()}")
print(f"Unique sensor types: {df['sensor-type'].unique() if 'sensor-type' in df.columns else 'N/A'}")
print(f"Unique individuals: {df['individual-taxon-canonical-name'].nunique()}")
print(f"Individual IDs: {df['tag-local-identifier'].nunique()}")
print()

# 6. Time range
print("=" * 60)
print("TEMPORAL COVERAGE")
print("=" * 60)
df['timestamp'] = pd.to_datetime(df['timestamp'])
print(f"Earliest timestamp: {df['timestamp'].min()}")
print(f"Latest timestamp: {df['timestamp'].max()}")
print(f"Date range: {(df['timestamp'].max() - df['timestamp'].min()).days} days")
print()

# 7. Geographic range
print("=" * 60)
print("GEOGRAPHIC COVERAGE")
print("=" * 60)
print(f"Latitude range: {df['location-lat'].min():.2f} to {df['location-lat'].max():.2f}")
print(f"Longitude range: {df['location-long'].min():.2f} to {df['location-long'].max():.2f}")
print()

# 8. Sample of data by individual
print("=" * 60)
print("DATA BY INDIVIDUAL")
print("=" * 60)
individual_counts = df.groupby('tag-local-identifier').size().sort_values(ascending=False)
print(individual_counts)
print()

# 9. Look for accelerometer data
print("=" * 60)
print("SENSOR TYPES PRESENT")
print("=" * 60)
if 'sensor-type' in df.columns:
    print(df['sensor-type'].value_counts())
else:
    print("No 'sensor-type' column found")
    print("Available columns with 'accel' or 'accelerometer':")
    print([col for col in df.columns if 'accel' in col.lower()])
