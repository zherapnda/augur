import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt
import os

# Load your data
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'Variability of White Stork flight patterns prior to earthquakes.csv')
df = pd.read_csv(csv_path)

# Convert timestamp to datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Sort by bird and time and reset index
df = df.sort_values(['tag-local-identifier', 'timestamp']).reset_index(drop=True)

print(f"Loaded {len(df)} GPS points")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# Function to calculate distance between two lat/lon points (in km)
def haversine(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # Earth radius in km
    return c * r

# Calculate distance traveled between consecutive points using vectorized operations
def calculate_distances(group):
    """Calculate distance for each row compared to previous row in group"""
    group = group.copy()
    
    # Get shifted values (previous row for each bird)
    lat1 = group['location-lat'].shift(1)
    lon1 = group['location-long'].shift(1)
    lat2 = group['location-lat']
    lon2 = group['location-long']
    
    # Vectorized haversine calculation
    lon1, lat1, lon2, lat2 = np.radians(lon1), np.radians(lat1), np.radians(lon2), np.radians(lat2)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    group['distance_km'] = c * 6371  # Earth radius in km
    
    # Calculate time difference
    group['time_diff_hours'] = group['timestamp'].diff().dt.total_seconds() / 3600
    
    # Calculate speed
    group['speed_kmh'] = np.where(group['time_diff_hours'] > 0, 
                                   group['distance_km'] / group['time_diff_hours'], 
                                   0)
    
    return group

# Apply calculation per bird
df = df.groupby('tag-local-identifier', group_keys=False).apply(calculate_distances)

# Remove unrealistic speeds (>100 km/h is impossible for storks)
df = df[df['speed_kmh'] <= 100].reset_index(drop=True)

print(f"After cleaning: {len(df)} points")
print(f"\nSpeed statistics:")
print(f"  Mean: {df['speed_kmh'].mean():.2f} km/h")
print(f"  Median: {df['speed_kmh'].median():.2f} km/h")
print(f"  Max: {df['speed_kmh'].max():.2f} km/h")

# Save cleaned data
output_path = os.path.join(script_dir, 'whitestorks_cleaned.csv')
df.to_csv(output_path, index=False)
print(f"\nSaved to: {output_path}")
