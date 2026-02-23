import pandas as pd
import requests
from datetime import datetime

print("Downloading earthquake data from USGS...")

url = "https://earthquake.usgs.gov/fdsnws/event/1/query"

# Query parameters: M4.0+ earthquakes in the stork region during your data period
params = {
    "starttime": "2013-09-01",      # When your stork data starts
    "endtime": "2021-03-31",        # When your stork data ends
    "minmagnitude": 4.0,            # Only significant earthquakes
    "minlatitude": 10,              # Southern boundary (North Africa)
    "maxlatitude": 60,              # Northern boundary (Northern Europe)
    "minlongitude": -20,            # Western boundary
    "maxlongitude": 75,             # Eastern boundary
    "format": "geojson"
}

try:
    response = requests.get(url, params=params)
    response.raise_for_status()
    earthquakes = response.json()
    
    eq_list = []
    for feature in earthquakes['features']:
        props = feature['properties']
        geom = feature['geometry']
        
        eq_list.append({
            'timestamp': pd.to_datetime(props['time'], unit='ms'),
            'magnitude': props['mag'],
            'latitude': geom['coordinates'][1],
            'longitude': geom['coordinates'][0],
            'depth_km': geom['coordinates'][2],
            'location': props.get('place', 'Unknown')
        })
    
    eq_df = pd.DataFrame(eq_list)
    eq_df = eq_df.sort_values('timestamp')
    
    print(f"\nDownloaded {len(eq_df)} earthquakes (M4.0+)")
    print(f"Date range: {eq_df['timestamp'].min()} to {eq_df['timestamp'].max()}")
    print(f"\nMagnitude distribution:")
    print(f"  M4.0-4.5: {len(eq_df[eq_df['magnitude'] < 4.5])}")
    print(f"  M4.5-5.0: {len(eq_df[(eq_df['magnitude'] >= 4.5) & (eq_df['magnitude'] < 5.0)])}")
    print(f"  M5.0-5.5: {len(eq_df[(eq_df['magnitude'] >= 5.0) & (eq_df['magnitude'] < 5.5)])}")
    print(f"  M5.5+: {len(eq_df[eq_df['magnitude'] >= 5.5])}")
    
    print(f"\nFirst 10 earthquakes:")
    print(eq_df.head(10))
    
    # Save to CSV
    eq_df.to_csv('earthquakes_2013-2021.csv', index=False)
    print("\nSaved to: earthquakes_2013-2021.csv")
    
except Exception as e:
    print(f"Error downloading data: {e}")
    print("Make sure you have internet connection and requests library installed")
    print("Install with: pip install requests")
