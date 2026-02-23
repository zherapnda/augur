import pandas as pd
import numpy as np
import os

print("=" * 70)
print("ENRICHING WEEK 2 RESULTS WITH MISSING COLUMNS")
print("=" * 70)

# -------------------------------------------------
# CONFIG: update filenames / column names if needed
# -------------------------------------------------

# Get absolute paths
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

RESULTS_CSV = os.path.join(script_dir, "week2_results.csv")
EQ_CSV = os.path.join(parent_dir, "earthquakes_2013-2021.csv")
STORKS_CSV = os.path.join(script_dir, "whitestorks_cleaned.csv")
OUTPUT_CSV = os.path.join(script_dir, "week2_results_enriched.csv")

# Column names in results
RESULTS_EQ_INDEX_COL = "earthquake_idx"   # links to row in earthquake file

# Column names in earthquakes file
EQ_TIME_COL = "timestamp"
EQ_LAT_COL = "latitude"
EQ_LON_COL = "longitude"
EQ_DEPTH_COL = "depth_km"

# -------------------------------------------------
# 1. Load data
# -------------------------------------------------
results = pd.read_csv(RESULTS_CSV)
earthquakes = pd.read_csv(EQ_CSV)

print(f"Loaded {len(results)} rows from {RESULTS_CSV}")
print(f"Loaded {len(earthquakes)} rows from {EQ_CSV}")

# Ensure earthquake index alignment:
# If earthquakes.csv has a column that is already an index, set it here.
# Otherwise we assume earthquakes are in the same order and earthquake_idx
# is a 0-based row index. If your index is 1-based, subtract 1 before merge.
if RESULTS_EQ_INDEX_COL not in results.columns:
    raise ValueError(f"{RESULTS_EQ_INDEX_COL} not found in {RESULTS_CSV}")

# If your earthquake_idx is 1-based, uncomment:
# results[RESULTS_EQ_INDEX_COL] = results[RESULTS_EQ_INDEX_COL] - 1

# Give earthquakes a numeric index to merge on
earthquakes_indexed = earthquakes.reset_index(drop=True).copy()
earthquakes_indexed["earthquake_idx"] = earthquakes_indexed.index

# -------------------------------------------------
# 2. Parse datetimes
# -------------------------------------------------
earthquakes_indexed[EQ_TIME_COL] = pd.to_datetime(earthquakes_indexed[EQ_TIME_COL], errors="coerce")

# -------------------------------------------------
# 3. Load stork data to get bird observation timestamps
# -------------------------------------------------
storks = pd.read_csv(STORKS_CSV)
storks['timestamp'] = pd.to_datetime(storks['timestamp'], errors='coerce')

# Create a mapping of tag-local-identifier to numeric bird_id
# In week2_null_model.py, bird_id comes from tag-local-identifier
# We need to get the last observation timestamp for each bird
stork_timestamps = storks.groupby('tag-local-identifier')['timestamp'].max().reset_index()
stork_timestamps.rename(columns={
    'tag-local-identifier': 'bird_id',
    'timestamp': 'bird_timestamp'
}, inplace=True)

# -------------------------------------------------
# 4. Merge earthquake data into results
# -------------------------------------------------
merge_cols = ["earthquake_idx", EQ_TIME_COL, EQ_LAT_COL, EQ_LON_COL]

# Depth column may have a different name; handle gracefully
if EQ_DEPTH_COL in earthquakes_indexed.columns:
    merge_cols.append(EQ_DEPTH_COL)
else:
    # Try common alternative name
    if "depth" in earthquakes_indexed.columns:
        EQ_DEPTH_COL = "depth"
        merge_cols.append(EQ_DEPTH_COL)
    else:
        print("Warning: no depth column found in earthquake file; depth_km will be NaN.")

eq_subset = earthquakes_indexed[merge_cols].copy()

enriched = results.merge(
    eq_subset,
    on="earthquake_idx",
    how="left",
    suffixes=("", "_eq")
)

# Merge in bird timestamps
enriched = enriched.merge(
    stork_timestamps,
    on='bird_id',
    how='left'
)

# -------------------------------------------------
# 5. Compute days_before_eq
# -------------------------------------------------
enriched["days_before_eq"] = (enriched[EQ_TIME_COL] - enriched['bird_timestamp']).dt.days

# Usually you want only pre-event data (positive days_before_eq).
# Do NOT filter here; plotting script can decide. But ensure int type.
enriched["days_before_eq"] = enriched["days_before_eq"].astype("Int64")

# -------------------------------------------------
# 6. Add depth_km column
# -------------------------------------------------
# Normalize name to depth_km in results
if EQ_DEPTH_COL in enriched.columns:
    enriched["depth_km"] = pd.to_numeric(enriched[EQ_DEPTH_COL], errors="coerce")
else:
    enriched["depth_km"] = np.nan

# -------------------------------------------------
# 7. Derive region from latitude / longitude
# -------------------------------------------------
def classify_region(lat, lon):
    """
    Very simple tectonic-region classifier based on lat/lon.
    Tune thresholds if needed to better match your earlier analysis.
    """
    if pd.isna(lat) or pd.isna(lon):
        return np.nan

    # Example: Mediterranean vs Central Asia based on rough bounding boxes
    # Mediterranean: roughly 20W–45E, 25N–48N
    if -20 <= lon <= 45 and 25 <= lat <= 48:
        return "Mediterranean"

    # Central Asia: roughly 45E–80E, 20N–45N
    if 45 < lon <= 80 and 20 <= lat <= 45:
        return "Central Asia"

    # Outside study regions
    return "Other"

enriched["region"] = enriched.apply(
    lambda row: classify_region(row.get(EQ_LAT_COL), row.get(EQ_LON_COL)),
    axis=1
)

# Optional: drop rows outside the two main regions
# enriched = enriched[enriched["region"].isin(["Mediterranean", "Central Asia"])]

# -------------------------------------------------
# 8. Save enriched results
# -------------------------------------------------
enriched.to_csv(OUTPUT_CSV, index=False)
print(f"Saved enriched file with new columns to {OUTPUT_CSV}")
print("New columns available:", [c for c in ["days_before_eq", "region", "depth_km"] if c in enriched.columns])
