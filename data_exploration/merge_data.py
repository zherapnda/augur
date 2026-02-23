import pandas as pd
import os
from datetime import timedelta

# Resolve data/output folders relative to this script
data_folder = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "Wikelski_Data"))
output_folder = data_folder

if not os.path.isdir(data_folder):
    parent = os.path.dirname(data_folder)
    available = os.listdir(parent) if os.path.exists(parent) else []
    raise FileNotFoundError(f"Data folder not found: {data_folder}. Available in {parent}: {available}")

print("Loading data files...")

# Helpers
def _find_header_row(df_raw, keywords=("lat", "latitude")):
    # More robust detection: look for rows where several cells match common header tokens
    header_tokens = ('lat', 'lon', 'mag', 'dep', 'datetime', 'time', 'date')
    for i in range(len(df_raw)):
        row = df_raw.iloc[i].tolist()
        row_vals = [str(x).strip().lower() for x in row if pd.notna(x)]
        if not row_vals:
            continue
        match_count = 0
        for v in row_vals:
            for tok in header_tokens:
                # consider exact match or short token presence (e.g., 'lat' in 'lat')
                if v == tok or v == tok.upper().lower() or tok in v.split():
                    match_count += 1
                    break
        # if multiple header-like tokens are present, treat this as header row
        if match_count >= 2:
            return i
    return None

# File paths
anim_jan_path = os.path.join(data_folder, "Data_Anim_Jan_Apr.xlsx")
anim_oct_path = os.path.join(data_folder, "Data_Anim_Oct_Nov.xlsx")
eq_jan_path = os.path.join(data_folder, "Data_EQ_Jan_Apr.xlsx")
eq_oct_path = os.path.join(data_folder, "Data_EQ_Oct_Nov.xlsx")

for p in (anim_jan_path, anim_oct_path, eq_jan_path, eq_oct_path):
    if not os.path.exists(p):
        raise FileNotFoundError(f"Expected file not found: {p}. Available: {os.listdir(data_folder)}")

# Load animal data
df_anim_jan = pd.read_excel(anim_jan_path)
df_anim_oct = pd.read_excel(anim_oct_path)

# Load and detect header for Jan-Apr earthquake data
df_eq_jan_raw = pd.read_excel(eq_jan_path, header=None)
header_row = _find_header_row(df_eq_jan_raw)
if header_row is not None:
    df_eq_jan = pd.read_excel(eq_jan_path, header=header_row)
    # Drop potential 'units' row that often follows the header (like '[deg]')
    first_row_vals = [str(x).strip() for x in df_eq_jan.iloc[0].tolist()]
    if any(v.startswith('[') and v.endswith(']') for v in first_row_vals if v):
        df_eq_jan = df_eq_jan.iloc[1:].reset_index(drop=True)
else:
    print("Warning: Could not detect header row for Jan-Apr earthquake data; proceeding with default read")
    df_eq_jan = pd.read_excel(eq_jan_path)

df_eq_oct = pd.read_excel(eq_oct_path)

print("Normalizing column names...")
# Normalize all column names (lowercase, strip whitespace)
df_anim_jan.columns = [col.lower().strip() for col in df_anim_jan.columns]
df_anim_oct.columns = [col.lower().strip() for col in df_anim_oct.columns]
df_eq_jan.columns = [col.lower().strip() for col in df_eq_jan.columns]
df_eq_oct.columns = [col.lower().strip() for col in df_eq_oct.columns]

# Detect common datetime/magnitude column names and normalize them to 'datetime' and 'mag'
def _find_and_rename_datetime_mag(df):
    dt_candidates = ('datetime', 'date_time', 'date/time', 'time', 'timestamp', 'date')
    mag_candidates = ('mag', 'magnitude')
    cols_lower = [c.lower() for c in df.columns]
    # datetime
    found_dt = None
    for cand in dt_candidates:
        for c in df.columns:
            if cand in c.lower():
                found_dt = c
                break
        if found_dt:
            break
    if found_dt and found_dt != 'datetime':
        df.rename(columns={found_dt: 'datetime'}, inplace=True)
    # magnitude
    found_mag = None
    for cand in mag_candidates:
        for c in df.columns:
            if cand in c.lower():
                found_mag = c
                break
        if found_mag:
            break
    if found_mag and found_mag != 'mag':
        df.rename(columns={found_mag: 'mag'}, inplace=True)

# Apply to earthquake dataframes
_find_and_rename_datetime_mag(df_eq_jan)
_find_and_rename_datetime_mag(df_eq_oct)

print("Converting to proper data types...")
# Safe conversions with checks
for df, name in ((df_eq_jan, 'eq_jan'), (df_eq_oct, 'eq_oct')):
    if 'mag' in df.columns:
        df['mag'] = pd.to_numeric(df['mag'], errors='coerce')
    # try common datetime column names
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

for df in (df_anim_jan, df_anim_oct):
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

# Remove rows with invalid datetimes in earthquake data
if 'datetime' in df_eq_jan.columns:
    df_eq_jan = df_eq_jan[df_eq_jan['datetime'].notna()]
if 'datetime' in df_eq_oct.columns:
    df_eq_oct = df_eq_oct[df_eq_oct['datetime'].notna()]

print("\n" + "=" * 80)
print("ADDING EARTHQUAKE LABELS")
print("=" * 80)

def add_earthquake_labels(df_anim, df_eq, period_name, window_hours=24):
    """Add earthquake labels to animal data"""
    df_anim = df_anim.copy().reset_index(drop=True)
    df_eq = df_eq.copy()

    # Prepare columns
    df_anim['has_earthquake_next_24h'] = False
    df_anim['earthquake_magnitude'] = None
    df_anim['hours_to_earthquake'] = None

    total_with_eq = 0
    n_obs = len(df_anim)

    if n_obs == 0:
        print(f"Warning: No observations in animal data for {period_name}")
        return df_anim

    if 'datetime' not in df_anim.columns:
        raise KeyError(f"Datetime column not found in animal data for {period_name}")
    if 'datetime' not in df_eq.columns:
        raise KeyError(f"Datetime column not found in earthquake data for {period_name}")

    # Ensure datetime types
    df_anim['datetime'] = pd.to_datetime(df_anim['datetime'], errors='coerce')
    df_eq['datetime'] = pd.to_datetime(df_eq['datetime'], errors='coerce')

    # Drop invalid eq datetimes
    df_eq = df_eq.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)

    for i, anim_time in enumerate(df_anim['datetime']):
        if pd.isna(anim_time):
            continue
        future_time = anim_time + timedelta(hours=window_hours)
        eq_in_window = df_eq[(df_eq['datetime'] >= anim_time) & (df_eq['datetime'] <= future_time)]
        if len(eq_in_window) > 0:
            closest_eq = eq_in_window.iloc[0]
            df_anim.loc[i, 'has_earthquake_next_24h'] = True
            # safe magnitude read
            mag_val = closest_eq['mag'] if 'mag' in df_eq.columns else None
            df_anim.loc[i, 'earthquake_magnitude'] = mag_val
            hours_diff = (closest_eq['datetime'] - anim_time).total_seconds() / 3600
            df_anim.loc[i, 'hours_to_earthquake'] = hours_diff
            total_with_eq += 1

    pct = (100 * total_with_eq / n_obs) if n_obs > 0 else 0.0
    print(f"\nOK {period_name}:")
    print(f"  Total observations: {n_obs}")
    print(f"  With earthquakes in next 24h: {total_with_eq}")
    print(f"  Percentage: {pct:.2f}%")

    return df_anim

# Process both periods
df_anim_jan_labeled = add_earthquake_labels(df_anim_jan, df_eq_jan, "Jan-Apr")
df_anim_oct_labeled = add_earthquake_labels(df_anim_oct, df_eq_oct, "Oct-Nov")

# Combine
print("\nCombining both time periods...")
df_combined = pd.concat([df_anim_oct_labeled, df_anim_jan_labeled], ignore_index=True)
if 'datetime' in df_combined.columns:
    df_combined = df_combined.sort_values('datetime').reset_index(drop=True)

# Save
os.makedirs(output_folder, exist_ok=True)
output_file = os.path.join(output_folder, "unified_animal_earthquake_data.csv")
df_combined.to_csv(output_file, index=False)

print("\n" + "=" * 80)
print("FINAL DATASET CREATED")
print("=" * 80)

print(f"\nOK Saved to: {output_file}")
print(f"\nDataset info:")
print(f"- Total observations: {len(df_combined)}")
if 'datetime' in df_combined.columns and len(df_combined) > 0:
    print(f"- Date range: {df_combined['datetime'].min()} to {df_combined['datetime'].max()}")
else:
    print("- Date range: N/A")
total_eq = df_combined['has_earthquake_next_24h'].sum() if 'has_earthquake_next_24h' in df_combined.columns else 0
pct = (100 * total_eq / len(df_combined)) if len(df_combined) > 0 else 0.0
print(f"- Total with earthquakes: {total_eq}")
print(f"- Percentage: {pct:.2f}%")

print(f"\nFirst 10 rows:")
cols_to_show = [c for c in ['datetime', 'odbasum_mean', 'has_earthquake_next_24h', 'earthquake_magnitude', 'hours_to_earthquake'] if c in df_combined.columns]
if cols_to_show:
    print(df_combined[cols_to_show].head(10))
else:
    print("None of the requested columns are present in the combined dataframe. Available columns:", df_combined.columns.tolist())

print("\nOK WEEK 1 COMPLETE: Unified dataset ready for ML models!")
