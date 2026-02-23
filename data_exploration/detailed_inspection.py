import pandas as pd
import os

# Resolve data folder relative to this script
data_folder = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "Wikelski_Data"))

# Ensure folder exists
if not os.path.isdir(data_folder):
    parent = os.path.dirname(data_folder)
    available = os.listdir(parent) if os.path.exists(parent) else []
    raise FileNotFoundError(f"Data folder not found: {data_folder}. Available in {parent}: {available}")

print("=" * 80)
print("ANIMAL DATA (Jan-Apr)")
print("=" * 80)

anim_jan_path = os.path.join(data_folder, "Data_Anim_Jan_Apr.xlsx")
if not os.path.exists(anim_jan_path):
    raise FileNotFoundError(f"Missing file: {anim_jan_path}. Available: {os.listdir(data_folder)}")
df_anim_jan = pd.read_excel(anim_jan_path)
print("Columns:", df_anim_jan.columns.tolist())
print("Shape:", df_anim_jan.shape)
print("\nFirst 3 rows:")
print(df_anim_jan.head(3))

print("\n" + "=" * 80)
print("ANIMAL DATA (Oct-Nov)")
print("=" * 80)

anim_oct_path = os.path.join(data_folder, "Data_Anim_Oct_Nov.xlsx")
if not os.path.exists(anim_oct_path):
    raise FileNotFoundError(f"Missing file: {anim_oct_path}. Available: {os.listdir(data_folder)}")
df_anim_oct = pd.read_excel(anim_oct_path)
print("Columns:", df_anim_oct.columns.tolist())
print("Shape:", df_anim_oct.shape)
print("\nFirst 3 rows:")
print(df_anim_oct.head(3))

print("\n" + "=" * 80)
print("EARTHQUAKE DATA (Jan-Apr) - Finding header row")
print("=" * 80)

eq_jan_path = os.path.join(data_folder, "Data_EQ_Jan_Apr.xlsx")
if not os.path.exists(eq_jan_path):
    raise FileNotFoundError(f"Missing file: {eq_jan_path}. Available: {os.listdir(data_folder)}")

# Read the file without assuming headers
df_eq_jan_raw = pd.read_excel(eq_jan_path, header=None)

print(f"Shape: {df_eq_jan_raw.shape}")
print("\nFirst 10 rows (to find where actual data starts):")
for i in range(min(10, len(df_eq_jan_raw))):
    print(f"Row {i}: {df_eq_jan_raw.iloc[i].tolist()}")

# Find the row that contains a header like "LAT" or "Latitude" (search whole row)
header_row = None
for i in range(len(df_eq_jan_raw)):
    row_vals = [str(x).strip().lower() for x in df_eq_jan_raw.iloc[i].tolist() if pd.notna(x)]
    if any('lat' in v or 'latitude' in v for v in row_vals):
        header_row = i
        print(f"\n✓ Header row found at index: {header_row}")
        break

if header_row is not None:
    df_eq_jan = pd.read_excel(eq_jan_path, header=header_row)
    print(f"Columns: {df_eq_jan.columns.tolist()}")
    print(f"Shape: {df_eq_jan.shape}")
    print("\nFirst 3 rows:")
    print(df_eq_jan.head(3))
else:
    print("Warning: Could not find a header row containing 'LAT' or 'Latitude' in the first 100 rows.\nProceeding with raw read (no header).")
    df_eq_jan = pd.read_excel(eq_jan_path)

print("\n" + "=" * 80)
print("EARTHQUAKE DATA (Oct-Nov)")
print("=" * 80)

df_eq_oct = pd.read_excel(os.path.join(data_folder, "Data_EQ_Oct_Nov.xlsx"))
print("Columns:", df_eq_oct.columns.tolist())
print("Shape:", df_eq_oct.shape)
print("\nFirst 3 rows:")
print(df_eq_oct.head(3))
