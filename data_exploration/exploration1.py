import pandas as pd
import os

# File names
anim_jan_apr = "Data_Anim_Jan_Apr.xlsx"
anim_oct_nov = "Data_Anim_Oct_Nov.xlsx"
eq_jan_apr = "Data_EQ_Jan_Apr.xlsx"
eq_oct_nov = "Data_EQ_Oct_Nov.xlsx"

# Resolve data folder relative to this script (robust to current working directory)
data_folder = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "Wikelski_Data"))
# Verify the data folder exists and the expected files are present.
if not os.path.isdir(data_folder):
	parent = os.path.dirname(data_folder)
	available = os.listdir(parent) if os.path.exists(parent) else []
	raise FileNotFoundError(f"Data folder not found: {data_folder}. Available in {parent}: {available}")

required_files = [anim_jan_apr, anim_oct_nov, eq_jan_apr, eq_oct_nov]
missing = [f for f in required_files if not os.path.exists(os.path.join(data_folder, f))]
if missing:
	raise FileNotFoundError(f"Missing files in {data_folder}: {missing}. Available: {os.listdir(data_folder)}")

print("=" * 80)
print("LOADING ANIMAL DATA (Jan-Apr 2017)")
print("=" * 80)

df_anim_jan = pd.read_excel(os.path.join(data_folder, anim_jan_apr))

print(f"\nShape: {df_anim_jan.shape}")
print(f"Rows: {df_anim_jan.shape[0]}, Columns: {df_anim_jan.shape[1]}")

print("\nColumn names:")
print(df_anim_jan.columns.tolist())

print("\nFirst 5 rows:")
print(df_anim_jan.head())

print("\nData types:")
print(df_anim_jan.dtypes)

# STEP 3B: Load the second animal data file
print("\n" + "=" * 80)
print("LOADING ANIMAL DATA (Oct-Nov 2016)")
print("=" * 80)

df_anim_oct = pd.read_excel(os.path.join(data_folder, anim_oct_nov))

print(f"\nShape: {df_anim_oct.shape}")
print("\nColumn names:")
print(df_anim_oct.columns.tolist())
print("\nFirst 5 rows:")
print(df_anim_oct.head())

# STEP 3C: Load earthquake data (Jan-Apr)
print("\n" + "=" * 80)
print("LOADING EARTHQUAKE DATA (Jan-Apr 2017)")
print("=" * 80)

df_eq_jan = pd.read_excel(os.path.join(data_folder, eq_jan_apr))

print(f"\nShape: {df_eq_jan.shape}")
print("\nColumn names:")
print(df_eq_jan.columns.tolist())
print("\nFirst 5 rows:")
print(df_eq_jan.head())

# STEP 3D: Load earthquake data (Oct-Nov)
print("\n" + "=" * 80)
print("LOADING EARTHQUAKE DATA (Oct-Nov 2016)")
print("=" * 80)

df_eq_oct = pd.read_excel(os.path.join(data_folder, eq_oct_nov))

print(f"\nShape: {df_eq_oct.shape}")
print("\nColumn names:")
print(df_eq_oct.columns.tolist())
print("\nFirst 5 rows:")
print(df_eq_oct.head())

# STEP 3E: Quick summary
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Animal data (Jan-Apr): {df_anim_jan.shape[0]} rows × {df_anim_jan.shape[1]} columns")
print(f"Animal data (Oct-Nov): {df_anim_oct.shape[0]} rows × {df_anim_oct.shape[1]} columns")
print(f"Earthquake data (Jan-Apr): {df_eq_jan.shape[0]} rows × {df_eq_jan.shape[1]} columns")
print(f"Earthquake data (Oct-Nov): {df_eq_oct.shape[0]} rows × {df_eq_oct.shape[1]} columns")
