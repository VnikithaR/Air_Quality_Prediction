
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

# Find CSV and Excel files in data/raw.
files = [
    path for path in RAW_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in {".csv", ".xlsx", ".xls"}
]

print("\nDATASETS FOUND")
for index, path in enumerate(files, start=1):
    print(f"{index}. {path.name}")

if not files:
    raise FileNotFoundError(
        "No CSV or Excel files found in data/raw."
    )

filename = input(
    "\nEnter the exact filename to inspect: "
).strip()

file_path = RAW_DIR / filename

if not file_path.is_file():
    raise FileNotFoundError(
        f"File not found: {file_path}"
    )

suffix = file_path.suffix.lower()

if suffix == ".csv":
    df = pd.read_csv(file_path, low_memory=False)
elif suffix == ".xlsx":
    df = pd.read_excel(file_path, engine="openpyxl")
else:
    df = pd.read_excel(file_path)

print("\n" + "=" * 60)
print("DATASET INSPECTION")
print("=" * 60)

print("\nFilename:", file_path.name)
print("Shape (rows, columns):", df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes.to_string())

print("\nFIRST FIVE ROWS")
print(df.head().to_string())

print("\nMISSING VALUES")
print(df.isna().sum().sort_values(ascending=False).to_string())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nNUMERIC SUMMARY")
print(df.describe().round(2).to_string())
