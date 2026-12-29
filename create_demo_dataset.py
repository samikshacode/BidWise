
from pathlib import Path
import pandas as pd

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Input and output paths
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sample"
OUTPUT_PATH = OUTPUT_DIR / "demo_impressions.csv"

# Create sample directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read 1000 advertising impressions
df = pd.read_csv(INPUT_PATH, nrows=1000)

# Save demonstration dataset
df.to_csv(OUTPUT_PATH, index=False)

# Display confirmation
print("Demo dataset created successfully!")
print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Saved at: {OUTPUT_PATH}")
