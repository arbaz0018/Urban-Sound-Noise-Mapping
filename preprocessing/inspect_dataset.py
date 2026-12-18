import os
import pandas as pd

DATASET_PATH = "datasets/ESC-50-master"

AUDIO_PATH = os.path.join(DATASET_PATH, "audio")
METADATA_PATH = os.path.join(DATASET_PATH, "meta", "esc50.csv")

print("=" * 60)
print("ESC-50 DATASET INSPECTION")
print("=" * 60)

# Check folders
print("\nChecking dataset folders...")

print("Audio folder exists:", os.path.exists(AUDIO_PATH))
print("Metadata exists:", os.path.exists(METADATA_PATH))

# Load metadata
df = pd.read_csv(METADATA_PATH)

print("\nTotal recordings:", len(df))
print("Total sound classes:", df["category"].nunique())
print("Total major categories:", df["category"].nunique())

print("\nDataset columns:")
print(df.columns.tolist())

print("\nFirst 10 recordings:")
print(df.head(10).to_string(index=False))

print("\nSound class distribution:")
print(df["category"].value_counts().sort_index())

print("\nAudio files available:", len(os.listdir(AUDIO_PATH)))

print("\nMissing values:")
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)