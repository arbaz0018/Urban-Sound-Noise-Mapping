import os
import pandas as pd

CSV_PATH = "datasets/ESC-50-master/meta/esc50.csv"

df = pd.read_csv(CSV_PATH)

train_df = df[df["fold"].isin([1, 2, 3])].copy()
val_df = df[df["fold"] == 4].copy()
test_df = df[df["fold"] == 5].copy()

# Find source recordings shared by validation and testing
shared_sources = set(val_df["src_file"]) & set(test_df["src_file"])

print("Overlapping source recordings:", shared_sources)

# Move shared validation recordings into the test set
move_to_test = val_df[val_df["src_file"].isin(shared_sources)]

test_df = pd.concat([test_df, move_to_test])
val_df = val_df[~val_df["src_file"].isin(shared_sources)]

# Save datasets
os.makedirs("datasets/processed", exist_ok=True)

train_df.to_csv("datasets/processed/train.csv", index=False)
val_df.to_csv("datasets/processed/validation.csv", index=False)
test_df.to_csv("datasets/processed/test.csv", index=False)

# Verify source separation
train_sources = set(train_df["src_file"])
val_sources = set(val_df["src_file"])
test_sources = set(test_df["src_file"])

print("\nFINAL DATASET SUMMARY")
print("--------------------------")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nSOURCE OVERLAP CHECK")
print("Train-Validation:", len(train_sources & val_sources))
print("Train-Test:", len(train_sources & test_sources))
print("Validation-Test:", len(val_sources & test_sources))

print("\nDataset preparation completed!")