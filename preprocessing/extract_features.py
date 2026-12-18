import os
import json
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

# -----------------------------
# CONFIGURATION
# -----------------------------

AUDIO_PATH = "datasets/ESC-50-master/audio"
OUTPUT_PATH = "datasets/processed/features"

SAMPLE_RATE = 22050
DURATION = 5
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

os.makedirs(OUTPUT_PATH, exist_ok=True)

# -----------------------------
# LOAD DATASET SPLITS
# -----------------------------

train_df = pd.read_csv("datasets/processed/train.csv")
val_df = pd.read_csv("datasets/processed/validation.csv")
test_df = pd.read_csv("datasets/processed/test.csv")

# Create a consistent label mapping
classes = sorted(train_df["category"].unique())

class_to_index = {
    name: index for index, name in enumerate(classes)
}

with open(
    os.path.join(OUTPUT_PATH, "classes.json"),
    "w"
) as f:
    json.dump(class_to_index, f, indent=4)


# -----------------------------
# FEATURE EXTRACTION FUNCTION
# -----------------------------

def extract_features(df, split_name):

    features = []
    labels = []

    print(f"\nExtracting {split_name} features...")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        filename = row["filename"]
        file_path = os.path.join(AUDIO_PATH, filename)

        # Load audio
        audio, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        # Ensure every recording is exactly 5 seconds
        required_length = SAMPLE_RATE * DURATION

        if len(audio) < required_length:
            audio = np.pad(
                audio,
                (0, required_length - len(audio))
            )
        else:
            audio = audio[:required_length]

        # Generate Mel Spectrogram
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS
        )

        # Convert to log scale
        mel_db = librosa.power_to_db(
            mel,
            ref=np.max
        )

        features.append(mel_db.astype(np.float32))

        labels.append(class_to_index[row["category"]])

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    # Save features and labels
    np.save(
        os.path.join(OUTPUT_PATH, f"X_{split_name}.npy"),
        X
    )

    np.save(
        os.path.join(OUTPUT_PATH, f"y_{split_name}.npy"),
        y
    )

    print(f"{split_name} feature shape:", X.shape)
    print(f"{split_name} label shape:", y.shape)

    return X, y


# -----------------------------
# PROCESS ALL THREE SPLITS
# -----------------------------

X_train, y_train = extract_features(train_df, "train")
X_val, y_val = extract_features(val_df, "validation")
X_test, y_test = extract_features(test_df, "test")


# -----------------------------
# FINAL SUMMARY
# -----------------------------

print("\nFEATURE EXTRACTION COMPLETED!")
print("--------------------------------")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Number of classes:", len(classes))
print("Mel bands:", N_MELS)
print("Sample rate:", SAMPLE_RATE)

print("\nFeatures saved in:", OUTPUT_PATH)