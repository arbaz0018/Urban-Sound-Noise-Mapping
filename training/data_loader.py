import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class UrbanSoundDataset(Dataset):

    def __init__(self, split):

        feature_path = f"datasets/processed/features/X_{split}.npy"
        label_path = f"datasets/processed/features/y_{split}.npy"

        self.features = np.load(feature_path)
        self.labels = np.load(label_path)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        # Load Mel features
        x = torch.tensor(
            self.features[index],
            dtype=torch.float32
        )

        # Normalize features
        x = torch.clamp(
            (x + 80.0) / 80.0,
            0.0,
            1.0
        )

        # Load label
        y = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        # Add channel dimension
        x = x.unsqueeze(0)

        return x, y


def get_data_loaders(batch_size=16):

    train_dataset = UrbanSoundDataset("train")
    val_dataset = UrbanSoundDataset("validation")
    test_dataset = UrbanSoundDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = get_data_loaders()

    X, y = next(iter(train_loader))

    print("DATA LOADER TEST")
    print("------------------------")

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    print("Input batch shape:", X.shape)
    print("Label batch shape:", y.shape)

    print(
        "Device available:",
        "CUDA" if torch.cuda.is_available() else "CPU"
    )

    print("\nDataLoader working successfully!")