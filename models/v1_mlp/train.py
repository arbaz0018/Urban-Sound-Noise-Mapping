import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath("."))

from models.v1_mlp.model import MLP
from training.data_loader import get_data_loaders


# Device selection
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# Load datasets
train_loader, val_loader, test_loader = get_data_loaders(
    batch_size=16
)


# Initialize model
model = MLP(num_classes=50).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.0001
)


# Training configuration
EPOCHS = 20

best_accuracy = 0.0

os.makedirs("models/v1_mlp/checkpoints", exist_ok=True)

start_time = time.time()


# Training loop
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total
    train_loss = running_loss / len(train_loader)


    # Validation
    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total
    val_loss = val_loss / len(val_loader)


    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}%"
    )


    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "models/v1_mlp/checkpoints/best_model.pth"
        )


end_time = time.time()

print("\nTRAINING COMPLETED")
print("--------------------------")

print("Best Validation Accuracy:", best_accuracy)

print("Training Time:",
      round(end_time - start_time, 2), "seconds")

print("Device:", device)