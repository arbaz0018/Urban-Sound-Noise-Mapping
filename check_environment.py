import torch
import librosa
import numpy as np

print("=" * 50)
print("URBAN SOUND DETECTION PROJECT")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("Librosa:", librosa.__version__)

print("CUDA Available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected Device:", device)

print("=" * 50)