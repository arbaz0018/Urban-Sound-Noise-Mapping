import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Dataset location
AUDIO_PATH = "datasets/ESC-50-master/audio"

# Select a sample audio file
filename = "1-100032-A-0.wav"

file_path = os.path.join(AUDIO_PATH, filename)

# Load audio
audio, sr = librosa.load(file_path, sr=22050)

print("AUDIO INFORMATION")
print("---------------------------")
print("Filename:", filename)
print("Sample Rate:", sr)
print("Duration:", len(audio) / sr)
print("Audio Shape:", audio.shape)

# Create Mel Spectrogram
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_mels=128
)

mel_db = librosa.power_to_db(mel, ref=np.max)

# Plot waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(audio, sr=sr)

plt.title("Audio Waveform - Dog Bark")
plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.savefig("experiments/audio_waveform.png")
plt.show()

# Plot Mel Spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mel_db,
    sr=sr,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(format="%+2.0f dB")

plt.title("Mel Spectrogram - Dog Bark")

plt.tight_layout()
plt.savefig("experiments/mel_spectrogram.png")
plt.show()

print("\nVisualizations saved successfully!")