import requests
import zipfile
import io
import os

url = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"

os.makedirs("datasets", exist_ok=True)

print("Downloading ESC-50...")

response = requests.get(url, timeout=300)
response.raise_for_status()

print("Extracting dataset...")

with zipfile.ZipFile(io.BytesIO(response.content)) as z:
    z.extractall("datasets")

print("ESC-50 downloaded successfully!")