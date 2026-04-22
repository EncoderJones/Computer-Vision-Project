import os
import torch

print("PyTorch-Version:", torch.__version__)

if torch.cuda.is_available():
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    print(f"Gerät erkannt: NVIDIA GPU ({device_name})")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Gerät erkannt: Apple Silicon GPU (MPS)")
else:
    device = torch.device("cpu")
    print("Gerät erkannt: CPU (Keine GPU verfügbar)")

data_dir = "data/FER2013"
train_dir = os.path.join(data_dir, "train")
test_dir = os.path.join(data_dir, "test")

print("--- Status-Check ---")
print("Genutztes Device:", device)
print("Train-Pfad vorhanden:", os.path.exists(train_dir))
print("Test-Pfad vorhanden:", os.path.exists(test_dir))