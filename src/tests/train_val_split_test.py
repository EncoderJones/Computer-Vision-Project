import os
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader

data_dir = "data/FER2013"
train_dir = os.path.join(data_dir, "train")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

full_train_dataset = datasets.ImageFolder(train_dir, transform=transform)

# 80 % Training / 20 % Validation
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size]
)

# DataLoader erstellen
# Training: shuffle = True (Daten mischen)
# Validation: shuffle = False (nur prüfen)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print("Gesamt im train-Ordner:", len(full_train_dataset))
print("Train-Split:", len(train_dataset))
print("Validation-Split:", len(val_dataset))

img, label = full_train_dataset[0]
print("Bild-Shape:", img.shape)
print("Min Pixelwert:", img.min().item())
print("Max Pixelwert:", img.max().item())

images, labels = next(iter(train_loader))
print("Batch-Bild-Shape:", images.shape)
print("Batch-Label-Shape:", labels.shape)