import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import random_split, DataLoader
import json

torch.manual_seed(42)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Genutztes Gerät:", device)

data_dir = "data/FER2013"
train_dir = os.path.join(data_dir, "train")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

full_train_dataset = datasets.ImageFolder(train_dir, transform=transform)

train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

generator = torch.Generator().manual_seed(42)

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size],
    generator=generator
)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# alles einfrieren
for param in model.parameters():
    param.requires_grad = False

# Letzte ResNet-Blockgruppe freigeben
for param in model.layer4.parameters():
    param.requires_grad = True

# Letzte Schicht ersetzen
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 7)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

num_epochs = 10
best_val_loss = float("inf")

# Verlauf speichern
train_losses = []
val_losses = []
val_accuracies = []

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    # Werte speichern
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_accuracy)

    print(f"Epoche [{epoch+1}/{num_epochs}]")
    print(f"Train Loss: {avg_train_loss:.4f}")
    print(f"Val Loss: {avg_val_loss:.4f}")
    print(f"Val Accuracy: {val_accuracy:.2f}%")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "best_emotion_transfer_finetune_resnet.pth")
        print("Bestes Fine-Tuning-Modell gespeichert.")

    print("-" * 30)

print("Training abgeschlossen.")
print("Bestes gespeichertes Modell: best_emotion_transfer_finetune_resnet.pth")

os.makedirs("outputs/metrics", exist_ok=True)

history = {
    "train_loss": train_losses,
    "val_loss": val_losses,
    "val_accuracy": val_accuracies
}

with open("outputs/metrics/history_resnet.json", "w") as f:
    json.dump(history, f, indent=2)

print("Trainingsverlauf gespeichert: outputs/metrics/history_resnet.json")