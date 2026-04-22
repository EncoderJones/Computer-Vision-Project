import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


os.makedirs("outputs/figures", exist_ok=True)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Genutztes Gerät:", device)


data_dir = "data/FER2013"
test_dir = os.path.join(data_dir, "test")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(test_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

class_names = test_dataset.classes
print("Klassen:", class_names)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 7)

model.load_state_dict(torch.load(
    "best_emotion_transfer_finetune_resnet_augmentation.pth",
    map_location=device
))

model = model.to(device)
model.eval()

all_preds = []
all_labels = []

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"\nTest Accuracy: {accuracy:.2f}%")

cm = confusion_matrix(all_labels, all_preds)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(10, 8))
ax = sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    square=True,
    cbar=True,
    annot_kws={"size": 11}
)

plt.xlabel("Vorhergesagte Klasse", fontsize=13)
plt.ylabel("Tatsächliche Klasse", fontsize=13)
plt.title("Konfusionsmatrix des feinabgestimmten ResNet18-Modells", fontsize=15, pad=15)

plt.xticks(rotation=45, ha="right", fontsize=11)
plt.yticks(rotation=0, fontsize=11)

plt.tight_layout()

plt.savefig(
    "outputs/figures/confusion_matrix.png",
    dpi=400,
    bbox_inches="tight"
)

plt.show()