import os
import json
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))      
PROJECT_ROOT = os.path.dirname(BASE_DIR)                  

print("BASE_DIR:", BASE_DIR)
print("PROJECT_ROOT:", PROJECT_ROOT)


os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "figures"), exist_ok=True)


with open(os.path.join(PROJECT_ROOT, "outputs", "metrics", "history_cnn.json"), "r") as f:
    cnn = json.load(f)

with open(os.path.join(PROJECT_ROOT, "outputs", "metrics", "history_resnet.json"), "r") as f:
    resnet = json.load(f)

epochs_cnn = range(1, len(cnn["train_loss"]) + 1)
epochs_resnet = range(1, len(resnet["train_loss"]) + 1)


plt.figure(figsize=(10, 6))

plt.plot(epochs_cnn, cnn["train_loss"], linestyle="--", linewidth=2, label="CNN Train Loss")
plt.plot(epochs_cnn, cnn["val_loss"], linewidth=2, label="CNN Validation Loss")

plt.plot(epochs_resnet, resnet["train_loss"], linestyle="--", linewidth=2, label="ResNet Train Loss")
plt.plot(epochs_resnet, resnet["val_loss"], linewidth=2, label="ResNet Validation Loss")

plt.xlabel("Epoche")
plt.ylabel("Loss")
plt.title("Trainings- und Validierungsverlust beider Modelle")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "figures", "trainingsverlauf_gesamt.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


plt.figure(figsize=(8, 5))

plt.plot(epochs_cnn, cnn["val_accuracy"], linewidth=2, label="Eigenes CNN")
plt.plot(epochs_resnet, resnet["val_accuracy"], linewidth=2, label="ResNet18 Fine-Tuning")

plt.xlabel("Epoche")
plt.ylabel("Validierungsgenauigkeit (%)")
plt.title("Vergleich der Validierungsgenauigkeit")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "figures", "vergleich_accuracy.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()