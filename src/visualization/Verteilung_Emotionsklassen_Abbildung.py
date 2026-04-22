import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("outputs/figures", exist_ok=True)

categories = np.array(["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"])

train_counts = np.array([3995, 436, 4097, 7215, 4965, 4830, 3171])
test_counts = np.array([958, 111, 1024, 1774, 1233, 1247, 831])

total_counts = train_counts + test_counts

sorted_idx = np.argsort(-total_counts)

categories = categories[sorted_idx]
train_counts = train_counts[sorted_idx]
test_counts = test_counts[sorted_idx]
total_counts = total_counts[sorted_idx]

x = np.arange(len(categories))

fig, ax = plt.subplots(figsize=(13, 8))

bars_train = ax.bar(x, train_counts, label="Train (80%)", width=0.8)
bars_test = ax.bar(x, test_counts, bottom=train_counts, label="Test (20%)", width=0.8)

ax.set_title("Verteilung der Emotionsklassen im FER-2013-Datensatz", fontsize=16, pad=15)
ax.set_xlabel("Emotion", fontsize=13)
ax.set_ylabel("Anzahl der Bilder", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=12)
ax.tick_params(axis="y", labelsize=12)

ax.legend(fontsize=12)

for i, total in enumerate(total_counts):
    ax.text(
        x[i],
        total + 120,
        f"{total}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

ax.set_ylim(0, max(total_counts) + 600)

plt.tight_layout()

plt.savefig(
    "outputs/figures/class_distribution_stacked_sorted.png",
    dpi=400,
    bbox_inches="tight"
)

plt.show()