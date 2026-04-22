import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

layers = [
    "Input\n1×48×48",
    "Block 1\nConv2D: 32 Filter, 3×3\nReLU\nMaxPool: 2×2\nOutput: 32×24×24",
    "Block 2\nConv2D: 64 Filter, 3×3\nReLU\nMaxPool: 2×2\nOutput: 64×12×12",
    "Block 3\nConv2D: 128 Filter, 3×3\nReLU\nMaxPool: 2×2\nOutput: 128×6×6",
    "Flatten\n128×6×6 = 4608",
    "Fully Connected\nLinear: 4608 → 128\nReLU\nDropout: p = 0.5",
    "Output Layer\nLinear: 128 → 7"
]

fig, ax = plt.subplots(figsize=(16, 4.8))
ax.set_xlim(0, len(layers) * 2.3)
ax.set_ylim(0, 2.5)
ax.axis("off")

box_width = 1.9
box_height = 1.2
y = 0.65

for i, layer in enumerate(layers):
    x = i * 2.15

    rect = Rectangle(
        (x, y),
        box_width,
        box_height,
        fill=False,
        linewidth=1.5
    )
    ax.add_patch(rect)

    ax.text(
        x + box_width / 2,
        y + box_height / 2,
        layer,
        ha="center",
        va="center",
        fontsize=10
    )

    if i < len(layers) - 1:
        ax.annotate(
            "",
            xy=(x + box_width + 0.18, y + box_height / 2),
            xytext=(x + box_width, y + box_height / 2),
            arrowprops=dict(arrowstyle="->", linewidth=1.5)
        )

plt.title("Architektur des selbst entwickelten CNN-Modells", fontsize=14, pad=15)
plt.tight_layout()
plt.savefig("cnn_architektur.png", dpi=400, bbox_inches="tight")
plt.show()