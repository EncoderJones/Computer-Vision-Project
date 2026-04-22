import os
from PIL import Image
import matplotlib.pyplot as plt

image_path = "data/FER2013/train/happy"

first_image = os.listdir(image_path)[0]
image_file = os.path.join(image_path, first_image)

img = Image.open(image_file)

plt.imshow(img, cmap="gray")
plt.title("Beispielbild - happy")
plt.axis("off")
plt.show()