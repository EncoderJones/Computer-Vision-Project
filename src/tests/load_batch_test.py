import os
import numpy as np
from PIL import Image


image_dir = "data/FER2013/train/happy"
image_names = os.listdir(image_dir)[:5]  

images = []

for image_name in image_names:
    image_path = os.path.join(image_dir, image_name)

    img = Image.open(image_path)

    # In NumPy-Array umwandeln
    img_array = np.array(img, dtype=np.float32)

    # Normalisieren auf Werte zwischen 0 und 1
    img_array = img_array / 255.0

    images.append(img_array)

images = np.array(images)

print("Anzahl Bilder:", len(images))
print("Shape des Arrays:", images.shape)
print("Min Pixelwert:", images.min())
print("Max Pixelwert:", images.max())