import os
import numpy as np
from PIL import Image


image_path = "data/FER2013/train/happy"

first_image = os.listdir(image_path)[0]
image_file = os.path.join(image_path, first_image)

img = Image.open(image_file)


img_array = np.array(img)


img_normalized = img_array / 255.0


print("TEST – Pixelwerte vor Normalisierung:")
print("Min:", img_array.min(), "Max:", img_array.max())

print("\nTEST – Pixelwerte nach Normalisierung:")
print("Min:", img_normalized.min(), "Max:", img_normalized.max())