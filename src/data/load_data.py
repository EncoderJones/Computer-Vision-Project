import os

data_dir = "data/FER2013"

train_dir = os.path.join(data_dir, "train")
test_dir = os.path.join(data_dir, "test")

print("Train exists:", os.path.exists(train_dir))
print("Test exists:", os.path.exists(test_dir))

classes = os.listdir(train_dir)
print("Klassen:", classes)