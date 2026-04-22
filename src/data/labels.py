classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Mapping erstellen (Text → Zahl)
class_to_index = {label: i for i, label in enumerate(classes)}

print("Label → Index:")
for label, index in class_to_index.items():
    print(label, "→", index)