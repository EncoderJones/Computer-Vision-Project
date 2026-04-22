import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms, models


if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 7)

model.load_state_dict(torch.load(
    "best_emotion_transfer_finetune_resnet_augmentation.pth",
    map_location=device
))

model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# OpenCV Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def predict_emotion(pil_image):
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()

    hard_label = class_names[predicted_idx]
    soft_scores = {
        class_names[i]: float(probabilities[i].item() * 100)
        for i in range(len(class_names))
    }

    return hard_label, soft_scores

st.title("Emotionserkennung")

uploaded_file = st.file_uploader("Bild hochladen", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)

    st.image(image, caption="Hochgeladenes Bild", width="stretch")

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    height, width = gray.shape

    if len(faces) > 0:
        results = []

        for idx, (x, y, w, h) in enumerate(faces, start=1):
            face = img_np[y:y+h, x:x+w]
            face_pil = Image.fromarray(face)

            hard_label, soft_scores = predict_emotion(face_pil)

            results.append({
                "face_id": idx,
                "hard_label": hard_label,
                "soft_scores": soft_scores
            })

            cv2.rectangle(img_np, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img_np,
                hard_label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        st.image(img_np, caption="Ergebnis", width="stretch")

        st.subheader("Erkannte Emotionen")
        for result in results:
            st.write(f"**Gesicht {result['face_id']}**")
            st.write(f"Harte Klassifikation: **{result['hard_label']}**")

            st.write("Weiche Klassifikation / Konfidenzwerte:")
            sorted_scores = sorted(
                result["soft_scores"].items(),
                key=lambda x: x[1],
                reverse=True
            )
            for emotion, score in sorted_scores:
                st.write(f"- {emotion}: {score:.2f} %")

            st.write("---")

    elif width <= 64 and height <= 64:
        full_image_pil = Image.fromarray(img_np)
        hard_label, soft_scores = predict_emotion(full_image_pil)

        st.image(img_np, caption="Ergebnis", width="stretch")
        st.write("Kein Gesicht mit OpenCV erkannt – kleines FER-ähnliches Bild wurde direkt klassifiziert.")
        st.write(f"Harte Klassifikation: **{hard_label}**")

        st.write("Weiche Klassifikation / Konfidenzwerte:")
        sorted_scores = sorted(soft_scores.items(), key=lambda x: x[1], reverse=True)
        for emotion, score in sorted_scores:
            st.write(f"- {emotion}: {score:.2f} %")

    else:
        st.warning("Kein Gesicht erkannt. Bitte ein Bild mit einer gut sichtbaren Person hochladen.")