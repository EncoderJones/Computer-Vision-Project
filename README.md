# Emotion Recognition with Deep Learning

Dieses Projekt befasst sich mit der automatischen Erkennung menschlicher Emotionen in Bildern mithilfe von Deep Learning.  
Verglichen werden ein selbst entwickeltes Convolutional Neural Network (CNN) sowie ein Transfer-Learning-Ansatz basierend auf ResNet18.

---

## Ziel des Projekts

Ziel war die Entwicklung und Evaluation eines Systems, das Emotionen aus Gesichtsbildern klassifiziert und in eine praktische Anwendung integriert werden kann.

---

## Verwendete Methoden

- Eigenes CNN-Modell  
- Transfer Learning mit ResNet18  
- Fine-Tuning vortrainierter Modelle  
- Datenaugmentation  
- Class Weights zur Behandlung von Klassenungleichgewicht  

---

## Projektstruktur

```
src/
├── app/              # Streamlit Webanwendung
├── data/             # Datenverarbeitung & Labels
├── training/         # Trainingsskripte
├── visualization/    # Diagramme & Auswertung
├── tests/            # Testskripte

models/               # Trainierte Modelle (.pth)

outputs/
├── figures/          # erzeugte Diagramme
└── metrics/          # Trainingsverläufe (JSON)
```

---

## Nutzung

### 🔧 Training

```bash
python src/training/train_cnn.py
python src/training/train_transfer_finetune_resnet.py
```

---

### 📊 Ergebnisse visualisieren

```bash
python src/visualization/plot_results.py
```

Erzeugt u. a.:

- Trainingsverlauf  
- Validierungsgenauigkeit  
- Modellvergleich  

---

### 🌐 Webanwendung starten

```bash
streamlit run src/app/app.py
```

Funktionen:

- Bild hochladen  
- Gesichtserkennung (OpenCV)  
- Emotionserkennung pro Gesicht  
- Anzeige von Wahrscheinlichkeiten  

---

## Datensatz

Verwendet wurde der **FER-2013 Datensatz**.

⚠️ Hinweis:  
Der Datensatz ist **nicht im Repository enthalten** und muss separat heruntergeladen werden.

---

## Ergebnisse

- Bestes Modell: **ResNet18 mit Fine-Tuning**  
- Genauigkeit: ~58 %  
- Datenaugmentation verbessert die Generalisierung  
- Overfitting tritt bei längeren Trainingsläufen auf  
- Ähnliche Emotionen (z. B. *fear*, *sad*, *neutral*) werden häufig verwechselt  

---

## Technologien

- Python  
- PyTorch  
- torchvision  
- OpenCV  
- Streamlit  
- Matplotlib  

---

## Hinweis

Die Modelle (`.pth`) sind im Repository enthalten.  
Je nach Umgebung kann es notwendig sein, Pfade im Code anzupassen.

---

## Autor

Jonas Weidner   