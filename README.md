# CNN Facial Expression Recognition

A complete facial-expression recognition project using a custom CNN, TensorFlow/Keras, OpenCV and Streamlit.

## Dataset format

This version is specifically designed for a FER-2013 download that contains separate `train` and `test` folders.

Expected structure:

```text
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
│
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

The folder names become the class labels automatically.

## 1. Install

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Put the dataset in the project

Copy your existing `train` and `test` folders into:

```text
dataset/
```

Do NOT rename the emotion folders.

## 3. Train the CNN

```bash
python train_model.py
```

The script includes:

- Data augmentation
- 15% validation split from the training folder
- Class weighting for imbalance
- Batch normalization
- Dropout
- Four convolutional blocks
- Early stopping
- Learning-rate reduction
- Best-model checkpointing
- Classification report
- Confusion matrix
- Accuracy graph
- Loss graph

The trained model is saved to:

```text
models/emotion_model.keras
```

Class names are saved to:

```text
models/class_names.json
```

## 4. Real-time webcam

```bash
python webcam_emotion.py
```

Press `Q` to quit.

The webcam application includes:

- Real-time face detection
- Face crop margin
- Histogram equalization
- CNN prediction
- Confidence percentage
- Probability bars
- FPS counter
- Multiple-face support

## 5. Streamlit

```bash
streamlit run app.py
```

The Streamlit app supports image uploads and webcam snapshots.

For continuous real-time webcam inference, use `webcam_emotion.py`, because it uses OpenCV's continuous camera loop.

## 6. GitHub

Do not upload the dataset or trained model if they are large.

Recommended `.gitignore`:

```text
dataset/*
models/*.keras
```

Keep an empty-folder placeholder such as:

```text
dataset/README.txt
```

and explain in your README where the dataset should be placed.

## Important limitation

This system classifies visible facial-expression patterns. It should not be presented as a reliable detector of a person's actual internal emotional state, personality, intent, or mental health.
