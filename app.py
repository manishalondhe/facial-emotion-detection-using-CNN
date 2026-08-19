import os
import json
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

MODEL_PATH = "models/emotion_model.keras"
CLASS_PATH = "models/class_names.json"

st.set_page_config(
    page_title="CNN Facial Expression Recognition",
    page_icon="🙂",
    layout="wide"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_detector():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

if not os.path.exists(MODEL_PATH):
    st.error(
        "Trained model not found. "
        "Run `python train_model.py` first."
    )
    st.stop()

model = load_model()
detector = load_detector()

if os.path.exists(CLASS_PATH):
    with open(CLASS_PATH, "r") as f:
        labels = json.load(f)
else:
    labels = [
        "angry", "disgust", "fear",
        "happy", "neutral", "sad", "surprise"
    ]

st.title("🙂 CNN Facial Expression Recognition")
st.write(
    "Upload an image or capture a webcam snapshot "
    "to classify visible facial expressions."
)

source = st.radio(
    "Choose input",
    ["Upload Image", "Webcam Snapshot"],
    horizontal=True
)

def predict_frame(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2GRAY
    )

    gray = cv2.equalizeHist(gray)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(60, 60)
    )

    results = []

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (48, 48),
            interpolation=cv2.INTER_AREA
        )

        face = (
            face.astype(np.float32) /
            255.0
        )

        face = face[
            np.newaxis,
            ...,
            np.newaxis
        ]

        probs = model.predict(
            face,
            verbose=0
        )[0]

        index = int(
            np.argmax(probs)
        )

        results.append(
            (x, y, w, h, probs, index)
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        text = (
            f"{labels[index].upper()} "
            f"{probs[index] * 100:.1f}%"
        )

        cv2.putText(
            frame,
            text,
            (x, max(25, y-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    return frame, results

if source == "Upload Image":

    uploaded = st.file_uploader(
        "Upload a JPG, JPEG or PNG image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        image = Image.open(
            uploaded
        ).convert("RGB")

        frame = np.array(image)

        output, results = predict_frame(
            frame.copy()
        )

        st.image(
            output,
            caption="Prediction",
            use_container_width=True
        )

        if not results:
            st.warning("No face detected.")
        else:
            for number, result in enumerate(results, 1):

                _, _, _, _, probs, index = result

                st.subheader(
                    f"Face {number}: "
                    f"{labels[index].upper()}"
                )

                chart_data = {
                    labels[i]: float(probs[i])
                    for i in range(len(labels))
                }

                st.bar_chart(chart_data)

else:

    picture = st.camera_input(
        "Take a webcam snapshot"
    )

    if picture:

        image = Image.open(
            picture
        ).convert("RGB")

        frame = np.array(image)

        output, results = predict_frame(
            frame.copy()
        )

        st.image(
            output,
            caption="Webcam prediction",
            use_container_width=True
        )

        if not results:
            st.warning("No face detected.")
        else:
            for number, result in enumerate(results, 1):

                _, _, _, _, probs, index = result

                st.subheader(
                    f"Face {number}: "
                    f"{labels[index].upper()}"
                )

                st.bar_chart({
                    labels[i]: float(probs[i])
                    for i in range(len(labels))
                })

st.divider()

st.caption(
    "Note: facial-expression classification estimates visible "
    "expression patterns. It does not reliably determine a "
    "person's true internal emotion, mood, intent, or personality."
)
