import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Hand Gesture Pattern Classification",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("sign_language_cnn.h5")

model = load_model()

label_map = {
    0: "Gesture Pattern A",
    1: "Gesture Pattern B",
    2: "Gesture Pattern C",
    3: "Gesture Pattern D",
    4: "Gesture Pattern E",
    5: "Gesture Pattern F",
    6: "Gesture Pattern G",
    7: "Gesture Pattern H",
    8: "Gesture Pattern I",
    9: "Gesture Pattern J",
}

CONFIDENCE_THRESHOLD = 0.5

st.title("🤟 Hand Gesture Pattern Classification")

st.info(
    "This system classifies hand gesture patterns based on visual similarity "
    "learned from the training dataset. The output represents a gesture pattern, "
    "not a universal sign language interpretation."
)

st.write("Upload an image or capture a hand gesture using the camera.")

camera_img = st.camera_input("Capture hand gesture")

uploaded_file = st.file_uploader(
    "Or upload an image",
    type=["jpg", "jpeg", "png"]
)

image = None
img = None

if camera_img:
    image = Image.open(camera_img).convert("RGB")
elif uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

if image is not None:
    image = image.resize((100, 100))
    st.image(image, caption="Input Image", width=250)

    img = np.array(image) / 255.0
    img = img.reshape(1, 100, 100, 3)

if st.button("🔍 Predict Gesture Pattern"):
    if img is None:
        st.warning("Please upload an image or capture a gesture first.")
    else:
        with st.spinner("Analyzing gesture pattern..."):
            pred = model.predict(img)[0]

        confidence = float(np.max(pred))
        class_id = int(np.argmax(pred))

        st.subheader("Prediction Confidence")
        st.progress(min(confidence, 1.0))
        st.write(f"Confidence Score: **{confidence*100:.1f}%**")

        if confidence >= 0.8:
            st.success("High confidence prediction")
        elif confidence >= 0.5:
            st.info("Medium confidence prediction")
        else:
            st.warning("Low confidence prediction")

        if confidence < CONFIDENCE_THRESHOLD:
            st.warning("Gesture pattern not recognized")
        else:
            st.success(f"Detected: **{label_map[class_id]}**")

        st.subheader("Top-3 Gesture Patterns")

        top3_idx = np.argsort(pred)[-3:][::-1]

        for rank, idx in enumerate(top3_idx, start=1):
            st.write(
                f"{rank}. **{label_map[idx]}** — {pred[idx]*100:.1f}%"
            )

st.caption(
    "Learning-based prototype. Predictions depend on dataset similarity "
    "and input conditions."
)
