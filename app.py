import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2

# Load the trained Keras model
model = tf.keras.models.load_model("brain_tumor.h5")

# Update: Based on your feedback, model predicts:
# 0 -> Tumor, 1 -> No Tumor
class_names = ['Tumor', 'No Tumor']

# Streamlit UI setup
st.set_page_config(page_title="Brain Tumor Prediction", layout="centered")
st.title("🧠 Brain Tumor Detection")
st.write("Upload a brain MRI image to predict whether it contains a tumor.")

# Upload image file
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load and display the image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI", use_container_width=True)

    # Resize image to match model input: 64x64 and normalize
    img_resized = image.resize((64, 64))
    img_array = np.array(img_resized)
    img_normalized = img_array / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)  # Shape: (1, 64, 64, 3)

    # Predict when button clicked
    if st.button("Predict"):
        prediction = model.predict(img_input)
        confidence_score = prediction[0][0]

        # If confidence > 0.5 → class 1 (No Tumor)
        if confidence_score > 0.5:
            pred_label = class_names[1]  # 'No Tumor'
            confidence = confidence_score
        else:
            pred_label = class_names[0]  # 'Tumor'
            confidence = 1 - confidence_score

        # Display result
        st.success(f"Prediction: **{pred_label}**")
        st.info(f"Confidence: **{confidence * 100:.2f}%**")
