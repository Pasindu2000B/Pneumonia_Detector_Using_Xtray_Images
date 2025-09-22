import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

# Load model
model = load_model("pneumonia_model.keras")

# Page configuration
st.set_page_config(page_title="Pneumonia Detection", layout="centered")

# Sidebar
st.sidebar.title("About")
st.sidebar.info(
    """
    This app predicts **Pneumonia** from chest X-ray images.
    - Upload a grayscale X-ray image.
    - The model will predict if the lungs are Normal or show Pneumonia.
    """
)

# Main title
st.title("🫁 Pneumonia Detection from X-ray")

# File uploader
uploaded_file = st.file_uploader("Upload an X-ray image (PNG/JPG/JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Preprocess image
    img = load_img(uploaded_file, color_mode='grayscale', target_size=(224, 224))
    image_array = img_to_array(img).astype('float32')  # 0-255
    image_array = tf.expand_dims(image_array, axis=0)  # shape: (1,224,224,1)

    # Display image
    st.image(img, caption="Uploaded X-ray", use_container_width=True)

    # Prediction
    prediction = model.predict(image_array)[0][0]

    # Threshold
    threshold = 0.5
    pneumonia_conf = prediction
    normal_conf = 1 - prediction

    # Display results with columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Pneumonia")
        st.progress(min(pneumonia_conf, 1.0))
        st.write(f"Confidence: {pneumonia_conf:.2f}")

    with col2:
        st.subheader("Normal")
        st.progress(min(normal_conf, 1.0))
        st.write(f"Confidence: {normal_conf:.2f}")

    # Display final diagnosis
    if prediction > threshold:
        st.error(f"❌ Pneumonia detected!")
    else:
        st.success(f"✅ Normal lung!")

    # Debug: raw sigmoid output
    st.info(f"Raw model output (sigmoid value): {prediction:.4f}")
