import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ===============================
# 🌿 Plant Disease Detection App
# ===============================

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌱", layout="wide")

# 🎨 Custom CSS for Styling with a Darker Palette
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
        
        body {
            font-family: 'Poppins', sans-serif;
        }
        
        .stApp {
            background: #2a3d2e; /* Deep green-black background */
            color: #d1e2d4; /* Light text color for contrast */
        }

        .title {
            text-align: center;
            font-size: 48px;
            font-weight: 700;
            color: #79a174; /* A vibrant green for the main title */
            text-shadow: 2px 2px 6px rgba(0,0,0,0.4);
            margin-bottom: 5px;
            animation: fadeInDown 1s ease-in-out;
        }

        .subtitle {
            text-align: center;
            font-size: 20px;
            color: #a5d6a7; /* Lighter green for the subtitle */
            margin-bottom: 30px;
            animation: fadeInUp 1s ease-in-out;
        }

        .result-card {
            background: #3a4f3e; /* Darker background for the card */
            padding: 25px;
            border-radius: 20px;
            box-shadow: 0px 8px 25px rgba(0,0,0,0.3);
            text-align: center;
            border: 2px solid #5a7d60;
            animation: pulse 2s infinite ease-in-out, fadeIn 1.5s ease-in-out;
        }

        @keyframes fadeInDown {
            from { opacity: 0; transform: translateY(-20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.02); }
            100% { transform: scale(1); }
        }
        
        .result-title {
            font-size: 28px;
            font-weight: 600;
            color: #b7e0ba; /* A very light green for the result text */
        }
        
        .stProgress > div > div > div > div {
            background-color: #79a174; /* A deep, visible green for the progress bar */
        }
        
        /* Change the color of the file uploader label */
        .st-emotion-cache-1c7er83 p {
            color: #d1e2d4;
        }

        .footer {
            text-align: center;
            margin-top: 40px;
            font-size: 14px;
            color: #a5d6a7;
            animation: fadeIn 2s;
        }
    </style>
""", unsafe_allow_html=True)

# ===============================
# Load Model and Classes
# ===============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_detection_final.h5")

@st.cache_resource
def load_class_names():
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    if isinstance(class_names, dict):
        class_names = list(class_names.values())
    return class_names

try:
    model = load_model()
    class_names = load_class_names()
except Exception as e:
    st.error(f"Failed to load model or class names. Please ensure the files exist. Error: {e}")
    st.stop()

# ===============================
# Sidebar Info
# ===============================
with st.sidebar:
    st.title("📘 About the App")
    st.info(
        "This AI-powered app helps detect **plant leaf diseases** 🌱.\n\n"
        "👉 Upload a clear image of a leaf.\n"
        "👉 The model will analyze and predict the disease.\n"
        "👉 Built with **TensorFlow** & **Streamlit**."
    )
    st.markdown("---")
    st.markdown("**👨‍💻 Developer:** Shaik Ahamed and Loudu Praneeth")

# ===============================
# Main Content
# ===============================
st.markdown("<div class='title'>🌱 Plant Disease Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload a leaf image and let AI predict the disease</div>", unsafe_allow_html=True)

# Use columns for a more balanced layout
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    uploaded_file = st.file_uploader("📤 Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Use columns to display image and results side-by-side
    image_col, result_col = st.columns(2)

    with image_col:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="🖼️ Uploaded Leaf", use_column_width=True)

    with result_col:
        # Preprocess
        img = image.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction
        with st.spinner("🔍 Analyzing... Please wait..."):
            predictions = model.predict(img_array)
            confidence = np.max(predictions) * 100
            predicted_class = class_names[np.argmax(predictions)]
        
        # Result Card with Animation
        st.markdown("<div class='result-card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='result-title'>🌿 Predicted Disease: {predicted_class}</div>", unsafe_allow_html=True)
        st.write("") # Add a bit of space
        st.progress(int(confidence))  # confidence bar
        st.write(f"✅ Confidence: **{confidence:.2f}%**")
        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.warning("⚠️ Please upload a leaf image to start detection.")

# ===============================
# Footer
# ===============================
st.markdown("---")
st.markdown("<div class='footer'>Built with ❤️ using Streamlit & TensorFlow</div>", unsafe_allow_html=True)