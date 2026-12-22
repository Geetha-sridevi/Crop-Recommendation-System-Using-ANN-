
import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Crop Recommendation AI",
    page_icon="🌱",
    layout="wide"
)

# ==========================================
# LOAD MODEL AND PREPROCESSING FILES
# ==========================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "crop_recommendation_ann.keras"
    )

    scaler = joblib.load(
        "crop_scaler.pkl"
    )

    label_encoder = joblib.load(
        "crop_label_encoder.pkl"
    )

    return model, scaler, label_encoder


model, scaler, label_encoder = load_model()

# ==========================================
# APP TITLE
# ==========================================

st.title("🌱 Crop Recommendation System")

st.subheader(
    "Artificial Neural Network with Optuna Optimization"
)

st.write(
    "Enter the soil nutrients and environmental "
    "conditions to get a suitable crop recommendation."
)

st.divider()

# ==========================================
# USER INPUTS
# ==========================================

st.header("Enter Agricultural Parameters")

col1, col2 = st.columns(2)

with col1:

    N = st.number_input(
        "Nitrogen (N)",
        min_value=0.0,
        max_value=300.0,
        value=50.0
    )

    P = st.number_input(
        "Phosphorus (P)",
        min_value=0.0,
        max_value=300.0,
        value=50.0
    )

    K = st.number_input(
        "Potassium (K)",
        min_value=0.0,
        max_value=300.0,
        value=50.0
    )

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=60.0,
        value=25.0
    )

with col2:

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=5000.0,
        value=100.0
    )

# ==========================================
# PREDICTION
# ==========================================

if st.button(
    "🌾 Recommend Crop",
    use_container_width=True
):

    input_data = np.array([[
        N,
        P,
        K,
        temperature,
        humidity,
        ph,
        rainfall
    ]])

    # Feature Scaling

    input_scaled = scaler.transform(
        input_data
    )

    # ANN Prediction

    prediction = model.predict(
        input_scaled,
        verbose=0
    )

    # Highest Probability Class

    predicted_class = np.argmax(
        prediction,
        axis=1
    )

    # Convert Class to Crop Name

    crop_name = label_encoder.inverse_transform(
        predicted_class
    )[0]

    # Prediction Confidence

    confidence = np.max(
        prediction
    ) * 100

    # ======================================
    # DISPLAY RESULT
    # ======================================

    st.success(
        f"Recommended Crop: {crop_name.upper()}"
    )

    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

    st.info(
        "This recommendation is based on the "
        "patterns learned from the training dataset."
    )

    st.caption(
        "This is a machine learning prediction, "
        "not a guarantee of agricultural success."
    )
