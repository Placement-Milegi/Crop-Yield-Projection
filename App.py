import streamlit as st
import pickle
import numpy as np

# Load model and scaler
with open("models/best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Crop Yield Prediction", layout="centered")

st.title("🌾 Smart Agriculture Prediction System")
st.write("Enter soil, weather, and farming details to get prediction")

# ---------------- INPUTS ---------------- #

N = st.number_input("Nitrogen (N)", 0.0)
P = st.number_input("Phosphorus (P)", 0.0)
K = st.number_input("Potassium (K)", 0.0)

Soil_pH = st.number_input("Soil pH", 0.0)
Soil_Moisture = st.number_input("Soil Moisture (%)", 0.0)
Soil_Type = st.number_input("Soil Type (encoded)", 0)

Organic_Carbon = st.number_input("Organic Carbon", 0.0)

Temperature = st.number_input("Temperature (°C)", 0.0)
Humidity = st.number_input("Humidity (%)", 0.0)
Rainfall = st.number_input("Rainfall (mm)", 0.0)
Sunlight_Hours = st.number_input("Sunlight Hours", 0.0)
Wind_Speed = st.number_input("Wind Speed (km/h)", 0.0)

Region = st.number_input("Region (encoded)", 0)
Altitude = st.number_input("Altitude (m)", 0.0)
Season = st.number_input("Season (encoded)", 0)
Crop_Type = st.number_input("Crop Type (encoded)", 0)
Irrigation_Type = st.number_input("Irrigation Type (encoded)", 0)
Fertilizer_Used = st.number_input("Fertilizer Used (encoded)", 0)
Pesticide_Used = st.number_input("Pesticide Used (encoded)", 0)

# ---------------- PREDICTION ---------------- #

if st.button("🔮 Predict"):
    X = np.array([[ 
        N, P, K, Soil_pH, Soil_Moisture, Soil_Type, Organic_Carbon,
        Temperature, Humidity, Rainfall, Sunlight_Hours, Wind_Speed,
        Region, Altitude, Season, Crop_Type, Irrigation_Type,
        Fertilizer_Used, Pesticide_Used
    ]])

    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)

    st.success(f"✅ Predicted Output: {prediction[0]:.2f}")
