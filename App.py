import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Smart Agriculture AI",
    page_icon="🌾",
    layout="centered"
)

# ---------------- DARK UI CSS ---------------- #
st.markdown("""
<style>
body {
    background-color: #0f172a;
}
.main {
    background-color: #0f172a;
}
h1, h3, label, p {
    color: #e5e7eb !important;
}
.card {
    background-color: #111827;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.6);
}
.stNumberInput input, .stSelectbox select {
    background-color: #020617 !important;
    color: white !important;
    border-radius: 8px;
}
.stButton>button {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    color: black;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #16a34a, #15803d);
}
.footer {
    text-align: center;
    color: #9ca3af;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ---------------- #
with open("models/best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ---------------- HEADER ---------------- #
st.markdown("<h1 style='text-align:center;'>🌾 Smart Agriculture Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>AI-powered crop yield prediction</p>", unsafe_allow_html=True)

# ---------------- INPUT CARD ---------------- #
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<h3>📊 Input Parameters</h3>", unsafe_allow_html=True)

# ---- GRID (ALL IN ONE PLACE) ---- #
col1, col2, col3, col4 = st.columns(4)

with col1:
    N = st.number_input("Nitrogen", 0.0)
    Soil_pH = st.number_input("Soil pH", 0.0)
    Temperature = st.number_input("Temp (°C)", 0.0)
    Region = st.selectbox("Region", ["North", "South", "East", "West"])

with col2:
    P = st.number_input("Phosphorus", 0.0)
    Soil_Moisture = st.number_input("Moisture (%)", 0.0)
    Humidity = st.number_input("Humidity (%)", 0.0)
    Season = st.selectbox("Season", ["Kharif", "Rabi", "Zaid"])

with col3:
    K = st.number_input("Potassium", 0.0)
    Organic_Carbon = st.number_input("Org Carbon", 0.0)
    Rainfall = st.number_input("Rainfall (mm)", 0.0)
    Crop_Type = st.selectbox("Crop", ["Rice", "Wheat", "Maize", "Sugarcane"])

with col4:
    Soil_Type = st.selectbox("Soil Type", ["Sandy", "Loamy", "Clay", "Black", "Red"])
    Sunlight_Hours = st.number_input("Sunlight (hrs)", 0.0)
    Wind_Speed = st.number_input("Wind (km/h)", 0.0)
    Irrigation_Type = st.selectbox("Irrigation", ["Rainfed", "Drip", "Canal", "Sprinkler"])

Altitude = st.number_input("Altitude (m)", 0.0)

col5, col6 = st.columns(2)
with col5:
    Fertilizer_Used = st.selectbox("Fertilizer Used", ["No", "Yes"])
with col6:
    Pesticide_Used = st.selectbox("Pesticide Used", ["No", "Yes"])

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ENCODING ---------------- #
soil_map = {"Sandy": 0, "Loamy": 1, "Clay": 2, "Black": 3, "Red": 4}
region_map = {"North": 0, "South": 1, "East": 2, "West": 3}
season_map = {"Kharif": 0, "Rabi": 1, "Zaid": 2}
crop_map = {"Rice": 0, "Wheat": 1, "Maize": 2, "Sugarcane": 3}
irrigation_map = {"Rainfed": 0, "Drip": 1, "Canal": 2, "Sprinkler": 3}
yesno_map = {"No": 0, "Yes": 1}

# ---------------- PREDICTION ---------------- #
if st.button("🔮 Predict Crop Yield", use_container_width=True):
    X = np.array([[
        N, P, K,
        Soil_pH, Soil_Moisture, soil_map[Soil_Type], Organic_Carbon,
        Temperature, Humidity, Rainfall, Sunlight_Hours, Wind_Speed,
        region_map[Region], Altitude, season_map[Season],
        crop_map[Crop_Type], irrigation_map[Irrigation_Type],
        yesno_map[Fertilizer_Used], yesno_map[Pesticide_Used]
    ]])

    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)

    st.success(f"🌾 Predicted Yield: **{prediction[0]:.2f} units**")

# ---------------- FOOTER ---------------- #
st.markdown("""
<div class="footer">
Built with Machine Learning & Streamlit • By Sarthak
</div>
""", unsafe_allow_html=True)
