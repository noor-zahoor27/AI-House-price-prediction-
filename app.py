import streamlit as st
import joblib
import numpy as np

# -------------------------
# Page Configuration
# -------------------------

st.set_page_config(
    page_title="AI House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# -------------------------
# Load CSS
# -------------------------

with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# -------------------------
# Load Model
# -------------------------

model = joblib.load("house_price_model.pkl")

# -------------------------
# Sidebar
# -------------------------

st.sidebar.title("🏠 AI House Price Predictor")

st.sidebar.info(
    """
This project predicts house prices using
a Linear Regression Machine Learning Model.
"""
)

st.sidebar.success("Model Accuracy: 91.8%")
st.image("assets/logo.jpg", width=120)

# -------------------------
# Main Title
# -------------------------

st.title("🏠 AI House Price Prediction")

st.write(
    "Enter the house details below and click **Predict House Price**."
)
st.image("assets/house.jpg", width=250)
# -------------------------
# Two Columns
# -------------------------

col1, col2 = st.columns(2)

with col1:

    income = st.number_input(
        "Average Area Income",
        value=60000.0
    )

    age = st.number_input(
        "Average Area House Age",
        value=5.0
    )

    rooms = st.number_input(
        "Average Area Number of Rooms",
        value=6.0
    )

with col2:

    bedrooms = st.number_input(
        "Average Area Number of Bedrooms",
        value=3.0
    )

    population = st.number_input(
        "Area Population",
        value=30000.0
    )


    # -------------------------
# Prediction
# -------------------------

if st.button("Predict House Price"):

    data = np.array([[income, age, rooms, bedrooms, population]])

    prediction = model.predict(data)

    st.success(
        f"🏡 Estimated House Price: ${prediction[0]:,.2f}"
    )

    # Metric Card
    st.metric(
        label="Estimated House Price",
        value=f"${prediction[0]:,.2f}"
    )

    # Input Summary
    st.subheader("📋 Input Summary")

    st.write(f"💰 Income : {income}")
    st.write(f"🏠 House Age : {age}")
    st.write(f"🛏 Rooms : {rooms}")
    st.write(f"🛌 Bedrooms : {bedrooms}")
    st.write(f"👥 Population : {population}")

# -------------------------
# About
# -------------------------

st.markdown("---")

st.subheader("📘 About this Project")

st.write("""
This project uses **Linear Regression** to predict house prices.

**Features Used**
- Average Area Income
- House Age
- Number of Rooms
- Number of Bedrooms
- Area Population

**Algorithm**
- Linear Regression

**Model Accuracy**
- R² Score = 91.8%
""")

st.markdown("---")

st.caption("Developed by Noor ul Ain ❤️")