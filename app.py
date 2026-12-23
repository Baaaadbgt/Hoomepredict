
import streamlit as st
import pandas as pd
import joblib
import json

# Load trained model and dataset
model = joblib.load("models/house_price_model.pkl")
df = pd.read_csv("dataset/cleaned_house_prices.csv")

# Page configuration
st.set_page_config(
    page_title="HomeValue - House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Application title
st.title("🏠 HomeValue - House Price Prediction")
st.subheader("House Price Prediction in Yogyakarta")

st.write(
    "Estimate the price of a house based on its "
    "location and property specifications."
)


# Dataset Overview
st.divider()
st.header("📊 Dataset Overview")

# Adjust metric font size
st.markdown("""
<style>
[data-testid="stMetricValue"] {
    font-size: 1.9rem;
    white-space: nowrap;
}
</style>
""", unsafe_allow_html=True)

# Make the median column wider
col1, col2, col3 = st.columns([1, 1.7, 1])

with col1:
    st.metric(
        "Total Properties",
        f"{len(df):,}"
    )

with col2:
    median_price = df["price"].median()
    st.metric(
        "Median House Price",
        f"Rp {median_price:,.0f}"
    )

with col3:
    st.metric(
        "Total Locations",
        df["location"].nunique()
    )
# Price Analysis
st.subheader("Median House Price by Location")

top_locations = df["location"].value_counts().head(10).index

location_summary = (
    df[df["location"].isin(top_locations)]
    .groupby("location")["price"]
    .median()
    .sort_values(ascending=False)
)

st.bar_chart(location_summary)

st.caption(
    "Data source: Cleaned Yogyakarta property listings dataset."
)


st.divider()

# Input form
st.header("Enter House Information")

locations = sorted(df["location"].dropna().unique())

location = st.selectbox(
    "Location",
    locations
)

col1, col2 = st.columns(2)

with col1:
    bed = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=20,
        value=3
    )

    bath = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=20,
        value=2
    )

    carport = st.number_input(
        "Carports",
        min_value=0,
        max_value=10,
        value=1
    )

with col2:
    lt = st.number_input(
        "Land Area (m²)",
        min_value=1,
        max_value=10000,
        value=120
    )

    lb = st.number_input(
        "Building Area (m²)",
        min_value=1,
        max_value=10000,
        value=100
    )

st.divider()

# Prediction
if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame([{
        "location": location,
        "bed": bed,
        "bath": bath,
        "carport": carport,
        "lt": lt,
        "lb": lb
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        label="Estimated House Price",
        value=f"Rp {prediction:,.0f}"
    )

    st.caption(
        "This result is an estimated price generated "
        "by a machine learning model, not an official property valuation."
    )

st.divider()

st.caption("HomeValue - House Price Prediction | Machine Learning Project")

