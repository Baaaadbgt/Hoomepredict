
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

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Properties",
        f"{len(df):,}"
    )

with col2:
    st.metric(
        "Median House Price",
        f"Rp {df['price'].median():,.0f}"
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


# Model Evaluation
st.divider()
st.header("🤖 Model Evaluation")

st.markdown("""
<div style="
    background-color: #222222;
    border-left: 4px solid #82C7FF;
    padding: 18px 20px;
    border-radius: 8px;
    margin-top: 10px;
    margin-bottom: 25px;
">
    <h4 style="color: #FFFFFF; margin-top: 0;">
        What is Model Evaluation?
    </h4>
    <p style="color: #D0D0D0; line-height: 1.7; margin-bottom: 8px;">
        Model Evaluation is a process used to measure how well
        our machine learning model predicts house prices.
        It compares the predicted prices with actual prices
        from the testing dataset.
    </p>
    <p style="color: #D0D0D0; line-height: 1.7; margin-bottom: 0;">
        This section helps users understand the model's
        prediction errors and overall performance, so they
        can make better judgments when interpreting
        the estimated house prices.
    </p>
</div>
""", unsafe_allow_html=True)


with open("models/model_metrics.json", "r") as file:
    metrics = json.load(file)


# Display model evaluation metrics

def format_rupiah_metric(value):
    if abs(value) >= 1_000_000_000:
        return f"Rp {value / 1_000_000_000:,.2f} miliar"
    elif abs(value) >= 1_000_000:
        return f"Rp {value / 1_000_000:,.2f} juta"
    else:
        return f"Rp {value:,.0f}"
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "MAE",
        format_rupiah_metric(metrics['MAE'])
    )
    st.caption("Average prediction error")

with col2:
    st.metric(
        "RMSE",
        format_rupiah_metric(metrics['RMSE'])
    )
    st.caption("Penalizes larger prediction errors")

with col3:
    st.metric(
        "R² Score",
        f"{metrics['R2']:.4f}"
    )
    st.caption("Explained variation in house prices")

st.markdown("""
### Understanding the Evaluation Results

These metrics help users understand how well HomeValue AI
predicts house prices. The evaluation is performed using
testing data that was not used to train the model.

- **MAE (Mean Absolute Error):**
  Shows the average difference between predicted and actual
  house prices. A lower MAE means predictions are closer
  to actual prices on average.

- **RMSE (Root Mean Squared Error):**
  Measures prediction errors while giving larger errors
  more weight. A lower RMSE generally indicates better
  prediction performance.

- **R² Score (Coefficient of Determination):**
  Shows how much of the variation in house prices can be
  explained by the model. A value closer to 1 generally
  indicates a better fit. It does not represent prediction
  accuracy in percentage.

**Note:** These metrics describe the model's overall
performance on testing data. Individual predictions may
still differ from actual property prices.
""")