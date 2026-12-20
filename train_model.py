
import pandas as pd
import re

# 1. Load dataset
df = pd.read_csv("dataset/house_prices_yogyakarta.csv")

# 2. Convert Indonesian price format to numeric
def convert_price(value):
    value = str(value).lower()
    value = value.replace("rp", "").strip()

    if "miliar" in value:
        number = re.search(r"[\d.,]+", value).group()
        number = float(number.replace(".", "").replace(",", "."))
        return number * 1_000_000_000

    elif "juta" in value:
        number = re.search(r"[\d.,]+", value).group()
        number = float(number.replace(".", "").replace(",", "."))
        return number * 1_000_000

    return None


# 3. Convert area format to numeric
def convert_area(value):
    number = re.search(r"[\d.,]+", str(value))

    if number:
        return float(number.group().replace(",", "."))

    return None


# 4. Clean data
df["price"] = df["price"].apply(convert_price)
df["lt"] = df["lt"].apply(convert_area)
df["lb"] = df["lb"].apply(convert_area)

# 5. Remove rows with missing essential values
required_columns = [
    "price", "location", "bed",
    "bath", "carport", "lt", "lb"
]

df = df.dropna(subset=required_columns)

# 6. Display preprocessing results
print("=== PREPROCESSING RESULTS ===")
print("Total data:", len(df))
print("\nData types:")
print(df[required_columns].dtypes)

print("\nSample cleaned data:")
print(df[required_columns].head(10))

print("\nMissing values:")
print(df[required_columns].isnull().sum())


# 7. Filter non-residential properties

keywords = [
    "hotel dijual",
    "hotel asri",
    "hotel furnish",
    "hotel klasik",
    "hotel bintang",
    "rumah sakit",
    "bangunan hitung lahan saja",
    "tanah kosong",
    "tanah saja"
]

text_data = (
    df["name"].fillna("").astype(str) + " " +
    df["tags"].fillna("").astype(str)
).str.lower()

non_residential_mask = text_data.apply(
    lambda text: any(word in text for word in keywords)
)

print("\n=== NON-RESIDENTIAL FILTER ===")
print("Before filtering:", len(df))
print("Non-residential identified:", non_residential_mask.sum())

# Remove identified non-residential properties
df = df.loc[~non_residential_mask].copy()

print("After filtering:", len(df))


# 8. Filter unrealistic property specifications

before_filter = len(df)

# Initial reasonable limits for residential properties
df = df[
    (df["bed"].between(1, 10)) &
    (df["bath"].between(1, 10)) &
    (df["carport"].between(0, 10)) &
    (df["lt"].between(1, 5000)) &
    (df["lb"].between(1, 5000)) &
    (df["price"] > 0)
].copy()

print("\n=== UNREALISTIC VALUE FILTER ===")
print("Before filtering:", before_filter)
print("After filtering:", len(df))
print("Removed:", before_filter - len(df))



# 9. Final dataset summary

numeric_columns = [
    "price", "bed", "bath",
    "carport", "lt", "lb"
]

print("\n=== FINAL DATASET SUMMARY ===")
print("Total residential properties:", len(df))

print("\nMissing values:")
print(df[required_columns].isnull().sum())

print("\nFinal numerical statistics:")
print(df[numeric_columns].describe())

# Save cleaned dataset
df.to_csv(
    "dataset/cleaned_house_prices.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")


# ==========================================
# 10. MACHINE LEARNING MODEL TRAINING
# ==========================================

import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n=== MODEL TRAINING ===")

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_house_prices.csv")

# Define features (X) and target (y)
features = [
    "location",
    "bed",
    "bath",
    "carport",
    "lt",
    "lb"
]

X = data[features]
y = data["price"]

# Separate categorical and numerical features
categorical_features = ["location"]

numerical_features = [
    "bed", "bath", "carport", "lt", "lb"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numbers",
            "passthrough",
            numerical_features
        )
    ]
)

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

# Combine preprocessing and model
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data:", len(X_train))
print("Testing data:", len(X_test))

# Train model
print("\nTraining Random Forest...")
pipeline.fit(X_train, y_train)

# Make predictions
y_pred = pipeline.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

import json

metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}

with open("models/model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\n=== MODEL EVALUATION ===")
print(f"MAE:  Rp {mae:,.0f}")
print(f"RMSE: Rp {rmse:,.0f}")
print(f"R2 Score: {r2:.4f}")

# Save trained model
joblib.dump(pipeline, "models/house_price_model.pkl")

print("\nModel saved successfully!")
