
import pandas as pd

# 1. Load dataset
df = pd.read_csv("dataset/house_prices_yogyakarta.csv")

# 2. Display first 5 rows
print("=== FIRST 5 ROWS ===")
print(df.head())

# 3. Dataset dimensions
print("\n=== DATASET SHAPE ===")
print(df.shape)

# 4. Column information
print("\n=== DATASET INFO ===")
df.info()

# 5. Missing values
print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

# 6. Duplicate data
print("\n=== DUPLICATE DATA ===")
print(df.duplicated().sum())

# 7. Statistical summary
print("\n=== STATISTICAL SUMMARY ===")
print(df.describe(include="all"))

# 8. Inspect important columns
print("\n=== COLUMN NAMES ===")
print(df.columns.tolist())

print("\n=== PRICE EXAMPLES ===")
print(df["price"].head(10))

print("\n=== LAND AREA EXAMPLES ===")
print(df["lt"].head(10))

print("\n=== BUILDING AREA EXAMPLES ===")
print(df["lb"].head(10))

print("\n=== LOCATION EXAMPLES ===")
print(df["location"].value_counts().head(10))

print("\n=== DATA TYPES ===")
print(df.dtypes)


# 9. Further inspection before preprocessing

print("\n=== PRICE FORMAT ===")
print("Unique price suffixes:")
print(
    df["price"]
    .str.extract(r"([A-Za-z]+)$")[0]
    .value_counts()
)

print("\n=== ALL PRICE EXAMPLES ===")
print(df["price"].sample(20, random_state=42).to_list())

print("\n=== AREA FORMAT ===")
print("Land area:")
print(df["lt"].unique()[:20])

print("\nBuilding area:")
print(df["lb"].unique()[:20])

print("\n=== NUMERIC FEATURES ===")
print(df[["bed", "bath", "carport"]].describe())

print("\n=== LOCATION COUNT ===")
print("Total unique locations:", df["location"].nunique())

# 10. Investigate unusual property data

print("\n=== BEDROOM DISTRIBUTION ===")
print(df["bed"].value_counts().sort_index().tail(15))

print("\n=== BATHROOM DISTRIBUTION ===")
print(df["bath"].value_counts().sort_index().tail(15))

print("\n=== CARPORT DISTRIBUTION ===")
print(df["carport"].value_counts().sort_index().tail(15))

# Show properties with unusual room counts
print("\n=== UNUSUAL PROPERTY DATA ===")

unusual = df[
    (df["bed"] > 10) |
    (df["bath"] > 10) |
    (df["carport"] > 10)
]

print(
    unusual[
        ["name", "location", "price",
         "bed", "bath", "carport", "lt", "lb"]
    ].to_string(index=False)
)

# Inspect unusual price formats
print("\n=== PRICE FORMAT CHECK ===")
print(
    df[
        ~df["price"].str.contains(
            r"Rp\s*[\d.,]+\s*(Juta|Miliar)$",
            case=False,
            na=False
        )
    ]["price"].value_counts().head(20)
)

# 11. Identify non-residential property listings

keywords = [
    "kost",
    "kos ",
    "hotel",
    "guest house",
    "guesthouse",
    "homestay",
    "penginapan",
    "apartemen"
]

# Find listings containing these keywords
pattern = "|".join(keywords)

non_residential = df[
    df["name"].str.contains(
        pattern,
        case=False,
        na=False
    )
]

print("\n=== POSSIBLE NON-RESIDENTIAL LISTINGS ===")
print("Total:", len(non_residential))

print(
    non_residential[
        ["name", "location", "price", "bed", "bath"]
    ].head(30).to_string(index=False)
)

print("\n=== SAMPLE PROPERTY NAMES ===")
print(df["name"].sample(20, random_state=42).to_string(index=False))

