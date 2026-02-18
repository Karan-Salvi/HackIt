import pandas as pd

print("Loading datasets...")

# ---------------------------
# LOAD DATA
# ---------------------------
prices = pd.read_csv("data/prices_clean.csv")
weather = pd.read_csv("data/weather.csv")
production = pd.read_csv("data/production_clean.csv")
fest = pd.read_csv("data/festivals.csv")

# ---------------------------
# DATE CONVERSIONS
# ---------------------------
prices["date"] = pd.to_datetime(prices["date"])
weather["date"] = pd.to_datetime(weather["date"])

# ---------------------------
# MERGE PRICE + WEATHER
# ---------------------------
print("Merging price + weather...")
df = prices.merge(weather, on="date", how="left")

# ---------------------------
# ADD YEAR FOR PRODUCTION
# ---------------------------
df["year"] = df["date"].dt.year

print("Merging production data...")
df = df.merge(
    production,
    on=["Commodity", "year"],
    how="left"
)

# Forward-fill production values
df["production_value"] = df["production_value"].ffill()

# ---------------------------
# FESTIVAL PROCESSING
# ---------------------------
print("Processing festivals...")

# Combine Date + Year into one date
fest["date"] = pd.to_datetime(
    fest["Date"] + " " + fest["Year"].astype(str)
)

# Create festival flag
fest["festival_flag"] = 1

# Keep required columns
fest = fest[["date", "festival_flag"]]

# Merge festival data
df = df.merge(fest, on="date", how="left")

# Fill non-festival days with 0
df["festival_flag"] = df["festival_flag"].fillna(0)

# ---------------------------
# SAVE FINAL DATASET
# ---------------------------
df.to_csv("data/final_dataset.csv", index=False)

print("\n✅ Data merged successfully!")
print(df.head())

print("\nFinal columns:")
print(df.columns)