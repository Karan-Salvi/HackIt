import pandas as pd

df = pd.read_csv("data/mandi_prices.csv")

print("Columns:", df.columns)

# Convert date
df["Price Date"] = pd.to_datetime(df["Price Date"])

# Keep important columns
df = df[[
    "Commodity",
    "Market Name",
    "Price Date",
    "Modal_Price"
]]

# Rename for consistency
df.columns = [
    "Commodity",
    "market",
    "date",
    "price"
]

# Remove bad rows
df = df.dropna()

# Sort by date
df = df.sort_values("date")

df.to_csv("data/prices_clean.csv", index=False)

print("Prices cleaned successfully ✅")
print(df.head())