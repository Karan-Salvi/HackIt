import pandas as pd

print("Loading dataset...")

df = pd.read_csv("data/final_dataset.csv")

df["date"] = pd.to_datetime(df["date"])

# Sort by date
df = df.sort_values("date")

# Time features
df["month"] = df["date"].dt.month
df["dayofweek"] = df["date"].dt.dayofweek

# Lag features
df["lag7"] = df["price"].shift(7)
df["lag30"] = df["price"].shift(30)

# Rolling mean
df["roll7"] = df["price"].rolling(7).mean()

# Drop NA rows
df = df.dropna()

df.to_csv("data/featured_dataset.csv", index=False)

print("Features created ✅")
print(df.head())