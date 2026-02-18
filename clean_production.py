import pandas as pd

df = pd.read_csv("data/production.csv")

print("Columns:", df.columns)

# Filter India
df = df[df["Area"] == "India"]

# Select only pure year columns (Y1961, Y1962...)
year_cols = [
    c for c in df.columns
    if c.startswith("Y") and c[1:].isdigit()
]

# Keep needed columns
df = df[["Item"] + year_cols]

# Melt to long format
df = df.melt(
    id_vars=["Item"],
    value_vars=year_cols,
    var_name="year",
    value_name="production_value"
)

# Clean year
df["year"] = df["year"].str.replace("Y","").astype(int)

# Rename columns
df.columns = ["Commodity","year","production_value"]

# Drop missing values
df = df.dropna()

df.to_csv("data/production_clean.csv", index=False)

print("Production cleaned successfully ✅")
print(df.head())