import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

print("Loading model...")

# Load model safely
model = load_model("models/cnn_model.h5", compile=False)

print("Loading dataset...")

df = pd.read_csv("data/featured_dataset.csv")

features = [
    "price","temp","rain","humidity",
    "production_value","festival_flag",
    "month","dayofweek",
    "lag7","lag30","roll7"
]

data = df[features].values

# Scale data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Last 30 days window
window = scaled_data[-30:]

preds = []

print("\nGenerating 3-month forecast...")

# 90-day prediction
for _ in range(90):
    p = model.predict(
        window.reshape(1,30,len(features)),
        verbose=0
    )[0][0]

    preds.append(p)

    # Create next row (only price predicted)
    new_row = np.zeros(len(features))
    new_row[0] = p

    window = np.vstack([window[1:], new_row])

# Inverse scale
dummy = np.zeros((len(preds), len(features)))
dummy[:,0] = preds

real_preds = scaler.inverse_transform(dummy)[:,0]

# Current price
current_price = df["price"].iloc[-1]

# Advice logic
future_avg = real_preds.mean()

if future_avg > current_price:
    advice = "HOLD (prices likely to rise)"
else:
    advice = "SELL (prices may fall)"

# Confidence score
confidence = max(
    0,
    1 - (real_preds.std() / real_preds.mean())
)

print("\n========== RESULTS ==========")

print("\nCurrent Price:")
print(round(current_price,2))

print("\nNext 90-Day Forecast:")
print(np.round(real_preds,2))

print("\nAdvice:")
print(advice)

print("\nConfidence Score:")
print(round(confidence,2))

print("\n=============================")