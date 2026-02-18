from fastapi import FastAPI
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

app = FastAPI(title="Agri Price Forecast API")

print("Loading model...")
model = load_model("models/cnn_model.h5", compile=False)

print("Loading dataset...")
df = pd.read_csv("data/featured_dataset.csv")

features = [
    "price","temp","rain","humidity",
    "production_value","festival_flag",
    "month","dayofweek",
    "lag7","lag30","roll7"
]

# Prepare scaler once
data = df[features].values
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# --------------------------
# FORECAST FUNCTION
# --------------------------
def generate_forecast(days=90):

    window = scaled_data[-30:].copy()
    preds=[]

    for _ in range(days):
        p = model.predict(
            window.reshape(1,30,len(features)),
            verbose=0
        )[0][0]

        preds.append(p)

        new_row=np.zeros(len(features))
        new_row[0]=p
        window=np.vstack([window[1:],new_row])

    dummy=np.zeros((len(preds),len(features)))
    dummy[:,0]=preds

    real_preds=scaler.inverse_transform(dummy)[:,0]

    return real_preds

# --------------------------
# API ROUTES
# --------------------------

@app.get("/")
def home():
    return {"message":"Agri Price Forecast API Running"}

@app.get("/forecast")
def forecast(days:int=90):

    preds = generate_forecast(days)

    current_price=float(df["price"].iloc[-1])

    advice="HOLD" if preds.mean()>current_price else "SELL"

    confidence=float(
        max(0,1-(preds.std()/preds.mean()))
    )

    return {
        "current_price":current_price,
        "forecast_days":days,
        "forecast":preds.tolist(),
        "advice":advice,
        "confidence":round(confidence,2)
    }