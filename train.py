import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten

print("Loading features...")

df = pd.read_csv("data/featured_dataset.csv")

features = [
    "price","temp","rain","humidity",
    "production_value","festival_flag",
    "month","dayofweek",
    "lag7","lag30","roll7"
]

data = df[features].values

# Scale
scaler = MinMaxScaler()
data = scaler.fit_transform(data)

X,y = [],[]
window=30

for i in range(window,len(data)):
    X.append(data[i-window:i])
    y.append(data[i][0])  # predict price

X=np.array(X)
y=np.array(y)

print("Training CNN...")

model = Sequential([
    Conv1D(64,3,activation="relu",input_shape=(30,len(features))),
    Conv1D(32,3,activation="relu"),
    Flatten(),
    Dense(64,activation="relu"),
    Dense(1)
])

model.compile(optimizer="adam",loss="mse")

model.fit(X,y,epochs=5,batch_size=32)

model.save("models/cnn_model.h5")

print("Model trained & saved ✅")