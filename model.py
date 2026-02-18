import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

def prepare(df):

    data = df[[
        "price","temp","rain","humidity",
        "production_value","festival_flag",
        "lag7","lag30","roll7"
    ]].values

    data = scaler.fit_transform(data)

    X,y = [],[]
    window=30

    for i in range(window,len(data)):
        X.append(data[i-window:i])
        y.append(data[i][0])

    return np.array(X),np.array(y)


def build():

    model = Sequential([
        Conv1D(64,3,activation="relu",input_shape=(30,9)),
        Conv1D(32,3,activation="relu"),
        Flatten(),
        Dense(64,activation="relu"),
        Dense(1)
    ])

    model.compile(optimizer="adam",loss="mse")

    return model