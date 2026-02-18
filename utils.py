import numpy as np
from model import scaler

def forecast(model,last_window,steps=90):

    preds=[]
    cur=last_window.copy()

    for _ in range(steps):

        p=model.predict(cur.reshape(1,30,9))[0]
        preds.append(p)

        cur=np.vstack([cur[1:],np.repeat(p,9)])

    return scaler.inverse_transform(
        np.hstack([preds]*9)
    )[:,0]


def confidence(y_true,y_pred):

    rmse=np.sqrt(np.mean((y_true-y_pred)**2))
    return float(max(0,1-rmse/np.mean(y_true)))