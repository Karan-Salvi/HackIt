import requests
import pandas as pd

def fetch_weather(lat, lon, start, end):

    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?latitude={lat}&longitude={lon}"
        f"&start={start}&end={end}"
        "&parameters=T2M,PRECTOTCORR,RH2M"
        "&community=AG"
        "&format=JSON"
    )

    r = requests.get(url).json()

    data = r["properties"]["parameter"]

    df = pd.DataFrame({
        "date": data["T2M"].keys(),
        "temp": data["T2M"].values(),
        "rain": data["PRECTOTCORR"].values(),
        "humidity": data["RH2M"].values(),
    })

    df["date"] = pd.to_datetime(df["date"])

    return df