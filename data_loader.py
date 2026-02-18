import pandas as pd

def load_price():

    df = pd.read_csv("data/mandi_prices.csv")

    df["Price Date"] = pd.to_datetime(df["Price Date"])

    df = df.rename(columns={
        "Price Date":"date",
        "Modal_Price":"price"
    })

    return df[["Commodity","Market Name","date","price"]]


def load_production():

    df = pd.read_csv("data/production.csv")

    df = df.rename(columns={
        "Item":"Commodity",
        "Year":"year",
        "Value":"production_value"
    })

    return df[["Commodity","year","production_value"]]


def load_festivals():

    df = pd.read_csv("data/festivals.csv")

    df["date"] = pd.to_datetime(df["date"])
    df["festival_flag"] = 1

    return df[["date","festival_flag"]]