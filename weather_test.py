from weather import fetch_weather

df = fetch_weather(
    lat=28.6,
    lon=77.2,
    start="20180101",
    end="20241231"
)

df.to_csv("data/weather.csv", index=False)

print("Weather data downloaded ✅")
print(df.head())