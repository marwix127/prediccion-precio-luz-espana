import json, pandas as pd

for grupo, var in [("temperatura", "temperature_2m"), ("viento", "wind_speed_100m")]:
    with open(f"data/raw/openmeteo_prev/{grupo}_2024.json", encoding="utf-8") as f:
        p = json.load(f)[0]["hourly"]
    df = pd.DataFrame({"t": p["time"], "d1": p[f"{var}_previous_day1"]})
    nulos = df[df["d1"].isna()]["t"]
    print(grupo, "| primer nulo:", nulos.min(), "| último nulo:", nulos.max(),
          "| primer dato:", df.loc[df["d1"].notna(), "t"].min())