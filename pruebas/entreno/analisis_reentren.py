import pandas as pd

for version in ["v3_gas", "v3_semanal_holdout"]:   # v3_gas tiene ahora la semanal de 12 meses
    p = pd.read_parquet(f"data/results/{version}/predicciones.parquet")
    p["pred_media"] = (p["pred_ridge"] + p["pred_xgboost"]) / 2
    print(f"\n{version}")
    for col in ["pred_referencia", "pred_ridge", "pred_xgboost", "pred_media"]:
        err = p[col] - p["precio"]
        print(f"  {col:<16} MAE {err.abs().mean():6.2f} | RMSE {(err**2).mean()**0.5:6.2f} | sesgo {err.mean():+6.2f}")