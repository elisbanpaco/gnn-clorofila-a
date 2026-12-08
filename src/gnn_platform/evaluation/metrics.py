# Métricas RMSE, MAE y R² evaluadas estrictamente sobre observaciones reales (mask=True).
import numpy as np


def compute_metrics(y_true, y_pred, mask):
    valid = np.asarray(mask, dtype=bool) & np.isfinite(y_true) & np.isfinite(y_pred)
    if not valid.any():
        return {"rmse": None, "mae": None, "r2": None, "n_eval": 0}
    yt = np.asarray(y_true, dtype=np.float64)[valid]
    yp = np.asarray(y_pred, dtype=np.float64)[valid]
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
    return {"rmse": rmse, "mae": mae, "r2": r2, "n_eval": int(valid.sum())}


def persistence_predictions(x_scaled, scaler):
    # Reconstruye el último valor de NDCI (feature 0) de la ventana de entrada como predicción t+1.
    last_scaled = x_scaled[:, -1, :, 0]
    return last_scaled * float(scaler["std"][0]) + float(scaler["mean"][0])
