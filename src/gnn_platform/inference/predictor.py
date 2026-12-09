# Inferencia en CPU sobre el conjunto de TEST (18 meses, W=12) y métricas por mes y globales.
import inspect
import numpy as np
import torch

from gnn_platform.evaluation.metrics import compute_metrics, persistence_predictions
from gnn_platform.inference.model_loader import load_model_checkpoint


def predict_test_all_months(bundle, model_name, seed="ensemble"):
    # Predice todos los 18 meses de TEST usando la ventana real W=12 previa de cada mes.
    test_split = bundle["test_split"]
    x_t = torch.tensor(test_split["x"], dtype=torch.float32)
    adj_t = torch.tensor(bundle["adj_norm"], dtype=torch.float32)
    ei_t = torch.tensor(bundle["edge_index"], dtype=torch.long)
    ea_t = torch.tensor(bundle["edge_attr"], dtype=torch.float32)

    seeds = bundle["manifest"]["seeds"] if seed == "ensemble" else [int(seed)]
    preds = []
    for s in seeds:
        model, payload = load_model_checkpoint(bundle["ckpt_dir"], model_name, s)
        accepts_edges = "edge_index" in inspect.signature(model.forward).parameters
        with torch.no_grad():
            out = model(x_t, adj_t, edge_index=ei_t, edge_attr=ea_t) if accepts_edges else model(x_t, adj_t)
        y_pred = out.cpu().numpy() * float(payload["y_std"]) + float(payload["y_mean"])
        preds.append(y_pred)

    pred_final = np.mean(preds, axis=0)
    y_true = test_split["y"]
    mask = test_split["mask"]
    y_prev = persistence_predictions(test_split["x"], bundle["scaler"])

    return {
        "y_pred": pred_final,
        "y_true": y_true,
        "y_prev": y_prev,
        "mask": mask,
        "global_metrics": compute_metrics(y_true, pred_final, mask),
        "per_seed_metrics": [compute_metrics(y_true, p, mask) for p in preds],
    }


def predict_single_test_month(bundle, model_name, month_str, seed="ensemble"):
    # Devuelve predicción, realidad, incremento, error y métricas para un mes exacto de TEST.
    idx = bundle["test_months"].index(month_str)
    full = predict_test_all_months(bundle, model_name, seed=seed)
    yp = full["y_pred"][idx]
    yt = full["y_true"][idx]
    yprev = full["y_prev"][idx]
    m = full["mask"][idx]

    month_metrics = compute_metrics(yt[None, :], yp[None, :], m[None, :])
    valid_pred = yp[np.isfinite(yp)]
    p50, p75, p90 = (
        (float(np.percentile(valid_pred, 50)), float(np.percentile(valid_pred, 75)), float(np.percentile(valid_pred, 90)))
        if valid_pred.size
        else (0.0, 0.0, 0.0)
    )

    return {
        "month": month_str,
        "y_pred": yp,
        "y_true": yt,
        "y_prev": yprev,
        "delta": yp - yprev,
        "error": yp - yt,
        "mask": m,
        "month_metrics": month_metrics,
        "global_metrics": full["global_metrics"],
        "thresholds": {"p50": p50, "p75": p75, "p90": p90},
    }
