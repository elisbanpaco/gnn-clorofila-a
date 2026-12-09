# Pipeline comparativo: Persistencia, LSTM, GRU, TCN, ST-GCN, ST-GATv2 y Compact GNN-T.
from pathlib import Path
import numpy as np

from gnn_platform.evaluation.metrics import compute_metrics, persistence_predictions
from gnn_platform.graphs.graph_builder import build_and_save_graph
from gnn_platform.graphs.splits import build_windowed_splits
from gnn_platform.models.factory import build_model
from gnn_platform.shared.storage import write_json
from gnn_platform.training.trainer import train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMPOSITES_INDEX = PROJECT_ROOT / "data/interim/satellite/clips/composites/index.json"
CLIPS_INDEX = PROJECT_ROOT / "data/interim/satellite/clips/index.json"
OPEN_METEO_DIR = PROJECT_ROOT / "data/interim/open-meteo"
GRAPH_DIR = PROJECT_ROOT / "data/graphs"
REPORT_PATH = PROJECT_ROOT / "artifacts/reports/gnn_comparison_v2.json"

MODELS = ("lstm", "gru", "tcn", "stgcn", "stgat")
WINDOW = 12
HORIZON = 1
HIDDEN_DIM = 32
EPOCHS = 150
SEED = 42


def run_comparison(
    graph_npz_path,
    report_path=REPORT_PATH,
    *,
    models=MODELS,
    window=WINDOW,
    horizon=HORIZON,
    hidden_dim=HIDDEN_DIM,
    epochs=EPOCHS,
    seed=SEED,
):
    data = np.load(graph_npz_path, allow_pickle=False)
    features = data["features"]
    target = data["target"]
    observed = data["observed"]
    adj_norm = data["adj_norm"]
    edge_index = data["edge_index"] if "edge_index" in data.files else None
    edge_attr = data["edge_attr"] if "edge_attr" in data.files else None
    months = data["months"].tolist()

    pack = build_windowed_splits(features, target, observed, window=window, horizon=horizon)
    splits, scaler = pack["splits"], pack["scaler"]
    in_features = features.shape[2]

    results = {}
    # Referencia mínima: persistencia y_hat(t+1) = y(t).
    pers_val = persistence_predictions(splits["val"]["x"], scaler)
    pers_test = persistence_predictions(splits["test"]["x"], scaler)
    results["persistence"] = {
        "val": compute_metrics(splits["val"]["y"], pers_val, splits["val"]["mask"]),
        "test": compute_metrics(splits["test"]["y"], pers_test, splits["test"]["mask"]),
    }

    for name in models:
        print(f"Entrenando {name.upper()}...", flush=True)
        model = build_model(name, in_features=in_features, hidden_dim=hidden_dim)
        res = train_and_evaluate(
            model,
            splits,
            adj_norm,
            edge_index=edge_index,
            edge_attr=edge_attr,
            epochs=epochs,
            seed=seed,
        )
        results[name] = {
            "epochs_ran": res["epochs_ran"],
            "val": res["val_metrics"],
            "test": res["test_metrics"],
        }
        tm = res["test_metrics"]
        print(f"  {name.upper():6s} | Test RMSE={tm['rmse']:.4f} MAE={tm['mae']:.4f} R2={tm['r2']:.4f}", flush=True)

    report = {
        "target": "NDCI/MCI mensual compuesto (proxy satelital; no concentración calibrada en mg/L)",
        "num_months": len(months),
        "start_month": months[0],
        "end_month": months[-1],
        "num_nodes": int(target.shape[1]),
        "num_features": int(in_features),
        "window": window,
        "horizon": horizon,
        "splits_months": {
            k: [months[i] for i in v["target_months_idx"].tolist()] for k, v in splits.items()
        },
        "models": results,
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(report_path), report)
    print(f"Reporte comparativo guardado en {report_path}", flush=True)
    return report


def main():
    index_path = COMPOSITES_INDEX if COMPOSITES_INDEX.is_file() else CLIPS_INDEX
    print(f"[1/2] Construyendo grafo espacio-temporal desde {index_path}...", flush=True)
    meta = build_and_save_graph(index_path, OPEN_METEO_DIR, GRAPH_DIR)
    print(f"  Grafo: {meta['num_months']} meses, {meta['num_nodes']} nodos, {meta['num_edges']} aristas, {meta['num_features']} features.", flush=True)
    print("[2/2] Entrenando y comparando modelos temporales vs ST-GCN, ST-GATv2 y Compact GNN-T...", flush=True)
    run_comparison(meta["graph_npz"])


if __name__ == "__main__":
    main()
