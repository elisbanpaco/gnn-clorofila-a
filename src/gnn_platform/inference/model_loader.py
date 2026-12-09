# Carga de checkpoints entrenados (.pt) y reconstrucción del conjunto de TEST (18 meses, W=12).
import json
from pathlib import Path

import numpy as np
from rasterio.warp import transform as warp_coords
import torch

from gnn_platform.graphs.splits import build_windowed_splits
from gnn_platform.models.factory import build_model

MODEL_LABELS = {
    "stgat": "Phys-ST-GATv2 (Propuesto)",
    "stgcn": "ST-GCN (GNN estándar)",
    "tcn": "TCN (Temporal)",
    "gru": "GRU (Temporal)",
    "lstm": "LSTM (Temporal)",
}


def load_test_bundle(graph_npz_path, ckpt_dir):
    # Carga grafo .npz, manifiesto de checkpoints, coordenadas EPSG:4326 y split exacto de TEST.
    ckpt_dir = Path(ckpt_dir)
    manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    data = np.load(graph_npz_path, allow_pickle=False)

    features = data["features"]
    target = data["target"]
    observed = data["observed"]
    coords_utm = data["coords"]
    edge_index = data["edge_index"]
    edge_attr = data["edge_attr"]
    adj_norm = data["adj_norm"]
    months = data["months"].tolist()

    window = int(manifest["window"])
    horizon = int(manifest["horizon"])
    pack = build_windowed_splits(features, target, observed, window=window, horizon=horizon)
    test_split = pack["splits"]["test"]
    test_months = [months[i] for i in test_split["target_months_idx"].tolist()]

    # Convertir coordenadas de los 264 nodos de EPSG:32719 (UTM 19S) a EPSG:4326 (lon, lat).
    lons, lats = warp_coords("EPSG:32719", "EPSG:4326", coords_utm[:, 0].tolist(), coords_utm[:, 1].tolist())

    return {
        "manifest": manifest,
        "ckpt_dir": ckpt_dir,
        "test_split": test_split,
        "test_months": test_months,
        "scaler": pack["scaler"],
        "adj_norm": adj_norm,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "lons": np.array(lons, dtype=np.float64),
        "lats": np.array(lats, dtype=np.float64),
        "coords_utm": coords_utm,
    }


def load_model_checkpoint(ckpt_dir, model_name, seed):
    # Instancia la arquitectura exacta y carga pesos entrenados en CPU.
    path = Path(ckpt_dir) / f"{model_name.lower()}_seed{int(seed)}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"No existe checkpoint: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(
        payload["model_name"],
        in_features=int(payload["in_features"]),
        hidden_dim=int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
