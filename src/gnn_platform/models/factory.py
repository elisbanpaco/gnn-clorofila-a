# Fábrica de modelos: 3 temporales puros + ST-GCN + ST-GATv2 + Compact GNN-T.
from gnn_platform.models.gat import CompactGNNTransformer, SpatioTemporalGATv2
from gnn_platform.models.gcn import SpatioTemporalGCN
from gnn_platform.models.temporal import TemporalGRU, TemporalLSTM, TemporalTCN

MODEL_REGISTRY = {
    "lstm": TemporalLSTM,
    "gru": TemporalGRU,
    "tcn": TemporalTCN,
    "stgcn": SpatioTemporalGCN,
    "stgat": SpatioTemporalGATv2,
    "gnn_t": CompactGNNTransformer,
}


def build_model(name, in_features, hidden_dim=32, dropout=0.2):
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Modelo desconocido: {name!r}. Opciones: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key](in_features=in_features, hidden_dim=hidden_dim, dropout=dropout)
