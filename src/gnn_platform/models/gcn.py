# Modelo GNN espacio-temporal (GCN espacial + GRU temporal) en PyTorch puro.
import torch
from torch import nn


class GraphConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj_norm):
        # x: (..., N, F), adj_norm: (N, N) -> propagación A_hat @ X @ W.
        support = self.linear(x)
        return torch.matmul(adj_norm, support)


class SpatioTemporalGCN(nn.Module):
    def __init__(self, in_features, hidden_dim=32, num_layers=1, dropout=0.1):
        super().__init__()
        self.gcn1 = GraphConvLayer(in_features, hidden_dim)
        self.gcn2 = GraphConvLayer(hidden_dim, hidden_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.temporal = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj_norm):
        if adj_norm is None:
            raise ValueError("SpatioTemporalGCN requiere la matriz de adyacencia normalizada adj_norm.")
        b, w, n, _ = x.shape
        h = self.drop(self.act(self.gcn1(x, adj_norm)))
        h = self.act(self.gcn2(h, adj_norm)) + h
        seq = h.permute(0, 2, 1, 3).reshape(b * n, w, -1)
        out, _ = self.temporal(seq)
        return self.head(out[:, -1, :]).reshape(b, n)
