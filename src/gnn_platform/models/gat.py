# Modelos GNN con atención dinámica: Edge-Aware ST-GATv2 + TCN y Compact GNN-T (PyTorch puro).
import math
import torch
from torch import nn

from gnn_platform.models.temporal import _CausalConvBlock


class EdgeAwareGATv2Layer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, edge_dim=4, dropout=0.2):
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError(f"out_dim ({out_dim}) debe ser divisible por heads ({heads}).")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn)
        self.act = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, adj_norm, edge_index=None, edge_attr=None):
        # x: (B, W, N, F). Usa atención densa enmascarada sobre N (~230 nodos: rápido y exacto en GPU/CPU).
        b, w, n, _ = x.shape
        h_src = self.lin_src(x).view(b, w, n, self.heads, self.head_dim)
        h_dst = self.lin_dst(x).view(b, w, n, self.heads, self.head_dim)

        # Máscara de adyacencia (incluye auto-conexiones) y sesgo opcional por atributos de arista.
        mask = (adj_norm > 0).to(x.device)
        mask = mask | torch.eye(n, dtype=torch.bool, device=x.device)
        e_bias = None
        if edge_index is not None and edge_attr is not None and edge_attr.numel() > 0:
            e_emb = self.lin_edge(edge_attr).view(-1, self.heads, self.head_dim)
            e_bias = torch.zeros((n, n, self.heads, self.head_dim), device=x.device, dtype=x.dtype)
            e_bias[edge_index[0], edge_index[1]] = e_emb

        # e_{ij} = a^T LeakyReLU(W_src h_i + W_dst h_j + W_e e_{ij})
        pair = h_src.unsqueeze(3) + h_dst.unsqueeze(2)  # (B, W, N_src, N_dst, H, D)
        if e_bias is not None:
            pair = pair + e_bias.unsqueeze(0).unsqueeze(0)
        scores = (self.act(pair) * self.attn).sum(dim=-1)  # (B, W, N_src, N_dst, H)
        scores = scores.masked_fill(~mask.view(1, 1, n, n, 1), -1e9)
        alpha = self.drop(torch.softmax(scores, dim=2))  # normaliza sobre vecinos entrantes i -> j

        # Agregación ponderada por atención hacia cada nodo destino j.
        out = torch.einsum("bwijh,bwihd->bwjhd", alpha, h_src).reshape(b, w, n, -1)
        return out + self.bias


class SpatioTemporalGATv2(nn.Module):
    # Phys-ST-GATv2: 2x GATv2 condicionada por aristas físicas + TCN causal + proyección residual.
    def __init__(self, in_features, hidden_dim=32, heads=4, edge_dim=4, dropout=0.2):
        super().__init__()
        self.gat1 = EdgeAwareGATv2Layer(in_features, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.gat2 = EdgeAwareGATv2Layer(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.tcn1 = _CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=1, dropout=dropout)
        self.tcn2 = _CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=2, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)
        # Ancla residual sobre el último estado observado del objetivo (feature 0) para estabilizar la predicción.
        self.res_proj = nn.Linear(1, 1)

    def forward(self, x, adj_norm, edge_index=None, edge_attr=None):
        if adj_norm is None:
            raise ValueError("SpatioTemporalGATv2 requiere adj_norm.")
        b, w, n, _ = x.shape
        h = self.drop(self.act(self.gat1(x, adj_norm, edge_index, edge_attr)))
        h = self.act(self.gat2(h, adj_norm, edge_index, edge_attr)) + h
        seq = h.permute(0, 2, 3, 1).reshape(b * n, -1, w)
        t_out = self.tcn2(self.tcn1(seq))
        delta = self.head(t_out[:, :, -1]).reshape(b, n)
        base = self.res_proj(x[:, -1, :, 0:1]).squeeze(-1)
        return base + delta


class CompactGNNTransformer(nn.Module):
    # Adaptación ligera de GNN-T (Zarbipour et al., 2026): 2x GATv2 + 1 capa Transformer temporal.
    def __init__(self, in_features, hidden_dim=32, heads=4, trans_heads=2, edge_dim=4, dropout=0.2):
        super().__init__()
        self.gat1 = EdgeAwareGATv2Layer(in_features, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.gat2 = EdgeAwareGATv2Layer(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=trans_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _pos_encoding(seq_len, dim, device, dtype):
        pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
        pe = torch.zeros(seq_len, dim, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, x, adj_norm, edge_index=None, edge_attr=None):
        if adj_norm is None:
            raise ValueError("CompactGNNTransformer requiere adj_norm.")
        b, w, n, _ = x.shape
        h = self.drop(self.act(self.gat1(x, adj_norm, edge_index, edge_attr)))
        h = self.act(self.gat2(h, adj_norm, edge_index, edge_attr)) + h
        seq = h.permute(0, 2, 1, 3).reshape(b * n, w, -1)
        seq = seq + self._pos_encoding(w, seq.shape[-1], seq.device, seq.dtype)
        t_out = self.transformer(seq)
        return self.head(t_out[:, -1, :]).reshape(b, n)
