# Tres redes neuronales temporales puras (sin grafo): LSTM, GRU y TCN causal.
import torch
from torch import nn


class TemporalLSTM(nn.Module):
    def __init__(self, in_features, hidden_dim=32, num_layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(
            in_features,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj_norm=None):
        # x: (B, W, N, F) -> procesa cada nodo independientemente como serie temporal.
        b, w, n, f = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b * n, w, f)
        out, _ = self.rnn(seq)
        pred = self.head(out[:, -1, :]).reshape(b, n)
        return pred


class TemporalGRU(nn.Module):
    def __init__(self, in_features, hidden_dim=32, num_layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(
            in_features,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj_norm=None):
        b, w, n, f = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b * n, w, f)
        out, _ = self.rnn(seq)
        pred = self.head(out[:, -1, :]).reshape(b, n)
        return pred


class _CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, h):
        # Padding solo a la izquierda para causalidad estricta.
        padded = nn.functional.pad(h, (self.pad, 0))
        out = self.drop(self.act(self.conv(padded)))
        return out + self.skip(h)


class TemporalTCN(nn.Module):
    def __init__(self, in_features, hidden_dim=32, kernel_size=3, dropout=0.1):
        super().__init__()
        self.block1 = _CausalConvBlock(in_features, hidden_dim, kernel_size, dilation=1, dropout=dropout)
        self.block2 = _CausalConvBlock(hidden_dim, hidden_dim, kernel_size, dilation=2, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj_norm=None):
        b, w, n, f = x.shape
        seq = x.permute(0, 2, 3, 1).reshape(b * n, f, w)
        h = self.block2(self.block1(seq))
        pred = self.head(h[:, :, -1]).reshape(b, n)
        return pred
