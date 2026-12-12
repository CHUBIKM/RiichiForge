"""Causal two-layer GRU global final-placement reward predictor."""

from torch import nn

GRP_FEATURE_VERSION = 1
GRP_FEATURE_DIM = 18


class GlobalRewardPredictor(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        if hidden_size < 1:
            raise ValueError('hidden size must be positive')
        self.hidden_size = hidden_size
        self.gru = nn.GRU(GRP_FEATURE_DIM, hidden_size, num_layers=2, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1))

    def forward(self, history):
        if history.ndim != 3 or history.shape[-1] != GRP_FEATURE_DIM or history.shape[1] == 0:
            raise ValueError('GRP history must be [B,T,18] with T>0')
        features, _ = self.gru(history)
        return self.mlp(features).squeeze(-1)
