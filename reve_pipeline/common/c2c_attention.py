import torch
import torch.nn as nn
import torch.nn.functional as F


class C2CAttention(nn.Module):
    """
    Channel-to-Channel (C2C) attention applied to raw EEG windows.

    Input:  x of shape (B, C, T)
    Output: y of shape (B, C, T)

    A descriptor is computed for every channel (temporal mean), query/key projections
    of the descriptors give a (B, C, C) attention matrix, and the matrix mixes the raw
    channels at every time point. A learnable residual weight ``alpha`` controls the
    strength of the mixing:  y = x + alpha * (attn @ x)

    Note: the value projection ``v`` is defined but not used in ``forward`` (mixing is
    applied to the raw signal). It is kept so that the parameter count matches the
    configuration reported in the paper.
    """

    def __init__(self, n_channels: int, d: int = 64, dropout: float = 0.1):
        super().__init__()
        self.n_channels = n_channels
        self.d = d

        self.q = nn.Linear(1, d, bias=True)
        self.k = nn.Linear(1, d, bias=True)
        self.v = nn.Linear(1, d, bias=True)  # unused in forward, see class docstring

        self.dropout = nn.Dropout(dropout)
        self.scale = d ** 0.5

        # residual strength (learnable)
        self.alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        if C != self.n_channels:
            raise ValueError(f"C2CAttention expected C={self.n_channels}, got {C}")

        desc = x.mean(dim=2, keepdim=True)  # (B, C, 1)
        q = self.q(desc)                    # (B, C, d)
        k = self.k(desc)                    # (B, C, d)

        attn = F.softmax(torch.matmul(q, k.transpose(1, 2)) / self.scale, dim=-1)  # (B, C, C)
        attn = self.dropout(attn)

        mixed = torch.matmul(attn, x)       # (B, C, T)
        return x + self.alpha * mixed
