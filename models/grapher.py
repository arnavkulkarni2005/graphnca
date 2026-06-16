"""
Grapher Module — adapted from VisionGNN (ViG)
Han et al., "Vision GNN: An Image is Worth Graph of Nodes", NeurIPS 2022.

Key components:
  - Dynamic kNN graph construction via learned affinity scores
  - Max-relative aggregation
  - Multi-head linear graph convolution
  - Residual FFN (DropPath)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DropPath (Stochastic Depth)
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Per-sample stochastic depth regularisation."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        output = x * (random_tensor < keep_prob).float() / keep_prob
        return output


# ---------------------------------------------------------------------------
# kNN graph utilities
# ---------------------------------------------------------------------------

def build_knn_graph(x: torch.Tensor, k: int) -> torch.Tensor:
    """
    Construct a dynamic kNN graph using inner-product affinity.

    Args:
        x:  (B, N, C) node feature matrix
        k:  number of nearest neighbors

    Returns:
        idx: (B, N, k) indices of k nearest neighbors for each node
    """
    B, N, C = x.shape
    # Affinity: (B, N, N)  —  cosine-like, using raw dot product
    affinity = torch.bmm(x, x.transpose(1, 2))          # (B, N, N)
    # Zero out self-connections by setting diagonal to -inf
    mask = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
    affinity = affinity.masked_fill(mask, float("-inf"))
    # Top-k indices
    _, idx = affinity.topk(k=k, dim=-1, largest=True)   # (B, N, k)
    return idx


def gather_neighbors(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Gather neighbor features given kNN index.

    Args:
        x:   (B, N, C)
        idx: (B, N, k)

    Returns:
        neighbors: (B, N, k, C)
    """
    B, N, k = idx.shape
    C = x.shape[-1]
    # Expand idx for gathering: (B, N*k, C)
    idx_flat = idx.reshape(B, N * k)
    neighbors_flat = torch.gather(
        x, 1, idx_flat.unsqueeze(-1).expand(-1, -1, C)
    )                                                    # (B, N*k, C)
    return neighbors_flat.reshape(B, N, k, C)


def max_relative_aggregation(x: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    """
    Compute max-relative features: concat(x, max_j(x_j - x_i))

    Args:
        x:          (B, N, C)
        neighbors:  (B, N, k, C)

    Returns:
        agg: (B, N, 2C)
    """
    x_expanded = x.unsqueeze(2)              # (B, N, 1, C)
    diff = neighbors - x_expanded            # (B, N, k, C)
    max_diff, _ = diff.max(dim=2)            # (B, N, C)
    return torch.cat([x, max_diff], dim=-1)  # (B, N, 2C)


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------

class FFN(nn.Module):
    """Two-layer position-wise FFN with residual + DropPath."""

    def __init__(self, in_dim: int, hidden_dim: int, drop_path: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, in_dim)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)
        self.norm = nn.LayerNorm(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.fc2(self.act(self.fc1(x)))
        return residual + self.drop_path(x)


# ---------------------------------------------------------------------------
# Core Grapher Block
# ---------------------------------------------------------------------------

class GrapherBlock(nn.Module):
    """
    One Grapher block:
      1. Build dynamic kNN graph
      2. Max-relative aggregation
      3. Linear graph convolution  (Win → GELU → Wout) + residual
      4. FFN + residual

    Input / output shape: (B, N, C)
    """

    def __init__(
        self,
        in_dim: int,
        k: int = 9,
        ffn_expansion: int = 4,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.k = k
        self.norm1 = nn.LayerNorm(in_dim)

        # Graph conv: 2C → C
        self.win  = nn.Linear(2 * in_dim, in_dim)
        self.wout = nn.Linear(in_dim, in_dim)
        self.act  = nn.GELU()
        self.drop_path1 = DropPath(drop_path)

        # FFN
        self.ffn = FFN(in_dim, in_dim * ffn_expansion, drop_path=drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C)
        Returns:
            x: (B, N, C)
        """
        residual = x
        x_norm = self.norm1(x)

        # --- Graph reasoning ---
        idx = build_knn_graph(x_norm, self.k)            # (B, N, k)
        neighbors = gather_neighbors(x_norm, idx)         # (B, N, k, C)
        agg = max_relative_aggregation(x_norm, neighbors) # (B, N, 2C)

        h = self.wout(self.act(self.win(agg)))            # (B, N, C)
        x = residual + self.drop_path1(h)

        # --- FFN ---
        x = self.ffn(x)

        return x