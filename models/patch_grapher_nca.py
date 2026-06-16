"""
Patch-Grapher-NCA
=================
The image is divided into K non-overlapping patches.
Patch-level embeddings are computed via average pooling, then processed
by a GrapherBlock to capture inter-patch global context.
Each patch embedding is broadcast to all pixels in that patch and
concatenated with the local perception vector before the MLP update.

Update rule per pixel i (in patch p(i)):
    z_i  = [ P_θ(x^(t))_i ; h_{p(i)} ]         concat local + patch context
    x^(t+1)_i = x^(t)_i + f_θ(z_i)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .grapher import GrapherBlock
    from .nca import PerceptionModule, UpdateMLP
except ImportError:
    from grapher import GrapherBlock
    from nca import PerceptionModule, UpdateMLP


class PatchGrapherNCA(nn.Module):
    """
    Patch-level Grapher-NCA.

    Args:
        nca_channels:       NCA state channels (C)
        hidden_size:        MLP hidden size
        nca_steps:          number of iterative update steps
        async_update_rate:  stochastic update fraction
        in_channels:        RGB input channels
        out_channels:       segmentation output channels
        patch_size:         spatial patch size (e.g. 16 → 16×16 patches)
        k:                  kNN neighbors in patch graph
        ffn_expansion:      FFN hidden = nca_channels * expansion
        drop_path:          DropPath rate
    """

    def __init__(
        self,
        nca_channels: int = 64,
        hidden_size: int = 512,
        nca_steps: int = 10,
        async_update_rate: float = 0.5,
        in_channels: int = 3,
        out_channels: int = 1,
        patch_size: int = 16,
        k: int = 9,
        ffn_expansion: int = 4,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.nca_channels = nca_channels
        self.nca_steps = nca_steps
        self.async_update_rate = async_update_rate
        self.out_channels = out_channels
        self.patch_size = patch_size

        # Input projection
        self.input_proj = nn.Conv2d(in_channels, nca_channels, kernel_size=1)

        # Local convolutional perception (same as baseline)
        self.perception = PerceptionModule(nca_channels)

        # Graph reasoning over patches
        self.patch_grapher = GrapherBlock(
            in_dim=nca_channels,
            k=k,
            ffn_expansion=ffn_expansion,
            drop_path=drop_path,
        )

        # MLP update: takes [local perception (3C) ; patch embedding (C)] → delta (C)
        mlp_in_dim = 3 * nca_channels + nca_channels   # perception + patch context
        self.update_mlp = UpdateMLP(mlp_in_dim, hidden_size, nca_channels)

        # Output head
        self.output_head = nn.Conv2d(nca_channels, out_channels, kernel_size=1)

    def _extract_patch_embeddings(self, state: torch.Tensor) -> torch.Tensor:
        """
        Average-pool state into patch embeddings, apply GrapherBlock,
        then broadcast back to pixel resolution.

        Args:
            state: (B, C, H, W)
        Returns:
            patch_broadcast: (B, C, H, W)  patch embedding for each pixel
        """
        B, C, H, W = state.shape
        ps = self.patch_size

        # Pad if needed so H, W are divisible by patch_size
        pad_h = (ps - H % ps) % ps
        pad_w = (ps - W % ps) % ps
        if pad_h > 0 or pad_w > 0:
            state_padded = F.pad(state, (0, pad_w, 0, pad_h))
        else:
            state_padded = state
        _, _, Hp, Wp = state_padded.shape

        nph = Hp // ps   # number of patches vertically
        npw = Wp // ps   # number of patches horizontally
        K = nph * npw    # total patches

        # Average pool each patch:  (B, C, nph, npw)
        patch_emb = F.avg_pool2d(state_padded, kernel_size=ps, stride=ps)
        # Reshape to sequence: (B, K, C)
        patch_seq = patch_emb.flatten(2).transpose(1, 2)   # (B, K, C)

        # Graph reasoning over patches
        patch_seq = self.patch_grapher(patch_seq)          # (B, K, C)

        # Reshape back: (B, C, nph, npw)
        patch_spatial = patch_seq.transpose(1, 2).reshape(B, C, nph, npw)

        # Upsample (nearest-neighbor broadcast) to (B, C, Hp, Wp)
        patch_up = F.interpolate(patch_spatial, size=(Hp, Wp), mode="nearest")

        # Crop back to original (H, W) if we padded
        patch_up = patch_up[:, :, :H, :W]

        return patch_up  # (B, C, H, W)

    def init_state(self, image: torch.Tensor) -> torch.Tensor:
        return self.input_proj(image)

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """One Patch-Grapher-NCA update step."""
        local_perc = self.perception(state)          # (B, 3C, H, W)
        patch_ctx  = self._extract_patch_embeddings(state)   # (B, C, H, W)

        # Fuse local + global context
        fused = torch.cat([local_perc, patch_ctx], dim=1)    # (B, 4C, H, W)
        delta = self.update_mlp(fused)               # (B, C, H, W)

        if self.training and self.async_update_rate < 1.0:
            mask = (torch.rand_like(state[:, :1]) < self.async_update_rate).float()
            delta = delta * mask

        return state + delta

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (B, 3, H, W)
        Returns:
            logits: (B, 1, H, W)
        """
        state = self.init_state(image)
        for _ in range(self.nca_steps):
            state = self.step(state)
        return self.output_head(state)