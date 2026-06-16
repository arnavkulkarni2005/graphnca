"""
Grapher-MedNCA: Multilevel Architecture (Patch-wise only)
==========================================================
Two-level hierarchical NCA using Baseline or Patch-Grapher modules.

Level 1 (coarse):  runs on downsampled image
Level 2 (fine):    runs at full resolution, conditioned on Level 1 hidden state
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal

try:
    from .nca import BaselineNCA
    from .patch_grapher_nca import PatchGrapherNCA
except ImportError:
    from nca import BaselineNCA
    from patch_grapher_nca import PatchGrapherNCA


NCAVariant = Literal["baseline", "patch_grapher"]


def build_nca_module(
    variant: NCAVariant,
    nca_channels: int,
    hidden_size: int,
    nca_steps: int,
    async_update_rate: float,
    in_channels: int,
    out_channels: int,
    grapher_cfg: dict,
) -> nn.Module:
    """Factory: return baseline or patch_grapher NCA."""
    common = dict(
        nca_channels=nca_channels,
        hidden_size=hidden_size,
        nca_steps=nca_steps,
        async_update_rate=async_update_rate,
        in_channels=in_channels,
        out_channels=out_channels,
    )
    if variant == "baseline":
        return BaselineNCA(**common)
    elif variant == "patch_grapher":
        return PatchGrapherNCA(
            **common,
            patch_size=grapher_cfg.get("patch_size", 16),
            k=grapher_cfg.get("k_neighbors", 9),
            ffn_expansion=grapher_cfg.get("ffn_expansion", 4),
            drop_path=grapher_cfg.get("ffn_dropout", 0.0),
        )
    else:
        raise ValueError(f"Unknown NCA variant: {variant!r}. Choose 'baseline' or 'patch_grapher'.")


class LevelAdapter(nn.Module):
    """Fuses upsampled coarse hidden state with the fine-level input image."""

    def __init__(self, coarse_channels: int, fine_in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(coarse_channels + fine_in_channels, out_channels, kernel_size=1)

    def forward(self, image: torch.Tensor, coarse_state: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([image, coarse_state], dim=1))


class GrapherMedNCA(nn.Module):
    """
    Two-level Grapher-MedNCA segmentation model (patch-wise only).

    Covers all relevant ablation configs from Table III:
        b1b1  -> level1=baseline,      level2=baseline
        m1b1  -> level1=patch_grapher, level2=baseline
        m1m1  -> level1=patch_grapher, level2=patch_grapher
    """

    def __init__(
        self,
        nca_channels: int = 64,
        hidden_size: int = 512,
        nca_steps: int | list[int] = 10,
        async_update_rate: float = 0.5,
        in_channels: int = 3,
        out_channels: int = 1,
        downsample_factor: int = 4,
        level1_variant: NCAVariant = "patch_grapher",
        level2_variant: NCAVariant = "baseline",
        grapher_cfg: dict | None = None,
    ):
        super().__init__()
        self.downsample_factor = downsample_factor

        if grapher_cfg is None:
            grapher_cfg = {}

        steps1, steps2 = (nca_steps, nca_steps) if isinstance(nca_steps, int) else nca_steps

        self.level1 = build_nca_module(
            variant=level1_variant,
            nca_channels=nca_channels, hidden_size=hidden_size,
            nca_steps=steps1, async_update_rate=async_update_rate,
            in_channels=in_channels, out_channels=out_channels,
            grapher_cfg=grapher_cfg,
        )

        self.adapter = LevelAdapter(
            coarse_channels=nca_channels,
            fine_in_channels=in_channels,
            out_channels=nca_channels,
        )

        self.level2 = build_nca_module(
            variant=level2_variant,
            nca_channels=nca_channels, hidden_size=hidden_size,
            nca_steps=steps2, async_update_rate=async_update_rate,
            in_channels=nca_channels, out_channels=out_channels,
            grapher_cfg=grapher_cfg,
        )

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W)
        Returns:
            "coarse": Level 1 logits (B, 1, H/sf, W/sf)
            "fine":   Level 2 logits (B, 1, H, W)   <- primary output
        """
        B, C, H, W = image.shape
        sf = self.downsample_factor

        # Level 1: coarse
        image_small = F.interpolate(image, scale_factor=1.0 / sf, mode="bilinear", align_corners=False)
        state1 = self.level1.init_state(image_small)
        for _ in range(self.level1.nca_steps):
            state1 = self.level1.step(state1)
        coarse_logits = self.level1.output_head(state1)

        # Level 2: fine
        state1_up = F.interpolate(state1, size=(H, W), mode="nearest")
        fused_input = self.adapter(image, state1_up)
        state2 = self.level2.init_state(fused_input)
        for _ in range(self.level2.nca_steps):
            state2 = self.level2.step(state2)
        fine_logits = self.level2.output_head(state2)

        return {"coarse": coarse_logits, "fine": fine_logits}