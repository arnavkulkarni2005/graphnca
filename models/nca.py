"""
Baseline Neural Cellular Automata
Based on MedNCA (Kalkhof et al., IPMI 2023).

Each pixel is a cell with `nca_channels` internal state channels.
The update rule:
    x^(t+1) = x^(t) + f_θ(P_θ(x^(t)))

where P_θ is a learnable convolutional perception module and
f_θ is a small MLP computing the state delta.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptionModule(nn.Module):
    """
    Learnable convolutional perception.
    Extracts a local perception vector for each cell by applying
    two 3×3 convolutions and concatenating with the current state.

    Input:  (B, C, H, W)
    Output: (B, 3C, H, W)   [state + 2 conv outputs]
    """

    def __init__(self, nca_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(nca_channels, nca_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(nca_channels, nca_channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.conv1(x)
        c2 = self.conv2(x)
        return torch.cat([x, c1, c2], dim=1)   # (B, 3C, H, W)


class UpdateMLP(nn.Module):
    """
    Small MLP that maps perception vector → state delta.
    Architecture: Linear(3C → hidden) → ReLU → Linear(hidden → C)
    """

    def __init__(self, in_channels: int, hidden_size: int, nca_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, nca_channels),
        )
        # Zero-init output layer for stable training start
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W)
        Returns:
            delta: (B, C_out, H, W)
        """
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(-1, C)   # (B*H*W, C)
        x = self.net(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return x


class BaselineNCA(nn.Module):
    """
    Single-level Baseline NCA (MedNCA-style).

    Args:
        nca_channels:       number of internal state channels (default 64)
        hidden_size:        MLP hidden width (default 512)
        nca_steps:          number of iterative update steps
        async_update_rate:  fraction of cells updated per step (stochastic)
        in_channels:        RGB input channels (3)
        out_channels:       segmentation output channels (1 for binary)
    """

    def __init__(
        self,
        nca_channels: int = 64,
        hidden_size: int = 512,
        nca_steps: int = 10,
        async_update_rate: float = 0.5,
        in_channels: int = 3,
        out_channels: int = 1,
    ):
        super().__init__()
        self.nca_channels = nca_channels
        self.nca_steps = nca_steps
        self.async_update_rate = async_update_rate
        self.out_channels = out_channels

        # Project RGB input into NCA state space
        self.input_proj = nn.Conv2d(in_channels, nca_channels, kernel_size=1)

        # Perception + update
        self.perception = PerceptionModule(nca_channels)
        perception_dim = 3 * nca_channels  # state + 2 conv outputs
        self.update_mlp = UpdateMLP(perception_dim, hidden_size, nca_channels)

        # Output head
        self.output_head = nn.Conv2d(nca_channels, out_channels, kernel_size=1)

    def init_state(self, image: torch.Tensor) -> torch.Tensor:
        """Project input image to initial NCA state."""
        return self.input_proj(image)

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """One NCA update step with optional asynchronous masking."""
        perception = self.perception(state)
        delta = self.update_mlp(perception)

        if self.training and self.async_update_rate < 1.0:
            mask = (torch.rand_like(state[:, :1]) < self.async_update_rate).float()
            delta = delta * mask

        return state + delta

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (B, 3, H, W)  input image
        Returns:
            logits: (B, 1, H, W)  segmentation logits
        """
        state = self.init_state(image)
        for _ in range(self.nca_steps):
            state = self.step(state)
        return self.output_head(state)

    def forward_with_states(self, image: torch.Tensor) -> tuple[torch.Tensor, list]:
        """Return output and all intermediate states (useful for visualisation)."""
        state = self.init_state(image)
        states = [state.detach()]
        for _ in range(self.nca_steps):
            state = self.step(state)
            states.append(state.detach())
        return self.output_head(state), states