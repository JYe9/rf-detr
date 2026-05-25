import math
import torch
import torch.nn as nn

class SoftRouter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: Spatial token sequence of shape [B, N, C]
        Returns:
            soft_mask: Token keeping probabilities of shape [B, N, 1]
        """
        B, N, C = x.shape
        H = int(math.sqrt(N))
        assert H * H == N, f"Spatial sequence length {N} must be a perfect square."
        
        # [B, N, C] -> [B, C, N] -> [B, C, H, H]
        x_2d = x.transpose(1, 2).view(B, C, H, H)
        
        # Depthwise-separable conv block + Sigmoid
        out = self.conv(x_2d)
        prob_map = self.sigmoid(out)
        
        # [B, 1, H, H] -> [B, 1, N] -> [B, N, 1]
        soft_mask = prob_map.view(B, 1, N).transpose(1, 2)
        return soft_mask
