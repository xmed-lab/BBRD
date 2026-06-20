#!/usr/bin/env python3
"""
Simple ResidualUNet backbone.

Architecture:
    - Standard U-Net encoder-decoder with skip connections
    - Residual prediction: clean = noisy - predicted_residual
    - Self-attention at the bottleneck only
    - Standard forward signature: model(noisy) -> denoised

Kept deliberately simple as a lightweight, dependency-free reference backbone;
BBRD is a loss and works with any denoiser (NAFNet, Restormer, ...).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution with residual connection."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )
        self.res = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.res(x)


class AttentionBlock(nn.Module):
    """Channel self-attention at bottleneck."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm).reshape(B, 3, C, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        attn = torch.bmm(q.transpose(1, 2), k) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(v, attn.transpose(1, 2)).reshape(B, C, H, W)
        return x + self.proj(out)


class ResidualUNet(nn.Module):
    """
    U-Net for single-step residual prediction.

    Paper-matching interface:
        pred_clean = model(noisy)

    Internally: pred_clean = noisy - predicted_residual
    """

    def __init__(self, in_channels: int = 1, base_dim: int = 64):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, base_dim)
        self.enc2 = ConvBlock(base_dim, base_dim * 2)
        self.enc3 = ConvBlock(base_dim * 2, base_dim * 4)
        self.enc4 = ConvBlock(base_dim * 4, base_dim * 8)

        # Bottleneck with attention
        self.bottleneck = ConvBlock(base_dim * 8, base_dim * 8)
        self.bottleneck_attn = AttentionBlock(base_dim * 8)

        # Decoder
        self.dec4 = ConvBlock(base_dim * 8 + base_dim * 8, base_dim * 4)
        self.dec3 = ConvBlock(base_dim * 4 + base_dim * 4, base_dim * 2)
        self.dec2 = ConvBlock(base_dim * 2 + base_dim * 2, base_dim)
        self.dec1 = ConvBlock(base_dim + base_dim, base_dim)

        # Output head — predict residual
        self.out = nn.Sequential(
            nn.Conv2d(base_dim, base_dim // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_dim // 2, in_channels, 1),
        )

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        """
        Standard denoiser interface.

        Args:
            noisy: [B, C, H, W] noisy input image

        Returns:
            pred_clean: [B, C, H, W] denoised image
        """
        # Encoder
        e1 = self.enc1(noisy)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        b = self.bottleneck_attn(b)

        # Decoder
        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))

        # Residual prediction
        residual = self.out(d1)
        pred_clean = noisy - residual

        return pred_clean
