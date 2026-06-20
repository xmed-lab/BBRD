#!/usr/bin/env python3
"""
Noise generation utilities for controlled experiments.

Supports:
1. Signal-independent Gaussian noise: n ~ N(0, sigma^2)
2. Signal-dependent noise: sigma^2(x) = alpha * x + beta  (Poisson-Gaussian)
3. Anscombe / GAT variance-stabilizing transforms

For EXP-1: comparing signal-independent vs signal-dependent noise.
For EXP-2: Anscombe/GAT baseline comparisons.
"""

import torch
import torch.nn.functional as F


# =============================================================================
# Noise Generation
# =============================================================================

def add_gaussian_noise(
    clean: torch.Tensor,
    sigma: float = 25.0 / 255.0,
) -> torch.Tensor:
    """
    Add signal-INDEPENDENT Gaussian noise.

    n ~ N(0, sigma^2) — same variance everywhere regardless of pixel intensity.

    Args:
        clean: [B, C, H, W] clean image in [0, 1]
        sigma: noise standard deviation (default: 25/255)

    Returns:
        noisy: [B, C, H, W] noisy image
    """
    noise = torch.randn_like(clean) * sigma
    return (clean + noise).clamp(0, 1)


def add_signal_dependent_noise(
    clean: torch.Tensor,
    alpha: float = 0.02,
    beta: float = 0.001,
) -> torch.Tensor:
    """
    Add signal-DEPENDENT noise (Poisson-Gaussian model).

    Noise variance: sigma^2(x) = alpha * x + beta
    Noise sample: n ~ N(0, sigma^2(x))

    This is the heteroscedastic noise model that causes brightness bias.

    Args:
        clean: [B, C, H, W] clean image in [0, 1]
        alpha: shot noise coefficient (intensity-dependent part)
        beta: read noise variance (constant part)

    Returns:
        noisy: [B, C, H, W] noisy image
    """
    # Per-pixel noise variance
    variance = alpha * clean.clamp(min=0) + beta
    sigma = torch.sqrt(variance.clamp(min=1e-8))

    # Sample heteroscedastic noise
    noise = torch.randn_like(clean) * sigma
    return (clean + noise).clamp(0, 1)


def add_uniform_noise(
    clean: torch.Tensor,
    sigma: float = 25.0 / 255.0,
) -> torch.Tensor:
    """
    Add signal-INDEPENDENT uniform (random) noise.

    n ~ U(-a, a),  a = sigma * sqrt(3)  (same variance as Gaussian with sigma)

    Args:
        clean: [B, C, H, W] clean image in [0, 1]
        sigma: equivalent Gaussian sigma (noise std = sigma)

    Returns:
        noisy: [B, C, H, W] noisy image
    """
    a = sigma * (3.0 ** 0.5)
    noise = torch.empty_like(clean).uniform_(-a, a)
    return (clean + noise).clamp(0, 1)


def get_noise_std_map(
    image: torch.Tensor,
    noise_type: str = 'gaussian',
    sigma: float = 25.0 / 255.0,
    alpha: float = 0.02,
    beta: float = 0.001,
) -> torch.Tensor:
    """
    Get the per-pixel noise standard deviation map.

    Used for SNR-normalized metrics.

    Args:
        image: [B, C, H, W] clean image
        noise_type: 'gaussian' or 'signal_dependent'
        sigma, alpha, beta: noise parameters

    Returns:
        std_map: [B, 1, H, W] per-pixel noise std
    """
    if noise_type == 'gaussian':
        return torch.full(
            (image.shape[0], 1, image.shape[2], image.shape[3]),
            sigma,
            device=image.device,
            dtype=image.dtype,
        )
    else:
        # Convert to grayscale for intensity estimation
        if image.shape[1] == 3:
            w = torch.tensor([0.299, 0.587, 0.114], device=image.device, dtype=image.dtype)
            gray = (image * w.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        else:
            gray = image
        variance = alpha * gray.clamp(min=0) + beta
        return torch.sqrt(variance.clamp(min=1e-8))


# =============================================================================
# Anscombe / GAT Transforms (for EXP-2)
# =============================================================================

def apply_anscombe(x: torch.Tensor) -> torch.Tensor:
    """
    Forward Anscombe transform.
    Stabilizes Poisson noise to approximately unit variance.

    z = 2 * sqrt(x + 3/8)
    """
    return 2.0 * torch.sqrt(x.clamp(min=0) + 3.0 / 8.0)


def apply_inverse_anscombe(z: torch.Tensor, exact: bool = True) -> torch.Tensor:
    """
    Inverse Anscombe transform.

    Args:
        z: Anscombe-transformed data
        exact: use exact unbiased inverse (Makitalo & Foi, 2011)

    Returns:
        x_hat: estimated signal
    """
    z_half = z / 2.0
    z_sq = z_half ** 2

    if exact:
        x_est = z_sq - 1.0 / 8.0
        # Bias correction terms
        correction = (
            -1.0 / (4.0 * torch.sqrt(z_sq.clamp(min=1e-10)))
            - 7.0 / (8.0 * z_sq.clamp(min=1e-10))
            + 3.0 / (8.0 * z_sq.clamp(min=1e-10) ** 2)
        )
        mask = (z > 2.0).float()
        x_est = x_est + mask * correction
    else:
        x_est = z_sq - 3.0 / 8.0

    return x_est.clamp(min=0)


def apply_gat(
    x: torch.Tensor,
    alpha: float = 0.02,
    beta: float = 0.001,
) -> torch.Tensor:
    """
    Generalized Anscombe Transform for Poisson-Gaussian mixture.

    y ~ alpha * Poisson(x/alpha) + N(0, beta)

    z = (2 / sqrt(alpha)) * sqrt(max(alpha * x + 3*alpha^2/8 + beta, 0))
    """
    term = alpha * x.clamp(min=0) + (alpha ** 2) * (3.0 / 8.0) + beta
    term = term.clamp(min=0)
    return (2.0 / (alpha ** 0.5 + 1e-10)) * torch.sqrt(term)


def apply_inverse_gat(
    z: torch.Tensor,
    alpha: float = 0.02,
    beta: float = 0.001,
) -> torch.Tensor:
    """
    Inverse Generalized Anscombe Transform.
    """
    z_scaled = z * (alpha ** 0.5) / 2.0
    z_sq = z_scaled ** 2
    x_est = (z_sq - alpha * (3.0 / 8.0) - beta) / (alpha + 1e-10)

    # Basic bias correction
    correction = -1.0 / (4.0 * (alpha + 1e-10) * torch.sqrt(z_sq.clamp(min=1e-10)))
    mask = (z > 2.0).float()
    x_est = x_est + mask * correction

    return x_est.clamp(min=0)
