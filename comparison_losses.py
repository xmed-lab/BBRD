"""
Loss functions for BBRD (Brightness Bias-Robust Denoising), ECCV 2026.

Contains:
  - BBRDLoss (ours): GMM brightness bands + empirical per-band noise
    normalization + softmax Group-DRO. Drop-in MSE replacement.
  - The 13 baseline losses compared in the paper (Tab. 1), grouped into
    pixel-wise regression, structural, frequency-domain, and reweighting.

Every loss follows the same interface:
    loss_fn(pred, clean, noisy=None) -> (loss, details_dict)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Pixel-wise regression baselines
# =============================================================================

class CharbonnierLoss(nn.Module):
    """
    Charbonnier Loss (smooth L1 variant).
    
    L = sqrt(||pred - clean||² + ε²), ε = 10⁻³
    
    Differentiable variant of L1. Widely used in image restoration
    (SwinIR, Restormer, CAT). Gradient magnitude ~ constant per pixel.
    
    Ref: Charbonnier et al., "Two deterministic half-quadratic regularization
    algorithms for computed imaging," ICIP 1994.
    """
    
    def __init__(self, epsilon: float = 1e-3):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, pred, clean, noisy=None):
        diff = pred - clean
        loss = torch.sqrt((diff ** 2).mean() + self.epsilon ** 2)
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}


class HuberLoss(nn.Module):
    """
    Huber Loss (Smooth L1).
    
    L = 0.5·x² if |x| < δ, else δ·(|x| - 0.5·δ), δ = 1.0
    
    MSE-like for small errors, L1-like for large (outlier robust).
    Standard in detection/depth estimation.
    
    Ref: Huber, "Robust Estimation of a Location Parameter,"
    Annals of Mathematical Statistics, 1964.
    """
    
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta
        self._criterion = nn.HuberLoss(delta=delta)
    
    def forward(self, pred, clean, noisy=None):
        loss = self._criterion(pred, clean)
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}



# =============================================================================
# Structural baselines
# =============================================================================

class SSIMLoss(nn.Module):
    """
    SSIM Loss — structural similarity as training objective.
    
    L = (1 - SSIM(pred, clean)) / 2
    
    Patch-based structural similarity. Different philosophy from pixel-wise
    MSE/L1. May affect brightness bias differently.
    
    Ref: Wang et al., "Image Quality Assessment: From Error Visibility to
    Structural Similarity," IEEE TIP, 2004.
    """
    
    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2
        sigma = 1.5
        gauss = torch.exp(-torch.arange(window_size).float().sub(window_size // 2).pow(2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()
        window = gauss.unsqueeze(1) * gauss.unsqueeze(0)
        self.register_buffer('window', window.unsqueeze(0).unsqueeze(0))
    
    def forward(self, pred, clean, noisy=None):
        C = pred.shape[1]
        w = self.window.expand(C, 1, self.window_size, self.window_size)
        pad = self.window_size // 2
        
        mu1 = F.conv2d(pred, w, padding=pad, groups=C)
        mu2 = F.conv2d(clean, w, padding=pad, groups=C)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(pred * pred, w, padding=pad, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(clean * clean, w, padding=pad, groups=C) - mu2_sq
        sigma12 = F.conv2d(pred * clean, w, padding=pad, groups=C) - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)) / (
            (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2) + 1e-8
        )
        ssim_val = ssim_map.mean()
        loss = (1.0 - ssim_val) / 2.0
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}


# =============================================================================
# Experiment 1-1: VST-based Methods
# =============================================================================


class MSSSIMLoss(nn.Module):
    """
    MS-SSIM Loss — 1 - MS_SSIM(pred, clean).
    
    Multi-scale structural similarity. Strong baseline for perceptual quality.
    Ref: Zhao et al. 2017; Wang et al. 2003.
    """
    
    def __init__(self, weights=None, levels=5):
        super().__init__()
        self.weights = weights
        self.levels = levels
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2
        sigma = 1.5
        window_size = 11
        gauss = torch.exp(-torch.arange(window_size).float().sub(window_size // 2).pow(2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()
        window = gauss.unsqueeze(1) * gauss.unsqueeze(0)
        self.register_buffer('window', window.unsqueeze(0).unsqueeze(0))
    
    def _ssim_one(self, pred, clean, C):
        w = self.window.expand(C, 1, self.window.size(-2), self.window.size(-1))
        pad = self.window.size(-1) // 2
        mu1 = F.conv2d(pred, w, padding=pad, groups=C)
        mu2 = F.conv2d(clean, w, padding=pad, groups=C)
        mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv2d(pred * pred, w, padding=pad, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(clean * clean, w, padding=pad, groups=C) - mu2_sq
        sigma12 = F.conv2d(pred * clean, w, padding=pad, groups=C) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)) / (
            (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2) + 1e-8
        )
        return ssim_map.mean(), mu1, mu2
    
    def forward(self, pred, clean, noisy=None):
        C = pred.shape[1]
        weights = self.weights if self.weights is not None else torch.ones(self.levels, device=pred.device) / self.levels
        msssim = 1.0
        p, c = pred, clean
        for i in range(self.levels):
            ssim_val, _, _ = self._ssim_one(p, c, C)
            msssim = msssim * (ssim_val ** weights[i])
            if i < self.levels - 1:
                p = F.avg_pool2d(p, 2)
                c = F.avg_pool2d(c, 2)
        loss = 1.0 - msssim
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}



# =============================================================================
# Frequency-domain baselines
# =============================================================================

class FFTLoss(nn.Module):
    """
    FFT Loss — L2 in frequency domain (uniform weighting).
    
    L = mean( |FFT(pred) - FFT(clean)|² )
    
    Unlike FocalFrequencyLoss, treats all frequencies equally.
    NTIRE 2024 winner used L1 + 0.1*FFT.
    """
    
    def forward(self, pred, clean, noisy=None):
        fft_pred = torch.fft.fft2(pred, norm='ortho')
        fft_clean = torch.fft.fft2(clean, norm='ortho')
        diff = (fft_pred - fft_clean).abs().pow(2)
        loss = diff.mean()
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}



class L1FFTLoss(nn.Module):
    """
    L1 + FFT — NTIRE 2024 real-world denoising winner combination.
    
    L = L1(pred, clean) + λ * L2_FFT(pred, clean)
    Default λ=0.1 per NTIRE 2024.
    """
    
    def __init__(self, lambda_fft: float = 0.1):
        super().__init__()
        self.lambda_fft = lambda_fft
    
    def forward(self, pred, clean, noisy=None):
        l1 = F.l1_loss(pred, clean)
        fft_pred = torch.fft.fft2(pred, norm='ortho')
        fft_clean = torch.fft.fft2(clean, norm='ortho')
        fft_loss = (fft_pred - fft_clean).abs().pow(2).mean()
        loss = l1 + self.lambda_fft * fft_loss
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean), 'l1': l1, 'fft': fft_loss}


# =============================================================================
# Guided Frequency Loss (GFL) — Benjdira+ 2023
# =============================================================================

def _laplacian_pyramid_level1(x: torch.Tensor) -> torch.Tensor:
    """Laplacian Pyramid depth 1: h0 = I0 - upsample(downsample(I0)).
    Returns high-frequency residual at original resolution."""
    # Gaussian blur + downsample
    down = F.avg_pool2d(x, 2, stride=2)
    up = F.interpolate(down, size=x.shape[2:], mode='bilinear', align_corners=False)
    return x - up


def _highpass_fft(x: torch.Tensor, cutoff_ratio: float = 0.25) -> torch.Tensor:
    """High-pass filter in frequency domain. Zero out frequencies with radius < cutoff.
    cutoff_ratio: fraction of max radius to keep (0.25 = keep outer 75% of spectrum)."""
    B, C, H, W = x.shape
    fft_x = torch.fft.fft2(x, norm='ortho')
    fft_x = torch.fft.fftshift(fft_x, dim=(-2, -1))
    cy, cx = H // 2, W // 2
    y = torch.arange(H, device=x.device, dtype=torch.float32) - cy
    x_coord = torch.arange(W, device=x.device, dtype=torch.float32) - cx
    yy, xx = torch.meshgrid(y, x_coord, indexing='ij')
    r = torch.sqrt(yy ** 2 + xx ** 2)
    max_r = min(cy, cx)
    thresh = max_r * cutoff_ratio
    mask = (r > thresh).float().unsqueeze(0).unsqueeze(0)
    fft_high = fft_x * mask
    fft_high = torch.fft.ifftshift(fft_high, dim=(-2, -1))
    out = torch.fft.ifft2(fft_high, norm='ortho').real
    return out


class GuidedFrequencyLoss(nn.Module):
    """
    Guided Frequency Loss (GFL) — balances spatial and frequency learning.
    
    GFL = sqrt(ChC + ΠC + ΘC)
    - ChC: Charbonnier component (spatial) = mean((pred-clean)²) + ε²
    - ΠC: Laplacian Pyramid (depth 1) = mean((Π_pred - Π_clean)²)
    - ΘC: Gradual Frequency (high-pass) = mean((Θ_pred - Θ_clean)²)
    
    From: Benjdira et al., "Guided Frequency Loss for Image Restoration",
          arXiv:2309.15563, 2023
    """
    
    def __init__(self, epsilon: float = 1e-3, highpass_cutoff: float = 0.25):
        super().__init__()
        self.epsilon = epsilon
        self.highpass_cutoff = highpass_cutoff
    
    def forward(self, pred, clean, noisy=None):
        # ChC: spatial Charbonnier component
        diff_sq = (pred - clean).pow(2).mean()
        ch_c = diff_sq + self.epsilon ** 2
        
        # ΠC: Laplacian Pyramid (depth 1)
        lap_pred = _laplacian_pyramid_level1(pred)
        lap_clean = _laplacian_pyramid_level1(clean)
        pi_c = (lap_pred - lap_clean).pow(2).mean()
        
        # ΘC: High-pass frequency component
        hp_pred = _highpass_fft(pred, self.highpass_cutoff)
        hp_clean = _highpass_fft(clean, self.highpass_cutoff)
        theta_c = (hp_pred - hp_clean).pow(2).mean()
        
        loss = torch.sqrt(ch_c + pi_c + theta_c)
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}


# =============================================================================
# VGG Perceptual Loss — Johnson+ ECCV 2016
# =============================================================================


class FocalFrequencyLoss(nn.Module):
    """
    Focal Frequency Loss — focuses on hard frequencies.
    
    L = mean( |FFT(pred) - FFT(clean)|² * w )
    where w ∝ |FFT(pred) - FFT(clean)|^alpha (focal weighting in freq domain)
    
    From: Jiang et al., "Focal Frequency Loss for Image Reconstruction
          and Synthesis", ICCV 2021
    """
    
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, pred, clean, noisy=None):
        # FFT of each channel
        B, C, H, W = pred.shape
        
        fft_pred = torch.fft.fft2(pred, norm='ortho')
        fft_clean = torch.fft.fft2(clean, norm='ortho')
        
        diff = (fft_pred - fft_clean).abs()
        
        # Focal weight
        weight = diff.detach() ** self.alpha
        weight = weight / (weight.mean() + 1e-8)
        
        loss = (weight * diff ** 2).mean()
        
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}


# =============================================================================
# Modern Losses: Frequency-domain, Perceptual, Edge/Gradient
# (2024-2026 NTIRE / image restoration trends)
# =============================================================================

def _haar_dwt2d(x: torch.Tensor) -> torch.Tensor:
    """Haar 2D DWT: x [B,C,H,W] -> [B,4C,H/2,W/2] (LL,LH,HL,HH per channel)."""
    B, C, H, W = x.shape
    # Haar filters (normalized)
    # LL: low-low, LH: low-high, HL: high-low, HH: high-high
    f_ll = torch.tensor([[1, 1], [1, 1]], dtype=x.dtype, device=x.device) / 2.0
    f_lh = torch.tensor([[1, -1], [1, -1]], dtype=x.dtype, device=x.device) / 2.0
    f_hl = torch.tensor([[1, 1], [-1, -1]], dtype=x.dtype, device=x.device) / 2.0
    f_hh = torch.tensor([[1, -1], [-1, 1]], dtype=x.dtype, device=x.device) / 2.0
    # [4, 1, 2, 2] for groups=C
    kernel = torch.stack([f_ll, f_lh, f_hl, f_hh], dim=0).unsqueeze(1)  # [4,1,2,2]
    kernel = kernel.repeat(C, 1, 1, 1)  # [4C,1,2,2]
    out = F.conv2d(x, kernel, stride=2, groups=C)  # [B,4C,H/2,W/2]
    return out



# =============================================================================
# Reweighting & mining baselines
# =============================================================================

class PixelFocalLoss(nn.Module):
    """
    Pixel-wise Focal Loss adapted for regression.
    
    L = mean( |pred - clean|^gamma * (pred - clean)² )
    
    Focuses on pixels with high error. For signal-dependent noise,
    bright regions naturally have higher error → this WORSENS bias.
    
    From: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """
    
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
    
    def forward(self, pred, clean, noisy=None):
        error = (pred - clean).abs()
        focal_weight = error.detach() ** self.gamma
        focal_weight = focal_weight / (focal_weight.mean() + 1e-8)
        
        loss = (focal_weight * (pred - clean) ** 2).mean()
        
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}


class OHEMLoss(nn.Module):
    """
    Online Hard Example Mining — patch-level.
    
    Selects top-K% patches with highest loss for backpropagation.
    For signal-dependent noise, high-loss patches tend to be bright.
    
    From: Shrivastava et al., "Training Region-based Object Detectors 
          with Online Hard Example Mining", CVPR 2016
    """
    
    def __init__(self, top_k_ratio: float = 0.3, patch_size: int = 16):
        super().__init__()
        self.top_k_ratio = top_k_ratio
        self.patch_size = patch_size
    
    def forward(self, pred, clean, noisy=None):
        B, C, H, W = pred.shape
        ps = self.patch_size
        
        # Unfold into patches
        mse_map = (pred - clean) ** 2
        # Average MSE per patch
        patches = F.avg_pool2d(mse_map, ps, stride=ps)  # [B, C, H//ps, W//ps]
        patch_losses = patches.mean(dim=1).view(B, -1)  # [B, num_patches]
        
        # Top-K selection
        num_patches = patch_losses.shape[1]
        k = max(1, int(num_patches * self.top_k_ratio))
        topk_vals, topk_idx = torch.topk(patch_losses, k, dim=1)
        
        # Create mask
        mask = torch.zeros_like(patch_losses)
        mask.scatter_(1, topk_idx, 1.0)
        
        # Reshape mask back to spatial dims
        h_patches = H // ps
        w_patches = W // ps
        mask_2d = mask.view(B, 1, h_patches, w_patches)
        mask_full = F.interpolate(mask_2d, size=(H, W), mode='nearest')
        mask_full = mask_full.expand_as(pred)
        
        # Weighted MSE (only hard patches)
        loss = (mask_full * mse_map).sum() / (mask_full.sum() + 1e-8)
        
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}


class UncertaintyWeightedMSE(nn.Module):
    """
    Learned pixel-wise uncertainty weighting.
    
    L = mean( (pred - clean)² / (2*s²) + 0.5*log(s²) )
    
    Where s² is a learned per-pixel uncertainty map.
    In principle this should learn to upweight dark regions,
    but in practice it learns to predict noise level → still biased.
    
    From: Kendall & Gal, "What Uncertainties Do We Need in Bayesian
          Deep Learning?", NeurIPS 2017
    
    Note: This requires the model to output an extra channel for uncertainty.
    We implement it as a post-hoc learned map.
    """
    
    def __init__(self, in_channels: int = 3):
        super().__init__()
        # Small network to predict pixel-wise log-variance
        self.uncertainty_net = nn.Sequential(
            nn.Conv2d(in_channels * 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),  # log(s²) per pixel
        )
    
    def forward(self, pred, clean, noisy=None):
        if noisy is None:
            noisy = pred
        
        # Predict uncertainty from (noisy, pred) pair
        log_var = self.uncertainty_net(torch.cat([noisy, pred], dim=1))
        
        # Heteroscedastic loss
        mse_map = (pred - clean) ** 2
        if mse_map.shape[1] > 1:
            mse_per_pixel = mse_map.mean(dim=1, keepdim=True)
        else:
            mse_per_pixel = mse_map
        
        precision = torch.exp(-log_var)
        loss = (precision * mse_per_pixel + log_var).mean()
        
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean),
                      'log_var_mean': log_var.mean()}



class InverseVarianceWeightedMSE(nn.Module):
    """
    Per-pixel inverse-variance weighted MSE (ablation baseline).

    The "obvious" fix: divide MSE by the (parametric) noise variance. Equalizes
    gradient magnitude but, unlike BBRD, has no group-level normalization or DRO,
    so it cannot track which brightness band is currently worst.

    L = mean( (pred - clean)² / σ²(x) ),   σ²(x) = alpha * x + beta
    """
    
    def __init__(self, noise_alpha: float = 1.0, noise_beta: float = 0.0):
        super().__init__()
        self.noise_alpha = noise_alpha
        self.noise_beta = noise_beta
    
    def _to_gray(self, x):
        if x.shape[1] == 3:
            w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
            return (x * w.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        return x
    
    def forward(self, pred, clean, noisy=None):
        gray = self._to_gray(clean)
        local_mean = F.avg_pool2d(gray, 7, stride=1, padding=3).clamp(min=1e-6)
        variance = (self.noise_alpha * local_mean + self.noise_beta).clamp(min=1e-6)
        
        mse_map = (pred - clean) ** 2
        if mse_map.shape[1] > 1:
            mse_per_pixel = mse_map.mean(dim=1, keepdim=True)
        else:
            mse_per_pixel = mse_map
        
        weighted = mse_per_pixel / variance
        loss = weighted.mean()
        
        return loss, {'total': loss, 'mse': F.mse_loss(pred, clean)}




# =============================================================================
# BBRD: Brightness Bias-Robust Denoising (ours)
# =============================================================================

class BBRDLoss(nn.Module):
    r"""
    Brightness Bias-Robust Denoising loss (ECCV 2026).

    A drop-in replacement for MSE that corrects brightness bias in three steps:

      1. **Brightness bands.** Partition pixels by a smoothed luminance map into
         K bands. Edges are data-driven (GMM + BIC, set via
         ``set_precomputed_edges``); soft Gaussian assignment ``phi_ik`` avoids
         gradient discontinuities at band boundaries.
      2. **Empirical noise normalization.** Normalize per-band error by the
         empirical per-band noise variance estimated from the noisy/clean pair,
         ``R_k = MSE_k / sigma_k^2`` (no parametric noise model needed). This is
         the step that turns reweighting from a bias-amplifier into a corrector:
         without it, DRO upweights bright (high-raw-loss) bands and worsens the bias.
      3. **Softmax Group-DRO.** Dynamically upweight whichever band is currently
         worst on the noise-corrected scale:
         ``L = sum_k w_k R_k,  w_k = softmax(eta * R_k)``.

    Zero additional parameters and zero inference cost: band assignment and DRO
    weights are training-only; the deployed model is identical to one trained
    with vanilla MSE.

    Args:
        n_bands: number of brightness bands K (overridden by precomputed edges).
        eta: DRO temperature. eta->0 is uniform (normalized MSE); eta->inf is the
            hard worst-band minimax. Paper uses eta=5.
        band_type: 'gaussian' (soft phi_ik, paper default) or 'discrete' (hard bins).
        gaussian_sigma: sigma_g for the Gaussian soft assignment (paper: 0.05).
        norm_type: 'sigma2' (R_k = MSE_k / sigma_k^2), 'sigma', or 'none'.
        use_empirical_var: estimate sigma_k^2 from (noisy-clean)^2 per band. If
            False (or noisy is None), uses the parametric model sigma^2 = a*I + b.
        noise_alpha, noise_beta: parametric noise model (used only when
            use_empirical_var is False).
        smooth_kernel: window of the luminance AvgPool (paper: 7).
        band_from: 'clean' (paper) or 'noisy' — which image defines the bands.
        adaptive_bands: if True (and no precomputed edges), use per-batch quantile
            edges instead of the fixed fallback.
        eps: floor on sigma_k^2 for numerical stability.
    """

    def __init__(
        self,
        n_bands: int = 5,
        eta: float = 5.0,
        band_type: str = 'gaussian',
        gaussian_sigma: float = 0.05,
        norm_type: str = 'sigma2',
        use_empirical_var: bool = True,
        noise_alpha: float = 0.02,
        noise_beta: float = 0.001,
        smooth_kernel: int = 7,
        band_from: str = 'clean',
        adaptive_bands: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n_bands = n_bands
        self.eta = eta
        self.band_type = band_type.lower()
        self.gaussian_sigma = gaussian_sigma
        self.norm_type = norm_type
        self.use_empirical_var = use_empirical_var
        self.noise_alpha = noise_alpha
        self.noise_beta = noise_beta
        self.smooth_kernel = smooth_kernel
        self.band_from = band_from
        self.adaptive_bands = adaptive_bands
        self.eps = eps
        self._current_epoch = 0
        # Fallback fixed edges (K=5) when no GMM edges are set.
        self.register_buffer('band_edges', torch.tensor([0.0, 0.1, 0.2, 0.3, 0.5, 1.01]))
        self._precomputed_edges = None
        self._precomputed_sigma2 = None  # fixed per-band noise variance (paper)

    def set_epoch(self, epoch: int):
        self._current_epoch = epoch

    def set_precomputed_edges(self, edges):
        """Install data-driven (e.g. GMM) band edges [0, e1, ..., 1.01]."""
        if not isinstance(edges, torch.Tensor):
            edges = torch.tensor(edges, dtype=torch.float32)
        self.n_bands = edges.numel() - 1
        self._precomputed_edges = edges

    def set_precomputed_sigma2(self, sigma2):
        """Install fixed per-band empirical noise variance sigma_k^2 (length K)."""
        if not isinstance(sigma2, torch.Tensor):
            sigma2 = torch.tensor(sigma2, dtype=torch.float32)
        self._precomputed_sigma2 = sigma2.float()

    def _to_gray(self, x):
        if x.shape[1] == 3:
            w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
            return (x * w.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        return x

    def _get_brightness(self, x):
        gray = self._to_gray(x)
        pad = self.smooth_kernel // 2
        padded = F.pad(gray, [pad] * 4, mode='reflect')
        return F.avg_pool2d(padded, self.smooth_kernel, stride=1).clamp(0, 1)

    def _compute_adaptive_edges(self, brightness):
        flat = brightness.reshape(-1)
        valid = flat[flat > 0.01]
        if valid.numel() < 100:
            valid = flat
        q = torch.linspace(0, 1, self.n_bands + 1, device=brightness.device)
        edges = torch.quantile(valid, q)
        edges[0], edges[-1] = 0.0, 1.01
        return edges

    def _edges(self, brightness):
        if self._precomputed_edges is not None:
            return self._precomputed_edges.to(brightness.device)
        if self.adaptive_bands:
            return self._compute_adaptive_edges(brightness)
        return self.band_edges.to(brightness.device)

    def _phi_k(self, brightness, edges, centers, k):
        """Per-band membership map phi_ik: Gaussian soft weights, or a hard bin."""
        K = edges.numel() - 1
        if self.band_type == 'gaussian':
            # Eq. (phi): phi_ik = exp(-(I_i - c_k)^2 / (2 sigma_g^2)), unnormalized.
            return torch.exp(-(brightness - centers[k]).pow(2)
                             / (2.0 * self.gaussian_sigma ** 2))
        lo, hi = edges[k], edges[k + 1]
        upper = (brightness <= hi) if k == K - 1 else (brightness < hi)
        return ((brightness >= lo) & upper).float()

    @torch.no_grad()
    def compute_sigma2_from_loader(self, loader, device='cpu', max_batches=None):
        """Estimate FIXED per-band empirical noise variance over the training set
        (paper: precomputed once before training, held fixed):

            sigma_k^2 = sum_i phi_ik (x_i - y_i)^2 / sum_i phi_ik     (x=noisy, y=clean)

        Installs the result via set_precomputed_sigma2 and returns it. Requires
        band edges to be fixed (set GMM edges first); not meaningful with
        per-batch adaptive_bands.
        """
        num = den = None
        for bi, batch in enumerate(loader):
            clean = batch['clean'].to(device).float()
            noisy = batch['noisy'].to(device).float()
            src = noisy if (self.band_from == 'noisy') else clean
            brightness = self._get_brightness(src)
            edges = self._edges(brightness)
            centers = 0.5 * (edges[:-1] + edges[1:])
            K = edges.numel() - 1
            res = (noisy - clean)
            if res.shape[1] > 1:
                res = res.mean(dim=1, keepdim=True)
            res_sq = res.pow(2)
            if num is None:
                num = torch.zeros(K, device=device)
                den = torch.zeros(K, device=device)
            for k in range(K):
                phi = self._phi_k(brightness, edges, centers, k)
                num[k] += (phi * res_sq).sum()
                den[k] += phi.sum()
            if max_batches and bi + 1 >= max_batches:
                break
        sigma2 = (num / den.clamp(min=1e-8)).clamp(min=self.eps)
        self.set_precomputed_sigma2(sigma2.cpu())
        return sigma2

    def forward(self, pred, clean, noisy=None):
        details = {}
        # Empirical normalization needs fp32 (small dark-band sigma^2 underflows in fp16).
        if self.use_empirical_var:
            pred, clean = pred.float(), clean.float()
            noisy = noisy.float() if noisy is not None else None

        mse_map = (pred - clean).pow(2)
        if mse_map.shape[1] > 1:
            mse_map = mse_map.mean(dim=1, keepdim=True)

        band_src = noisy if (self.band_from == 'noisy' and noisy is not None) else clean
        brightness = self._get_brightness(band_src)

        res_sq = None
        if self.use_empirical_var and noisy is not None:
            res = (noisy - clean)
            if res.shape[1] > 1:
                res = res.mean(dim=1, keepdim=True)
            res_sq = res.pow(2)

        edges = self._edges(brightness)
        K = edges.numel() - 1
        centers = 0.5 * (edges[:-1] + edges[1:])

        sigma2_fixed = (self._precomputed_sigma2.to(pred.device)
                        if self._precomputed_sigma2 is not None else None)

        band_R, band_w = [], []
        for k in range(K):
            phi = self._phi_k(brightness, edges, centers, k)
            denom = phi.sum()
            if denom <= 10.0:
                band_R.append(torch.zeros((), device=pred.device))
                band_w.append(torch.zeros((), device=pred.device))
                continue

            mse_k = (phi * mse_map).sum() / denom
            # Per-band noise variance: fixed precomputed (paper) > per-batch empirical > parametric.
            if self.use_empirical_var and sigma2_fixed is not None:
                sigma2 = sigma2_fixed[k].clamp(min=self.eps)
            elif self.use_empirical_var and res_sq is not None:
                sigma2 = ((phi * res_sq).sum() / denom).clamp(min=self.eps)
            else:
                mean_I = (phi * brightness).sum() / denom
                sigma2 = (self.noise_alpha * mean_I + self.noise_beta).clamp(min=self.eps)

            if self.norm_type == 'sigma2':
                R_k = (mse_k / sigma2).clamp(max=1e3)
            elif self.norm_type == 'sigma':
                R_k = (mse_k / sigma2.sqrt()).clamp(max=1e3)
            else:
                R_k = mse_k
            band_R.append(R_k)
            band_w.append(denom)

        errors = torch.stack(band_R)
        valid = torch.stack(band_w) > 10.0
        if valid.sum() < 2:
            loss = F.mse_loss(pred, clean)
            return loss, {'total': loss, 'mse': loss}

        # Softmax Group-DRO over valid bands; Eq. (DRO).
        logits = errors.clone()
        logits[~valid] = float('-inf')
        w = F.softmax(logits * self.eta, dim=0) * valid.float()
        w = w / (w.sum() + 1e-8)
        loss = (w * errors).sum()

        valid_errors = errors[valid]
        details['total'] = loss
        details['mse'] = F.mse_loss(pred.float(), clean.float())
        details['worst_band'] = errors.argmax().detach()
        details['band_spread'] = (valid_errors.max() - valid_errors.min()).detach()
        for k in range(K):
            if valid[k]:
                details[f'band_{k}_R'] = errors[k].detach()
        return loss, details


# =============================================================================
# Registry — the losses compared in the paper (Tab. 1)
# =============================================================================

_LOSS_REGISTRY = {
    # Pixel-wise regression (mse / l1 handled inline below)
    'charbonnier': (CharbonnierLoss, {}),
    'huber': (HuberLoss, {}),
    # Structural
    'ssim': (SSIMLoss, {}),
    'msssim': (MSSSIMLoss, {}),
    # Frequency-domain
    'fft': (FFTLoss, {}),
    'l1_fft': (L1FFTLoss, {}),
    'focal_freq': (FocalFrequencyLoss, {}),
    'gfl': (GuidedFrequencyLoss, {}),
    # Reweighting & mining
    'focal': (PixelFocalLoss, {}),
    'ohem': (OHEMLoss, {}),
    'uncertainty': (UncertaintyWeightedMSE, {}),  # Heteroscedastic NLL
    'inv_variance': (InverseVarianceWeightedMSE, {}),
    # Ours
    'bbrd': (BBRDLoss, {}),
}


def _mse_loss(pred, clean, noisy=None):
    l = F.mse_loss(pred, clean)
    return l, {'total': l, 'mse': l}


def _l1_loss(pred, clean, noisy=None):
    l = F.l1_loss(pred, clean)
    return l, {'total': l, 'l1': l}


def build_loss(name: str, **kwargs):
    """Build a loss by name. Returns an nn.Module or a (pred,clean,noisy)->(loss,dict) fn."""
    name = name.lower()
    if name in ('mse', 'l2'):
        return _mse_loss
    if name in ('l1', 'mae'):
        return _l1_loss
    if name not in _LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Available: "
                         f"mse, l1, {', '.join(_LOSS_REGISTRY)}")
    cls, default = _LOSS_REGISTRY[name]
    return cls(**{**default, **kwargs})
