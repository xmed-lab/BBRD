#!/usr/bin/env python3
"""
Stratified (per-band) evaluation for denoising models.
Used by eval_sidd_b1b5_train, eval_polyu_b1b5_train, eval_stratified_all, etc.
"""
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .utils import psnr, ssim


@dataclass
class BandResult:
    label: str
    low: float
    high: float
    pixel_count: int
    raw_mse: float
    raw_psnr: float


def _to_gray(x: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] or [C,H,W] -> luminance."""
    if x.dim() == 4:
        if x.shape[1] == 3:
            w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
            return (x * w.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        return x[:, :1]
    if x.shape[0] == 3:
        w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
        return (x * w.view(3, 1, 1)).sum(dim=0, keepdim=True).unsqueeze(0)
    return x[:1].unsqueeze(0)


def evaluate_model_stratified(
    model,
    loader,
    device,
    bins=None,
    noise_type='gaussian',
    noise_sigma=25.0 / 255.0,
    noise_alpha=0.02,
    noise_beta=0.001,
    kernel=7,
):
    """
    Per-band PSNR evaluation. Uses luminance bins (7x7 avg by default).
    Returns: dict with 'bands', 'overall_psnr', 'overall_ssim', 'band_variance'.
    """
    if bins is None:
        bins = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.01)]
    model.eval()
    n_bins = len(bins)
    mse_sum = [0.0] * n_bins
    pixel_count = [0] * n_bins
    psnr_list, ssim_list = [], []

    with torch.no_grad():
        for batch in loader:
            clean = batch['clean'].to(device)
            noisy = batch['noisy'].to(device)
            pred = model(noisy).clamp(0, 1)

            for i in range(clean.shape[0]):
                psnr_list.append(psnr(pred[i:i+1], clean[i:i+1]))
                ssim_list.append(ssim(pred[i:i+1], clean[i:i+1]))

            sq_err = ((pred - clean) ** 2).mean(dim=1, keepdim=True)
            gray = _to_gray(clean)
            pad = kernel // 2
            padded = F.pad(gray, [pad] * 4, mode='reflect')
            I = F.avg_pool2d(padded, kernel, stride=1).clamp(0, 1)

            for k, (lo, hi) in enumerate(bins):
                mask = (I >= lo) & (I < hi)
                n = mask.sum().item()
                if n > 0:
                    mse_sum[k] += (sq_err * mask.float()).sum().item()
                    pixel_count[k] += n

    bands = []
    total_mse_sum = 0.0
    total_px = 0
    for k, (lo, hi) in enumerate(bins):
        n = pixel_count[k]
        mse = mse_sum[k] / n if n > 0 else 0.0
        p = 10.0 * math.log10(1.0 / (mse + 1e-10)) if mse > 1e-10 else 0.0
        bands.append(BandResult(
            label=f"{lo:.2f}-{hi:.2f}", low=lo, high=hi,
            pixel_count=n, raw_mse=mse, raw_psnr=p
        ))
        total_mse_sum += mse_sum[k]
        total_px += n

    overall_mse = total_mse_sum / total_px if total_px > 0 else 0.0
    overall_psnr = 10.0 * math.log10(1.0 / (overall_mse + 1e-10)) if overall_mse > 1e-10 else 0.0

    valid_psnrs = [b.raw_psnr for b in bands if b.pixel_count > 0]
    band_variance = float(np.var(valid_psnrs)) if len(valid_psnrs) > 1 else 0.0

    return {
        'bands': bands,
        'overall_psnr': overall_psnr,
        'overall_ssim': float(np.mean(ssim_list)) if ssim_list else 0.0,
        'band_variance': band_variance,
        'psnr_list': psnr_list,
        'ssim_list': ssim_list,
    }


def format_stratified_results(results: dict) -> str:
    """Format stratified results for logging."""
    lines = []
    for exp, r in results.items():
        if 'bands' in r:
            bands = r['bands']
            psnrs = [f"{b.raw_psnr:.2f}" for b in bands if b.pixel_count > 0]
            lines.append(f"{exp}: overall={r.get('overall_psnr', 0):.2f} bands={psnrs}")
    return "\n".join(lines)


# Common bin definitions
DEFAULT_BINS = [(0.0, 0.2), (0.2, 0.8), (0.8, 1.0)]
SIDD_5BAND_BINS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0)]
SIDD_10BAND_BINS = [(i/10, (i+1)/10) for i in range(10)]
