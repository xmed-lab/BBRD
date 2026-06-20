#!/usr/bin/env python3
"""
Utility functions for image quality assessment and logging.
"""

import logging
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn.functional as F


# =============================================================================
# Basic Image Quality Metrics
# =============================================================================
def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Calculate PSNR between prediction and target."""
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(data_range ** 2 / mse).item()


def ssim_skimage(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """SSIM using skimage (standard benchmark, used for PolyU verification)."""
    from skimage.metrics import structural_similarity as sk_ssim
    p = pred[0].cpu().numpy().transpose(1, 2, 0)  # [1,C,H,W] -> [H,W,C]
    t = target[0].cpu().numpy().transpose(1, 2, 0)
    ch_axis = 2 if p.shape[-1] > 1 else None
    return float(sk_ssim(p, t, data_range=data_range, channel_axis=ch_axis))


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    """Calculate SSIM between prediction and target (PyTorch impl)."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # Create Gaussian window
    sigma = 1.5
    gauss = torch.exp(-torch.arange(window_size).float().sub(window_size // 2).pow(2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    window = gauss.unsqueeze(1) * gauss.unsqueeze(0)
    window = window.unsqueeze(0).unsqueeze(0)
    
    channels = pred.shape[1]
    window = window.expand(channels, 1, window_size, window_size).to(pred.device)
    
    mu1 = F.conv2d(pred, window, padding=window_size//2, groups=channels)
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=channels)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size//2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size//2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size//2, groups=channels) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor to numpy array."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.shape[0] in [1, 3]:
        tensor = tensor.permute(1, 2, 0)
    return tensor.cpu().numpy()


# =============================================================================
# Logging
# =============================================================================
def setup_logging(results_dir: str, name: str = "training"):
    """Setup logging to file and console."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = results_dir / f"{name}.log"
    
    # Create logger
    logger = logging.getLogger('utils.utils')
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    logger.handlers = []
    
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# =============================================================================
# IQA Metrics
# =============================================================================
class IQAMetrics:
    """
    Image Quality Assessment metrics using pyiqa library.
    
    Includes:
        - LPIPS: Learned Perceptual Image Patch Similarity (lower is better)
        - ManIQA: Multi-dimension Attention Network IQA (higher is better)
        - ClipIQA: CLIP-based Image Quality Assessment (higher is better)
        - MUSIQ: Multi-scale Image Quality Transformer (higher is better)
    """
    
    def __init__(self, device: torch.device, use_iqa: bool = True):
        self.device = device
        self.use_iqa = use_iqa
        self.lpips_model = None
        self.maniqa_model = None
        self.clipiqa_model = None
        self.musiq_model = None
        self._initialized = False
        
        if use_iqa:
            self._lazy_init()
    
    def _lazy_init(self):
        """Lazy initialization to avoid slow startup."""
        if self._initialized:
            return
        
        try:
            import pyiqa
            
            print("Loading IQA metrics...")
            
            # LPIPS (Full-Reference, lower is better)
            self.lpips_model = pyiqa.create_metric('lpips', device=self.device)
            
            # No-Reference metrics (higher is better)
            self.maniqa_model = pyiqa.create_metric('maniqa', device=self.device)
            self.clipiqa_model = pyiqa.create_metric('clipiqa', device=self.device)
            self.musiq_model = pyiqa.create_metric('musiq', device=self.device)
            
            print("✓ IQA metrics initialized (LPIPS, ManIQA, ClipIQA, MUSIQ)")
            self._initialized = True
            
        except ImportError:
            print("⚠ pyiqa not installed. Run: pip install pyiqa")
            self.use_iqa = False
        except Exception as e:
            print(f"⚠ Failed to initialize IQA metrics: {e}")
            self.use_iqa = False
    
    def _prepare_input(self, tensor: torch.Tensor) -> torch.Tensor:
        """Prepare input tensor for IQA metrics."""
        if tensor.shape[1] == 1:
            tensor = tensor.repeat(1, 3, 1, 1)
        return tensor.clamp(0, 1)
    
    @torch.no_grad()
    def compute_lpips(self, pred: torch.Tensor, target: torch.Tensor) -> Optional[float]:
        """Compute LPIPS metric (lower is better)."""
        if not self.use_iqa or not self._initialized:
            self._lazy_init()
            if not self._initialized:
                return None
        try:
            pred = self._prepare_input(pred)
            target = self._prepare_input(target)
            return self.lpips_model(pred, target).mean().item()
        except Exception as e:
            print(f"⚠ LPIPS error: {e}")
            return None
    
    @torch.no_grad()
    def compute_maniqa(self, pred: torch.Tensor) -> Optional[float]:
        """Compute ManIQA metric (higher is better)."""
        if not self.use_iqa or not self._initialized:
            self._lazy_init()
            if not self._initialized:
                return None
        try:
            pred = self._prepare_input(pred)
            return self.maniqa_model(pred).mean().item()
        except Exception as e:
            print(f"⚠ ManIQA error: {e}")
            return None
    
    @torch.no_grad()
    def compute_clipiqa(self, pred: torch.Tensor) -> Optional[float]:
        """Compute ClipIQA metric (higher is better)."""
        if not self.use_iqa or not self._initialized:
            self._lazy_init()
            if not self._initialized:
                return None
        try:
            pred = self._prepare_input(pred)
            return self.clipiqa_model(pred).mean().item()
        except Exception as e:
            print(f"⚠ ClipIQA error: {e}")
            return None
    
    @torch.no_grad()
    def compute_musiq(self, pred: torch.Tensor) -> Optional[float]:
        """Compute MUSIQ metric (higher is better)."""
        if not self.use_iqa or not self._initialized:
            self._lazy_init()
            if not self._initialized:
                return None
        try:
            pred = self._prepare_input(pred)
            return self.musiq_model(pred).mean().item()
        except Exception as e:
            print(f"⚠ MUSIQ error: {e}")
            return None
    
    @torch.no_grad()
    def compute(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """
        Compute all IQA metrics.
        
        Args:
            pred: Predicted image [B, C, H, W] in [0, 1]
            target: Ground truth image [B, C, H, W] in [0, 1]
        
        Returns:
            Dict with metric values
        """
        metrics = {}
        
        lpips_val = self.compute_lpips(pred, target)
        if lpips_val is not None:
            metrics['lpips'] = lpips_val
        
        maniqa_val = self.compute_maniqa(pred)
        if maniqa_val is not None:
            metrics['maniqa'] = maniqa_val
        
        clipiqa_val = self.compute_clipiqa(pred)
        if clipiqa_val is not None:
            metrics['clipiqa'] = clipiqa_val
        
        musiq_val = self.compute_musiq(pred)
        if musiq_val is not None:
            metrics['musiq'] = musiq_val
        
        return metrics
