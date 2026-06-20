#!/usr/bin/env python3
"""
Brightness-Balanced Sampler & Dark Region Augmentation.

Addresses brightness bias at the DATA level:
1. BrightnessBalancedSampler: ensures each batch has equal representation
   of dark/mid/bright patches
2. BrightnessAugTransform: randomly shifts brightness during training
   to give the model more practice with underrepresented brightness levels
"""

import torch
import numpy as np
from torch.utils.data import Sampler, Dataset
from PIL import Image
from pathlib import Path
from typing import List, Optional, Iterator
import random


class BrightnessBalancedSampler(Sampler):
    """
    Stratified sampler that ensures balanced brightness distribution per epoch.
    
    Pre-computes mean brightness for each image, assigns to bands,
    then samples equally from each band per epoch.
    
    This directly addresses brightness bias at the data level:
    if the dataset has fewer dark images, this sampler oversamples them.
    """
    
    def __init__(
        self,
        dataset: Dataset,
        n_bands: int = 3,
        samples_per_epoch: Optional[int] = None,
        precompute_cache: Optional[str] = None,
    ):
        """
        Args:
            dataset: the denoising dataset
            n_bands: number of brightness bands (default 3: dark/mid/bright)
            samples_per_epoch: total samples per epoch (default: len(dataset))
            precompute_cache: path to cache brightness values (speeds up restart)
        """
        self.dataset = dataset
        self.n_bands = n_bands
        self.samples_per_epoch = samples_per_epoch or len(dataset)
        
        # Pre-compute brightness for each image
        self.brightness = self._compute_brightness(precompute_cache)
        
        # Assign images to bands
        boundaries = np.linspace(0, 1, n_bands + 1)
        self.band_indices = [[] for _ in range(n_bands)]
        
        for idx, b in enumerate(self.brightness):
            for band_id in range(n_bands):
                lo, hi = boundaries[band_id], boundaries[band_id + 1]
                if band_id == n_bands - 1:
                    if lo <= b <= hi:
                        self.band_indices[band_id].append(idx)
                        break
                else:
                    if lo <= b < hi:
                        self.band_indices[band_id].append(idx)
                        break
        
        # Report distribution
        for i, indices in enumerate(self.band_indices):
            lo, hi = boundaries[i], boundaries[i + 1]
            print(f"  Band {i} [{lo:.2f}-{hi:.2f}]: {len(indices)} images "
                  f"({100*len(indices)/len(dataset):.1f}%)")
    
    def _compute_brightness(self, cache_path: Optional[str] = None) -> np.ndarray:
        """Compute mean brightness for each image in dataset."""
        if cache_path and Path(cache_path).exists():
            print(f"  Loading brightness cache from {cache_path}")
            return np.load(cache_path)
        
        print(f"  Computing brightness for {len(self.dataset)} images...")
        brightness = np.zeros(len(self.dataset))
        
        for idx in range(len(self.dataset)):
            sample = self.dataset[idx]
            clean = sample['clean']  # [C, H, W] tensor in [0, 1]
            brightness[idx] = clean.mean().item()
        
        if cache_path:
            np.save(cache_path, brightness)
            print(f"  Saved brightness cache to {cache_path}")
        
        return brightness
    
    def __iter__(self) -> Iterator[int]:
        """Generate balanced indices: equal samples from each band."""
        samples_per_band = self.samples_per_epoch // self.n_bands
        
        indices = []
        for band_id in range(self.n_bands):
            band_pool = self.band_indices[band_id]
            if len(band_pool) == 0:
                continue
            # Oversample if needed (with replacement)
            if len(band_pool) >= samples_per_band:
                band_samples = random.sample(band_pool, samples_per_band)
            else:
                # Oversample: repeat + random sample remainder
                repeats = samples_per_band // len(band_pool)
                remainder = samples_per_band % len(band_pool)
                band_samples = band_pool * repeats + random.sample(band_pool, remainder)
            indices.extend(band_samples)
        
        # Shuffle all indices together
        random.shuffle(indices)
        return iter(indices)
    
    def __len__(self) -> int:
        return self.samples_per_epoch


class BrightnessAugTransform:
    """
    Brightness augmentation for denoising training.
    
    Randomly adjusts brightness via gamma correction, then re-generates
    signal-dependent noise appropriate for the new brightness level.
    
    This forces the model to practice denoising at all brightness levels,
    even if the original dataset is brightness-imbalanced.
    """
    
    def __init__(
        self,
        gamma_range: tuple = (0.4, 2.5),
        prob: float = 0.5,
        noise_alpha: float = 0.02,
        noise_beta: float = 0.001,
    ):
        """
        Args:
            gamma_range: (min_gamma, max_gamma) for random gamma correction
            prob: probability of applying augmentation
            noise_alpha: shot noise parameter for re-noising
            noise_beta: read noise parameter for re-noising
        """
        self.gamma_range = gamma_range
        self.prob = prob
        self.noise_alpha = noise_alpha
        self.noise_beta = noise_beta
    
    def __call__(self, clean: torch.Tensor, noisy: torch.Tensor):
        """
        Args:
            clean: [C, H, W] clean image tensor in [0, 1]
            noisy: [C, H, W] noisy image tensor
        Returns:
            clean_aug, noisy_aug: augmented pair
        """
        if random.random() > self.prob:
            return clean, noisy
        
        # Random gamma
        gamma = random.uniform(*self.gamma_range)
        
        # Apply gamma to clean image
        clean_aug = clean.clamp(1e-6, 1.0).pow(gamma).clamp(0, 1)
        
        # Re-generate signal-dependent noise for new brightness
        # σ²(x) = α * x + β
        variance = self.noise_alpha * clean_aug + self.noise_beta
        std = variance.clamp(min=1e-8).sqrt()
        noise = torch.randn_like(clean_aug) * std
        noisy_aug = (clean_aug + noise).clamp(0, 1)
        
        return clean_aug, noisy_aug


class BalancedDenoisingDataset(Dataset):
    """
    Wrapper dataset that applies brightness augmentation on-the-fly.
    
    Wraps an existing denoising dataset and optionally applies
    BrightnessAugTransform to each sample.
    """
    
    def __init__(
        self,
        base_dataset: Dataset,
        brightness_aug: Optional[BrightnessAugTransform] = None,
    ):
        self.base_dataset = base_dataset
        self.brightness_aug = brightness_aug
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        sample = self.base_dataset[idx]
        clean = sample['clean']
        noisy = sample['noisy']
        
        if self.brightness_aug is not None:
            clean, noisy = self.brightness_aug(clean, noisy)
        
        return {'clean': clean, 'noisy': noisy}
