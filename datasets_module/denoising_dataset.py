#!/usr/bin/env python3
"""
Unified dataset classes for denoising experiments.

Supports:
1. PairedDenoisingDataset — pre-existing clean/noisy pairs (SIDD, FMDD)
2. SyntheticNoiseDataset — clean images + on-the-fly noise (CBSD68, DIV2K)
3. DenoisingDataset — unified wrapper that auto-detects dataset type

Directory structure:
    dataset_root/
    ├── train/
    │   ├── clean/    (or gt/)
    │   └── noisy/    (optional — if missing, uses synthetic noise)
    └── val/ (or test/)
        ├── clean/
        └── noisy/
"""

from pathlib import Path
from typing import Optional, Callable, Dict

import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

from .noise import add_gaussian_noise, add_signal_dependent_noise, add_uniform_noise


class PairedDenoisingDataset(Dataset):
    """
    Dataset with pre-existing clean/noisy image pairs.

    For: SIDD, FMDD, or any dataset with paired data.
    """

    def __init__(
        self,
        root: str,
        split: str = 'train',
        in_channels: int = 1,
        transform: Optional[Callable] = None,
        crop_size: int = 0,
    ):
        self.root = Path(root)
        self.in_channels = in_channels
        self.crop_size = crop_size
        self.transform = transform or transforms.ToTensor()

        # Find clean directory
        self.clean_dir = self.root / split / 'clean'
        if not self.clean_dir.exists():
            self.clean_dir = self.root / split / 'gt'

        self.noisy_dir = self.root / split / 'noisy'

        if not self.clean_dir.exists():
            raise FileNotFoundError(f"Clean dir not found: {self.clean_dir}")
        if not self.noisy_dir.exists():
            raise FileNotFoundError(f"Noisy dir not found: {self.noisy_dir}")

        self.clean_files = sorted(
            list(self.clean_dir.glob('*.png'))
            + list(self.clean_dir.glob('*.PNG'))
            + list(self.clean_dir.glob('*.jpg'))
            + list(self.clean_dir.glob('*.tif'))
        )

        if len(self.clean_files) == 0:
            raise ValueError(f"No images found in {self.clean_dir}")

    def __len__(self) -> int:
        return len(self.clean_files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        clean_path = self.clean_files[idx]
        noisy_path = self.noisy_dir / clean_path.name

        mode = 'RGB' if self.in_channels == 3 else 'L'
        clean = self.transform(Image.open(clean_path).convert(mode))
        noisy = self.transform(Image.open(noisy_path).convert(mode))

        # Random crop if specified
        if self.crop_size > 0:
            _, h, w = clean.shape
            if h >= self.crop_size and w >= self.crop_size:
                import random
                top = random.randint(0, h - self.crop_size)
                left = random.randint(0, w - self.crop_size)
                clean = clean[:, top:top + self.crop_size, left:left + self.crop_size]
                noisy = noisy[:, top:top + self.crop_size, left:left + self.crop_size]

        return {'clean': clean, 'noisy': noisy}


class SyntheticNoiseDataset(Dataset):
    """
    Dataset that adds noise on-the-fly to clean images.

    For: CBSD68, DIV2K, or any clean image collection.
    Supports both Gaussian and signal-dependent noise.

    Critical for EXP-1 (noise model comparison).
    """

    def __init__(
        self,
        root: str,
        split: str = 'train',
        in_channels: int = 3,
        noise_type: str = 'gaussian',
        noise_sigma: float = 25.0 / 255.0,
        noise_alpha: float = 0.02,
        noise_beta: float = 0.001,
        transform: Optional[Callable] = None,
        crop_size: int = 0,
    ):
        """
        Args:
            root: path to dataset (e.g., CBSD68_256/)
            split: 'train' or 'val' (if no split dirs, uses root directly)
            in_channels: 1 for grayscale, 3 for RGB
            noise_type: 'gaussian' or 'signal_dependent'
            noise_sigma: std for Gaussian noise
            noise_alpha: alpha for signal-dependent noise
            noise_beta: beta for signal-dependent noise
            crop_size: random crop size (0 = no crop)
        """
        self.root = Path(root)
        self.in_channels = in_channels
        self.noise_type = noise_type
        self.noise_sigma = noise_sigma
        self.noise_alpha = noise_alpha
        self.noise_beta = noise_beta
        self.crop_size = crop_size
        self.transform = transform or transforms.ToTensor()

        # Try split directory first, then root directly
        img_dir = self.root / split / 'clean'
        if not img_dir.exists():
            img_dir = self.root / split
        if not img_dir.exists():
            img_dir = self.root  # Flat directory (e.g., CBSD68_256/)

        self.image_files = sorted(
            list(img_dir.glob('*.png'))
            + list(img_dir.glob('*.jpg'))
            + list(img_dir.glob('*.tif'))
        )

        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {img_dir}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        mode = 'RGB' if self.in_channels == 3 else 'L'
        clean = self.transform(Image.open(self.image_files[idx]).convert(mode))

        # Random crop if specified (for variable-size training images)
        if self.crop_size > 0:
            _, h, w = clean.shape
            if h >= self.crop_size and w >= self.crop_size:
                import random
                top = random.randint(0, h - self.crop_size)
                left = random.randint(0, w - self.crop_size)
                clean = clean[:, top:top + self.crop_size, left:left + self.crop_size]
            else:
                # Resize if image is smaller than crop_size
                clean = torch.nn.functional.interpolate(
                    clean.unsqueeze(0), size=(self.crop_size, self.crop_size),
                    mode='bilinear', align_corners=False,
                ).squeeze(0)

            # Random flip augmentation
            import random
            if random.random() > 0.5:
                clean = clean.flip(-1)
            if random.random() > 0.5:
                clean = clean.flip(-2)

        if self.noise_type == 'gaussian':
            noisy = add_gaussian_noise(clean.unsqueeze(0), self.noise_sigma).squeeze(0)
        elif self.noise_type == 'signal_dependent':
            noisy = add_signal_dependent_noise(
                clean.unsqueeze(0), self.noise_alpha, self.noise_beta
            ).squeeze(0)
        elif self.noise_type == 'random_uniform':
            noisy = add_uniform_noise(clean.unsqueeze(0), self.noise_sigma).squeeze(0)
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        return {'clean': clean, 'noisy': noisy}


def DenoisingDataset(
    root: str,
    split: str = 'train',
    in_channels: int = 1,
    noise_type: str = 'gaussian',
    noise_sigma: float = 25.0 / 255.0,
    noise_alpha: float = 0.02,
    noise_beta: float = 0.001,
    transform: Optional[Callable] = None,
    crop_size: int = 0,
) -> Dataset:
    """
    Unified factory: auto-detects paired vs synthetic dataset.

    If root/split/noisy/ exists → PairedDenoisingDataset
    Otherwise → SyntheticNoiseDataset
    """
    noisy_dir = Path(root) / split / 'noisy'
    if noisy_dir.exists():
        return PairedDenoisingDataset(root, split, in_channels, transform, crop_size=crop_size)
    else:
        return SyntheticNoiseDataset(
            root, split, in_channels, noise_type,
            noise_sigma, noise_alpha, noise_beta, transform,
            crop_size=crop_size,
        )
