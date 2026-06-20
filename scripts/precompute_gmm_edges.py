#!/usr/bin/env python3
"""
Precompute GMM brightness-band edges for a dataset and cache them to .npy.

Optional: training (train_bbrd.py --bbrd_gmm) computes and caches edges on the
fly, so this script is only needed if you want to precompute once before
launching several runs in parallel (avoids redundant GMM fitting / disk I/O).

Example:
  python scripts/precompute_gmm_edges.py --dataset_root datasets/SIDD_256 --k_max 5
  python scripts/precompute_gmm_edges.py --dataset_root datasets/PolyU_256 --k_max 3
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets_module.denoising_dataset import DenoisingDataset
from utils.gmm_bands import compute_gmm_edges_from_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True)
    ap.add_argument('--in_channels', type=int, default=3)
    ap.add_argument('--k_max', type=int, default=5,
                    help='cap BIC band count to [3, k_max] (None for full BIC)')
    ap.add_argument('--output_dir', default='outputs')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    cache_dir = Path(args.output_dir) / 'caches'
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds_name = Path(args.dataset_root).name
    suffix = f"kmax{args.k_max}" if args.k_max else "bic"
    cache_path = cache_dir / f'{ds_name}_gmm_{suffix}_edges.npy'
    if cache_path.exists():
        print(f"Cache exists: {cache_path}  edges={np.load(cache_path).tolist()}")
        return

    ds = DenoisingDataset(root=args.dataset_root, split='train',
                          in_channels=args.in_channels, noise_type='signal_dependent')
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    n_bands, edges = compute_gmm_edges_from_loader(
        loader, in_channels=args.in_channels, kernel=7,
        max_pixels=3_000_000, max_per_image=10_000, k_range=(3, 9),
        k_fixed=None, k_max=args.k_max, min_frac=0.06, random_state=args.seed,
    )
    np.save(cache_path, edges.numpy())
    print(f"Saved {cache_path}  (K={n_bands})  edges={[round(e,4) for e in edges.tolist()]}")


if __name__ == '__main__':
    main()
