#!/usr/bin/env python3
"""
Evaluate a checkpoint with the paper's per-band protocol: PSNR-D (darkest band),
PSNR-B (brightest band), aggregate PSNR/SSIM, plus a full per-band breakdown.

Band thresholds follow the paper:
  SIDD : PSNR-D over [0, 0.2) , PSNR-B over [0.8, 1.0]
  PolyU: PSNR-D over [0, 0.45), PSNR-B over [0.7, 1.0]
Use --dataset {sidd,polyu} for the preset, or set --dark_hi / --bright_lo.

Example:
  CUDA_VISIBLE_DEVICES=0 python eval_per_band.py --dataset sidd \
      --backbone nafnet \
      --checkpoint outputs/bbrd_nafnet_sidd/checkpoints/best.pt \
      --dataset_root datasets/SIDD_256 --split val
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets_module.denoising_dataset import DenoisingDataset
from utils.evaluation import evaluate_model_stratified
from train_bbrd import build_backbone

PRESETS = {'sidd': (0.2, 0.8), 'polyu': (0.45, 0.7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='nafnet',
                    choices=['nafnet', 'residual_unet', 'restormer'])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--dataset_root', default='datasets/SIDD_256')
    ap.add_argument('--dataset', default='sidd', choices=['sidd', 'polyu'],
                    help='preset for PSNR-D/PSNR-B thresholds')
    ap.add_argument('--dark_hi', type=float, default=None, help='override PSNR-D upper edge')
    ap.add_argument('--bright_lo', type=float, default=None, help='override PSNR-B lower edge')
    ap.add_argument('--split', default='val')
    ap.add_argument('--in_channels', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--noise_type', default='signal_dependent',
                    choices=['gaussian', 'signal_dependent'])
    ap.add_argument('--noise_alpha', type=float, default=0.02)
    ap.add_argument('--noise_beta', type=float, default=0.001)
    args = ap.parse_args()

    dark_hi, bright_lo = PRESETS[args.dataset]
    if args.dark_hi is not None:
        dark_hi = args.dark_hi
    if args.bright_lo is not None:
        bright_lo = args.bright_lo

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = DenoisingDataset(root=args.dataset_root, split=args.split,
                          in_channels=args.in_channels, noise_type=args.noise_type,
                          noise_alpha=args.noise_alpha, noise_beta=args.noise_beta)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = build_backbone(args.backbone, in_channels=args.in_channels).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    model.eval()

    # PSNR-D / PSNR-B via a 3-bin stratification; aggregate from the same pass.
    bins = [(0.0, dark_hi), (dark_hi, bright_lo), (bright_lo, 1.01)]
    res = evaluate_model_stratified(
        model, loader, device, bins=bins, noise_type=args.noise_type,
        noise_alpha=args.noise_alpha, noise_beta=args.noise_beta)
    psnr_d = res['bands'][0].raw_psnr
    psnr_b = res['bands'][-1].raw_psnr

    # Full 5-band breakdown for context.
    fine = evaluate_model_stratified(
        model, loader, device,
        bins=[(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)],
        noise_type=args.noise_type, noise_alpha=args.noise_alpha, noise_beta=args.noise_beta)

    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Backbone: {args.backbone} | {args.dataset_root} ({args.split}) | preset={args.dataset}")
    print("=" * 50)
    print(f"  PSNR-D  [0,{dark_hi})    {psnr_d:>8.2f} dB")
    print(f"  PSNR-B  [{bright_lo},1.0]   {psnr_b:>8.2f} dB")
    print(f"  PSNR    (aggregate)    {res['overall_psnr']:>8.2f} dB")
    print(f"  SSIM    (aggregate)    {res['overall_ssim']:>8.4f}")
    print("-" * 50)
    print("  Full per-band PSNR:")
    for b in fine['bands']:
        print(f"    {b.label:<14}{b.raw_psnr:>8.2f} dB  ({b.pixel_count:,} px)")
    print("=" * 50)


if __name__ == '__main__':
    main()
