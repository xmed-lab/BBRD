#!/usr/bin/env python3
"""
Train a denoiser with Brightness Bias-Robust Denoising (BBRD) loss, or any of
the paper's baseline losses, on a paired denoising dataset (e.g. SIDD, PolyU).

BBRD is a drop-in MSE replacement (zero params, zero inference cost) that:
  1) partitions pixels into brightness bands (data-driven GMM edges),
  2) normalizes per-band error by empirical per-band noise variance, and
  3) applies softmax Group-DRO to upweight the currently-worst band.

Examples
--------
# BBRD on NAFNet / SIDD with GMM bands (BIC capped at K=5) + empirical variance
CUDA_VISIBLE_DEVICES=0 python train_bbrd.py \
    --loss bbrd --backbone nafnet \
    --dataset_root datasets/SIDD_256 \
    --bbrd_gmm --bbrd_gmm_k_max 5 \
    --band_type gaussian --eta 5.0 \
    --exp_name bbrd_nafnet_sidd

# MSE baseline (identical settings, for the per-band comparison)
CUDA_VISIBLE_DEVICES=0 python train_bbrd.py \
    --loss mse --backbone nafnet \
    --dataset_root datasets/SIDD_256 --exp_name mse_nafnet_sidd

Any paper baseline also works via --loss {l1,charbonnier,huber,ssim,msssim,fft,
l1_fft,focal_freq,gfl,focal,ohem,uncertainty,inv_variance}.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets_module.denoising_dataset import DenoisingDataset
from comparison_losses import build_loss, BBRDLoss
from utils.utils import psnr, ssim, setup_logging
from utils.gmm_bands import compute_gmm_edges_from_loader

try:
    from utils.evaluation import evaluate_model_stratified, format_stratified_results
    HAS_STRATIFIED = True
except ImportError:
    HAS_STRATIFIED = False


def build_backbone(name: str, in_channels: int = 3) -> torch.nn.Module:
    name = name.lower()
    if name == 'nafnet':
        from models.nafnet import NAFNet
        return NAFNet(img_channel=in_channels, width=32)
    if name == 'residual_unet':
        from models.residual_unet import ResidualUNet
        return ResidualUNet(in_channels=in_channels, base_dim=64)
    if name == 'restormer':
        from models.restormer import Restormer
        return Restormer(inp_channels=in_channels, out_channels=in_channels, dim=48)
    raise ValueError(f"Unknown backbone: {name}. Available: nafnet, residual_unet, restormer")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def maybe_set_gmm_edges(loss_fn, train_ds, args, logger):
    """Compute (and cache) data-driven GMM band edges and install them on the loss."""
    if not (args.bbrd_gmm and hasattr(loss_fn, 'set_precomputed_edges')):
        return None
    cache_dir = Path(args.output_dir) / 'caches'
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds_name = Path(args.dataset_root).name
    suffix = f"kmax{args.bbrd_gmm_k_max}" if args.bbrd_gmm_k_max else "bic"
    cache_path = cache_dir / f'{ds_name}_gmm_{suffix}_edges.npy'

    if cache_path.exists():
        edges = torch.tensor(np.load(cache_path), dtype=torch.float32)
        logger.info(f"GMM band edges (cached, K={edges.numel()-1}): "
                    f"{[f'{e:.4f}' for e in edges.tolist()]}")
    else:
        logger.info("Precomputing GMM band edges from training set...")
        tmp_loader = DataLoader(train_ds, batch_size=16, shuffle=False, num_workers=0)
        _, edges = compute_gmm_edges_from_loader(
            tmp_loader, in_channels=args.in_channels,
            kernel=loss_fn.smooth_kernel, max_pixels=3_000_000, max_per_image=10_000,
            k_range=(3, 9), k_fixed=None, k_max=args.bbrd_gmm_k_max,
            min_frac=0.06, random_state=args.seed,
        )
        np.save(cache_path, edges.numpy())
        logger.info(f"GMM band edges (K={edges.numel()-1}): "
                    f"{[f'{e:.4f}' for e in edges.tolist()]}")
        del tmp_loader
    loss_fn.set_precomputed_edges(edges)
    e = edges.numpy()
    return [(float(e[i]), float(e[i + 1])) for i in range(len(e) - 1)]


@torch.no_grad()
def validate(model, val_loader, device):
    model.eval()
    ps, ss = [], []
    for batch in val_loader:
        clean = batch['clean'].to(device)
        noisy = batch['noisy'].to(device)
        pred = model(noisy).clamp(0, 1)
        for i in range(clean.shape[0]):
            ps.append(psnr(pred[i:i+1], clean[i:i+1]))
            ss.append(ssim(pred[i:i+1], clean[i:i+1]))
    return {'psnr': float(np.mean(ps)), 'ssim': float(np.mean(ss))}


def main():
    ap = argparse.ArgumentParser()
    # data / model
    ap.add_argument('--dataset_root', default='datasets/SIDD_256')
    ap.add_argument('--backbone', default='nafnet',
                    choices=['nafnet', 'residual_unet', 'restormer'])
    ap.add_argument('--in_channels', type=int, default=3)
    ap.add_argument('--exp_name', default='bbrd_nafnet_sidd')
    ap.add_argument('--output_dir', default='outputs')
    # loss
    ap.add_argument('--loss', default='bbrd',
                    help='bbrd | mse | l1 | charbonnier | huber | ssim | msssim | '
                         'fft | l1_fft | focal_freq | gfl | focal | ohem | '
                         'uncertainty | inv_variance')
    ap.add_argument('--eta', type=float, default=5.0, help='BBRD DRO temperature')
    ap.add_argument('--n_bands', type=int, default=5)
    ap.add_argument('--band_type', default='gaussian', choices=['gaussian', 'discrete'])
    ap.add_argument('--gaussian_sigma', type=float, default=0.05)
    ap.add_argument('--norm_type', default='sigma2', choices=['sigma2', 'sigma', 'none'])
    ap.add_argument('--no_empirical_var', action='store_true',
                    help='use parametric sigma^2=a*I+b instead of empirical')
    ap.add_argument('--bbrd_gmm', action=argparse.BooleanOptionalAction, default=True,
                    help='use data-driven GMM band edges (paper default; --no-bbrd_gmm '
                         'falls back to fixed uniform edges)')
    ap.add_argument('--bbrd_gmm_k_max', type=int, default=5,
                    help='cap BIC band count to [3, k_max] (paper: 5 for SIDD, 3 for PolyU)')
    ap.add_argument('--precompute_sigma2', action=argparse.BooleanOptionalAction, default=True,
                    help='precompute FIXED per-band noise variance over the training set '
                         '(paper); --no-precompute_sigma2 uses a per-batch estimate')
    ap.add_argument('--noise_alpha', type=float, default=0.02)
    ap.add_argument('--noise_beta', type=float, default=0.001)
    # noise / data synthesis (for paired datasets noisy/ is used directly)
    ap.add_argument('--noise_type', default='signal_dependent',
                    choices=['signal_dependent', 'gaussian'])
    # optimization
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight_decay', type=float, default=1e-5)
    ap.add_argument('--grad_clip', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--val_freq', type=int, default=1)
    ap.add_argument('--stratified_freq', type=int, default=5)
    ap.add_argument('--save_freq', type=int, default=25)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    exp_dir = Path(args.output_dir) / args.exp_name
    (exp_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(exp_dir), name=args.exp_name)
    with open(exp_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Datasets
    ds_kw = dict(in_channels=args.in_channels, noise_type=args.noise_type,
                 noise_alpha=args.noise_alpha, noise_beta=args.noise_beta)
    train_ds = DenoisingDataset(root=args.dataset_root, split='train', **ds_kw)
    val_ds = DenoisingDataset(root=args.dataset_root, split='val', **ds_kw)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Model + loss
    model = build_backbone(args.backbone, in_channels=args.in_channels).to(device)
    if args.loss.lower() == 'bbrd':
        loss_fn = BBRDLoss(
            n_bands=args.n_bands, eta=args.eta, band_type=args.band_type,
            gaussian_sigma=args.gaussian_sigma, norm_type=args.norm_type,
            use_empirical_var=not args.no_empirical_var,
            noise_alpha=args.noise_alpha, noise_beta=args.noise_beta,
        ).to(device)
        val_bins = maybe_set_gmm_edges(loss_fn, train_ds, args, logger)
        if not args.no_empirical_var and args.precompute_sigma2:
            logger.info("Precomputing fixed per-band noise variance from training set...")
            sig_loader = DataLoader(train_ds, batch_size=16, shuffle=False, num_workers=2)
            sigma2 = loss_fn.compute_sigma2_from_loader(sig_loader, device=device)
            logger.info(f"Fixed sigma_k^2: {[f'{s:.2e}' for s in sigma2.tolist()]}")
            del sig_loader
    else:
        loss_fn = build_loss(args.loss)
        if isinstance(loss_fn, torch.nn.Module):
            loss_fn = loss_fn.to(device)
        val_bins = None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    logger.info(f"loss={args.loss} | backbone={args.backbone} | {args.dataset_root} "
                f"| {args.epochs} ep | eta={args.eta} band_type={args.band_type}")

    best_psnr, history = 0.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if hasattr(loss_fn, 'set_epoch'):
            loss_fn.set_epoch(epoch)
        ep_loss = []
        for batch in tqdm(train_loader, desc=f"Ep {epoch}", leave=False):
            clean = batch['clean'].to(device)
            noisy = batch['noisy'].to(device)
            pred = model(noisy)
            loss, _ = loss_fn(pred, clean, noisy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            ep_loss.append(loss.item())
        scheduler.step()

        if epoch % args.val_freq == 0 or epoch == args.epochs:
            m = validate(model, val_loader, device)
            is_best = m['psnr'] > best_psnr
            if is_best:
                best_psnr = m['psnr']
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                            'best_psnr': best_psnr}, exp_dir / 'checkpoints' / 'best.pt')
            history.append({'epoch': epoch, 'loss': float(np.mean(ep_loss)), **m})
            logger.info(f"Ep {epoch} | Loss {np.mean(ep_loss):.6f} | "
                        f"PSNR {m['psnr']:.2f} | SSIM {m['ssim']:.4f}"
                        f"{'  *** BEST ***' if is_best else ''}")

        if HAS_STRATIFIED and (epoch % args.stratified_freq == 0 or epoch == args.epochs):
            strat = evaluate_model_stratified(
                model, val_loader, device, bins=val_bins, noise_type=args.noise_type,
                noise_alpha=args.noise_alpha, noise_beta=args.noise_beta)
            logger.info(format_stratified_results({args.exp_name: strat}))

        if epoch % args.save_freq == 0:
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict()},
                       exp_dir / 'checkpoints' / f'epoch_{epoch:03d}.pt')

    logger.info(f"Done. Best PSNR: {best_psnr:.2f} dB")
    with open(exp_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)


if __name__ == '__main__':
    main()
