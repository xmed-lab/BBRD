#!/usr/bin/env bash
# End-to-end example: train BBRD and the MSE baseline on SIDD, then evaluate per-band.
set -e

GPU=${1:-0}
DATA=${2:-datasets/SIDD_256}

# 1. Train BBRD on NAFNet: GMM bands (BIC<=5) + empirical variance + Gaussian soft DRO
CUDA_VISIBLE_DEVICES=$GPU python train_bbrd.py \
    --loss bbrd --backbone nafnet \
    --dataset_root "$DATA" \
    --bbrd_gmm --bbrd_gmm_k_max 5 \
    --band_type gaussian --eta 5.0 \
    --exp_name bbrd_nafnet_sidd

# 2. Train MSE baseline (identical settings)
CUDA_VISIBLE_DEVICES=$GPU python train_bbrd.py \
    --loss mse --backbone nafnet \
    --dataset_root "$DATA" \
    --exp_name mse_nafnet_sidd

# 3. Per-band evaluation (PSNR-D / PSNR-B)
CUDA_VISIBLE_DEVICES=$GPU python eval_per_band.py --dataset sidd \
    --backbone nafnet \
    --checkpoint outputs/bbrd_nafnet_sidd/checkpoints/best.pt \
    --dataset_root "$DATA" --split val
