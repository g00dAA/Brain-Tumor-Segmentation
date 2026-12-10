"""Train a segmentation model on the patient-level split.

Baseline A (original model + original 2024 recipe):

    python -m src.train --run baseline_a --pipeline original

Each epoch is validated on the val split; the best checkpoint by val Dice is saved to
checkpoints/<run>/best.pt and per-epoch metrics go to outputs/<run>/log.csv.
"""
from __future__ import annotations

import argparse
import csv
import random
import time

import numpy as np
import math

import torch

from src.data import (SegDataset, load_dataset, load_split, masks_to_224, original_recipe_train_arrays,
                      split_indices, split_path, split_summary)
from src.evaluate import evaluate
from src.losses import SegLoss
from src.models import build_model
from src.tune_threshold import tune_threshold
from src.transforms import TrainTransform, channel_stats
from src.utils import (CHECKPOINT_DIR, OUTPUT_DIR, environment_info, file_sha256, git_info, set_seed,
                       snapshot_code, write_json)

LOG_FIELDS = ["epoch", "lr", "train_loss", "val_loss", "val_global_dice", "val_global_iou", "val_patient_dice",
              "val_patient_iou", "val_pos_slice_dice", "val_empty_fp_rate", "epoch_seconds", "peak_mem_mib"]


def seed_worker(worker_id):
    # each worker gets a distinct, reproducible seed derived from the DataLoader's base seed
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name: outputs/<run>/, checkpoints/<run>/")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--split", default=None,
                    help="split file; default splits/patient_split_seed<split-seed>.json")
    ap.add_argument("--seed", type=int, default=42, help="seed for init, augmentation and shuffling")
    ap.add_argument("--model", default="swin_unet", choices=["swin_unet", "unet"])
    ap.add_argument("--C", type=int, default=32, help="Swin-Unet embedding width (original: 32)")
    ap.add_argument("--standard-mlp", action="store_true", help="Swin-Unet ablation: MLP without inner LayerNorm")
    ap.add_argument("--drop-path", type=float, default=0.0, help="Swin-Unet ablation: max stochastic depth rate")
    ap.add_argument("--unet-base", type=int, default=20, help="U-Net base width (20 -> 3.03M params)")
    ap.add_argument("--pipeline", default="original", choices=["original", "fixed"],
                    help="original: the 2024 notebook's data handling (augmentation once at load time, "
                         "image-only flip/rotation, soft bilinear masks). fixed: joint image+mask augmentation "
                         "every epoch, intensity augmentation on the image only, train-split normalization")
    ap.add_argument("--loss", default="bce", choices=["bce", "bce_dice", "focal_dice"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--schedule", default="none", choices=["none", "cosine"],
                    help="cosine: linear warmup then cosine decay to 0, stepped every batch")
    ap.add_argument("--warmup-epochs", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=0, help="early stopping on the val metric (0 = off)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--amp", action="store_true", help="fp16 mixed precision")
    ap.add_argument("--select-metric", default="patient_dice",
                    help="val metric used to pick the best checkpoint")
    ap.add_argument("--tune-threshold", action="store_true",
                    help="after training, pick the probability threshold on val (stored in the checkpoint)")
    ap.add_argument("--max-batches", type=int, default=None, help="stop each epoch early (timing/debug only)")
    ap.add_argument("--num-workers", type=int, default=0)
    return ap.parse_args()


def param_groups(model, weight_decay):
    """No weight decay on biases, norm weights and relative-position bias tables (standard for Swin)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim <= 1 or "relative_position_bias_table" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def make_scheduler(optimizer, args, steps_per_epoch):
    if args.schedule == "none":
        return None
    total = args.epochs * steps_per_epoch
    warmup = int(args.warmup_epochs * steps_per_epoch)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    run_dir = OUTPUT_DIR / args.run
    ckpt_dir = CHECKPOINT_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---- data
    data = load_dataset()
    split_file = args.split or str(split_path(args.split_seed))
    split = load_split(split_file)
    ix = split_indices(data["patients"], split, data["slices"])
    tr, va = ix["train"], ix["val"]

    if args.pipeline == "original":
        train_images, train_targets = original_recipe_train_arrays(
            data["images224"][tr], data["masks256"][tr], seed=args.seed)
        train_ds = SegDataset(train_images, train_targets)
        input_norm = None
    else:  # fixed
        input_norm = channel_stats(data["images224"][tr])
        train_ds = SegDataset(data["images224"][tr], masks_to_224(data["masks256"][tr]),
                              transform=TrainTransform(input_norm))
    g = torch.Generator().manual_seed(args.seed)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g,
                                           num_workers=args.num_workers, pin_memory=True,
                                           persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker)

    # ---- model / optimization
    if args.model == "swin_unet":
        model_cfg = {"name": "swin_unet", "C": args.C, "standard_mlp": args.standard_mlp, "drop_path": args.drop_path}
    else:
        model_cfg = {"name": "unet", "base": args.unet_base}
    model = build_model(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    loss_fn = SegLoss(args.loss)
    steps_per_epoch = len(train_dl) if args.max_batches is None else min(len(train_dl), args.max_batches)
    scheduler = make_scheduler(optimizer, args, steps_per_epoch)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    config = {
        **vars(args),
        "model": model_cfg,
        "n_params": n_params,
        "split": split_file,
        "split_sha256": file_sha256(split_file),
        "split_summary": split_summary(data, ix),
        "input_norm": input_norm,
        "amp": args.amp,
        "git": git_info(),
        "env": environment_info(device),
    }
    write_json(run_dir / "config.json", config)
    snapshot_code(run_dir)
    print(f"run {args.run}: {n_params:,} params, {len(tr)} train / {len(va)} val slices, "
          f"{len(train_dl)} batches/epoch", flush=True)

    # ---- training loop
    best, best_epoch = -np.inf, None
    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            lr_epoch_start = optimizer.param_groups[0]["lr"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            losses = []
            for b, (x, y) in enumerate(train_dl):
                if args.max_batches is not None and b >= args.max_batches:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=args.amp):
                    logits = model(x)
                loss = loss_fn(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss {loss.item()} at epoch {epoch} batch {b}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
                losses.append(loss.item())
            train_seconds = time.time() - t0

            res = evaluate(model, data["images224"][va], data["masks256"][va], data["patients"][va], device,
                           norm=input_norm, amp=args.amp)
            m = res["metrics"][0.5]
            row = {
                "epoch": epoch,
                "lr": lr_epoch_start,
                "train_loss": float(np.mean(losses)),
                "val_loss": res["loss"],
                **{f"val_{k}": m[k] for k in ("global_dice", "global_iou", "patient_dice", "patient_iou",
                                              "pos_slice_dice", "empty_fp_rate")},
                "epoch_seconds": round(time.time() - t0, 1),
                "peak_mem_mib": round(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else 0,
            }
            writer.writerow(row)
            f.flush()
            score = m[args.select_metric]
            improved = score > best
            if improved:
                best, best_epoch = score, epoch
                torch.save({"model": model.state_dict(), "config": config, "epoch": epoch, "threshold": 0.5,
                            "val_metrics": m}, ckpt_dir / "best.pt")
            print(f"epoch {epoch:3d} | train {row['train_loss']:.4f} ({train_seconds:.0f}s) | "
                  f"val loss {row['val_loss']:.4f} dice glob {m['global_dice']:.4f} pat {m['patient_dice']:.4f} "
                  f"pos-slice {m['pos_slice_dice']:.4f} empty-FP {m['empty_fp_rate']:.3f}"
                  f"{' *' if improved else ''}", flush=True)
            if args.patience and epoch - best_epoch >= args.patience:
                print(f"early stop: no val {args.select_metric} gain for {args.patience} epochs", flush=True)
                break

    summary = {"best_epoch": best_epoch, "last_epoch": epoch, f"best_val_{args.select_metric}": best}
    if args.tune_threshold:
        ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        summary["threshold"] = tune_threshold(model, ckpt, ckpt_dir / "best.pt", data, va, device, args.select_metric)
    write_json(run_dir / "train_summary.json", summary)
    print(f"best val {args.select_metric} {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
