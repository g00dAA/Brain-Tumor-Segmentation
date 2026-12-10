"""Evaluation: predictions at 224x224 are upsampled (bilinear, on the logits) to the native 256x256
and compared with the original binary masks.

Evaluate a trained run once on the test split:

    python -m src.evaluate --run baseline_a
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.data import load_dataset, load_split, split_indices
from src.metrics import compute_metrics, slice_counts
from src.models import build_model
from src.utils import CHECKPOINT_DIR, OUTPUT_DIR, environment_info, git_info, write_json


def to_input(images_u8: np.ndarray, device, norm=None) -> torch.Tensor:
    """(B,224,224,3) uint8 -> (B,3,224,224) float on device, scaled to [0,1] and optionally normalized."""
    x = torch.from_numpy(images_u8).to(device).permute(0, 3, 1, 2).float().div_(255)
    if norm is not None:
        mean = torch.tensor(norm["mean"], device=device).view(1, 3, 1, 1)
        std = torch.tensor(norm["std"], device=device).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


def remove_small_components(pred: torch.Tensor, min_size: int) -> torch.Tensor:
    """Post-processing: drop 2D connected components (8-connectivity) smaller than min_size pixels."""
    if min_size <= 0:
        return pred
    out = pred.cpu().numpy().astype(np.uint8)
    for k in range(len(out)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(out[k], connectivity=8)
        small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < min_size) + 1
        if len(small):
            out[k][np.isin(labels, small)] = 0
    return torch.from_numpy(out.astype(bool)).to(pred.device)


@torch.no_grad()
def evaluate(model, images224, masks256, patients, device, thresholds=(0.5,), batch_size=32, norm=None,
             amp=False, min_size=0) -> dict:
    """Returns {"loss": mean BCE at 256x256, "metrics": {threshold: metrics dict}}.
    min_size > 0 removes predicted components smaller than that many pixels before scoring."""
    model.eval()
    counts = {t: [] for t in thresholds}
    loss_sum = 0.0
    for i in range(0, len(images224), batch_size):
        x = to_input(images224[i:i + batch_size], device, norm)
        gt = torch.from_numpy(masks256[i:i + batch_size]).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        logits = F.interpolate(logits.float(), size=gt.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        loss_sum += F.binary_cross_entropy_with_logits(logits, gt.float(), reduction="sum").item()
        prob = torch.sigmoid(logits)
        for t in thresholds:
            counts[t].append(slice_counts(remove_small_components(prob > t, min_size), gt))
    n_pixels = masks256.size
    return {
        "loss": loss_sum / n_pixels,
        "metrics": {t: compute_metrics(np.concatenate(c), patients) for t, c in counts.items()},
    }


def load_checkpoint(run: str, device):
    ckpt = torch.load(CHECKPOINT_DIR / run / "best.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["config"]["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name (checkpoints/<run>/best.pt)")
    ap.add_argument("--part", default="test", choices=["train", "val", "test"])
    ap.add_argument("--threshold", type=float, default=None,
                    help="probability threshold; default: the one stored in the checkpoint (tuned on val) or 0.5")
    ap.add_argument("--suffix", default="", help="output name suffix, e.g. 'tuned' -> test_metrics_tuned.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing test result")
    args = ap.parse_args()

    name = f"{args.part}_metrics" + (f"_{args.suffix}" if args.suffix else "")
    out_path = OUTPUT_DIR / args.run / f"{name}.json"
    if args.part == "test" and out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} exists. The test set is evaluated once per final run (use --force to redo).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.run, device)
    cfg = ckpt["config"]
    threshold = args.threshold if args.threshold is not None else ckpt.get("threshold", 0.5)
    min_size = ckpt.get("min_size", 0)

    data = load_dataset()
    split = load_split(cfg["split"])
    ix = split_indices(data["patients"], split, data["slices"])[args.part]
    t0 = time.time()
    res = evaluate(model, data["images224"][ix], data["masks256"][ix], data["patients"][ix], device,
                   thresholds=(threshold,), norm=cfg.get("input_norm"), amp=cfg.get("amp", False),
                   min_size=min_size)
    m = res["metrics"][threshold]
    result = {
        "run": args.run,
        "part": args.part,
        "split": cfg["split"],
        "checkpoint_epoch": ckpt["epoch"],
        "threshold": threshold,
        "min_component_size": min_size,
        "eval_resolution": "256x256 (native); logits upsampled bilinearly from 224x224",
        "bce_loss": res["loss"],
        **m,
        "git": git_info(),
        "env": environment_info(device),
        "eval_seconds": round(time.time() - t0, 1),
    }
    write_json(out_path, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_patient_dice", "git", "env")}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
