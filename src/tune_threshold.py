"""Pick the probability threshold on the VAL split (never on test) and store it in the checkpoint,
so `src.evaluate` uses it for the test set. With --postprocess, then also pick the minimum
connected-component size (0 = no post-processing) on val, at the chosen threshold.

    python -m src.tune_threshold --run baseline_a
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from src.data import load_dataset, load_split, split_indices
from src.evaluate import evaluate, load_checkpoint
from src.utils import CHECKPOINT_DIR, OUTPUT_DIR, write_json

THRESHOLDS = tuple(round(float(t), 2) for t in np.arange(0.05, 0.951, 0.05))
MIN_SIZES = (0, 10, 20, 50, 100, 200)


def tune_threshold(model, ckpt: dict, ckpt_path, data: dict, val_ix, device, metric: str,
                   postprocess: bool = False) -> dict:
    cfg = ckpt["config"]
    res = evaluate(model, data["images224"][val_ix], data["masks256"][val_ix], data["patients"][val_ix], device,
                   thresholds=THRESHOLDS, norm=cfg.get("input_norm"), amp=cfg.get("amp", False))
    scores = {t: res["metrics"][t][metric] for t in THRESHOLDS}
    best_t = max(scores, key=scores.get)
    best_m = res["metrics"][best_t]
    print(f"val {metric} by threshold: " + " ".join(f"{t}:{v:.4f}" for t, v in scores.items()))
    print(f"chosen threshold {best_t} (val {metric} {scores[best_t]:.4f}; {scores[0.5]:.4f} at 0.5)")
    out = {"metric": metric, "chosen": best_t, "val_scores": {str(t): v for t, v in scores.items()}}

    best_s = 0
    if postprocess:
        size_scores = {0: scores[best_t]}
        for s in MIN_SIZES[1:]:
            m = evaluate(model, data["images224"][val_ix], data["masks256"][val_ix], data["patients"][val_ix],
                         device, thresholds=(best_t,), norm=cfg.get("input_norm"), amp=cfg.get("amp", False),
                         min_size=s)["metrics"][best_t]
            size_scores[s] = m[metric]
            if m[metric] > size_scores[best_s]:
                best_s, best_m = s, m
        print(f"val {metric} by min component size: " + " ".join(f"{s}:{v:.4f}" for s, v in size_scores.items()))
        print(f"chosen min component size {best_s}")
        out["min_size"] = best_s
        out["val_scores_min_size"] = {str(s): v for s, v in size_scores.items()}

    ckpt["threshold"] = best_t
    ckpt["min_size"] = best_s
    ckpt["val_metrics_at_threshold"] = best_m
    torch.save(ckpt, ckpt_path)
    out["val_metrics_at_chosen"] = {k: v for k, v in best_m.items() if k != "per_patient_dice"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--metric", default=None, help="val metric to maximize; default: the run's select metric")
    ap.add_argument("--postprocess", action="store_true", help="also tune the minimum component size on val")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.run, device)
    metric = args.metric or ckpt["config"].get("select_metric", "patient_dice")
    data = load_dataset()
    split = load_split(ckpt["config"]["split"])
    va = split_indices(data["patients"], split, data["slices"])["val"]
    result = tune_threshold(model, ckpt, CHECKPOINT_DIR / args.run / "best.pt", data, va, device, metric,
                            postprocess=args.postprocess)
    write_json(OUTPUT_DIR / args.run / "threshold.json", result)


if __name__ == "__main__":
    main()
