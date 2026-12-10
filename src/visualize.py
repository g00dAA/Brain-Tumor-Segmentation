"""Qualitative figure of TEST-set patients: MRI / ground truth / prediction.

Shows the best, median and worst test patients by per-patient Dice (from the run's
test_metrics.json), each on the slice with the largest tumor area, so a failure case is included.

    python -m src.visualize --run run_c --out results/qualitative_run_c.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.data import load_dataset, load_split, split_indices  # noqa: E402
from src.evaluate import load_checkpoint, to_input  # noqa: E402
from src.utils import OUTPUT_DIR  # noqa: E402


def overlay(ax, img, mask, color):
    ax.imshow(img)
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = (*color, 0.45)
    ax.imshow(rgba)
    ax.contour(mask, levels=[0.5], colors=[color], linewidths=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    test = json.loads((OUTPUT_DIR / args.run / "test_metrics.json").read_text())
    per_patient = test["per_patient_dice"]
    ranked = sorted(per_patient, key=per_patient.get)
    picks = [("best", ranked[-1]), ("median", ranked[len(ranked) // 2]), ("worst", ranked[0])]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.run, device)
    model.eval()
    cfg, threshold = ckpt["config"], test["threshold"]
    data = load_dataset()
    test_ix = set(split_indices(data["patients"], load_split(cfg["split"]), data["slices"])["test"].tolist())

    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3.1 * len(picks)))
    for row, (label, patient) in zip(axes, picks):
        ix = np.array([i for i in np.flatnonzero(data["patients"] == patient) if i in test_ix])
        i = ix[np.argmax(data["masks256"][ix].sum((1, 2)))]
        with torch.no_grad():
            logits = model(to_input(data["images224"][i:i + 1], device, cfg.get("input_norm")))
            logits = F.interpolate(logits.float(), size=(256, 256), mode="bilinear", align_corners=False)
        pred = (torch.sigmoid(logits)[0, 0] > threshold).cpu().numpy()
        gt = data["masks256"][i]
        img = F.interpolate(torch.from_numpy(data["images224"][i]).permute(2, 0, 1)[None].float(),
                            size=(256, 256), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        img = (img / 255).clamp(0, 1).numpy()
        row[0].imshow(img)
        row[0].set_title(f"{label}: {patient}\nslice {data['slices'][i]}", fontsize=8)
        overlay(row[1], img, gt, (0.1, 0.9, 0.1))
        row[1].set_title("ground truth", fontsize=8)
        overlay(row[2], img, pred, (0.95, 0.2, 0.2))
        row[2].set_title(f"prediction (patient Dice {per_patient[patient]:.3f})", fontsize=8)
        for a in row:
            a.axis("off")
    fig.suptitle(f"{args.run}: test-set patients (threshold {threshold})", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
