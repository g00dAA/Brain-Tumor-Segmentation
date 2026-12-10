"""Collect test results from outputs/<run>/test_metrics*.json into one markdown table.

    python -m src.results_table "baseline_a=Baseline A" "run_b=Run B" --out results/results.md

A run spec is `run[:suffix][=label]`; `:suffix` reads test_metrics_<suffix>.json. Every number in the
table is read from files that `src.train` and `src.evaluate` wrote.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils import OUTPUT_DIR

COLUMNS = [("global_dice", "Dice (global)"), ("global_iou", "IoU (global)"),
           ("patient_dice", "Dice (per patient)"), ("patient_iou", "IoU (per patient)"),
           ("pos_slice_dice", "Dice (tumor slices)"), ("empty_fp_rate", "FP rate (empty slices)")]
MODEL_NAMES = {"swin_unet": "Swin-Unet", "unet": "U-Net"}


def bootstrap_ci(values, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, resampling patients."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_metrics(spec: str) -> dict:
    run, _, suffix = spec.partition("=")[0].partition(":")
    return json.loads((OUTPUT_DIR / run / (f"test_metrics_{suffix}.json" if suffix else "test_metrics.json")).read_text())


def paired_difference(spec_a: str, spec_b: str, n_boot: int = 10000, seed: int = 0) -> str:
    """Mean per-patient Dice of B minus A on the same test patients, with a paired bootstrap 95% CI."""
    a, b = load_metrics(spec_a)["per_patient_dice"], load_metrics(spec_b)["per_patient_dice"]
    assert a.keys() == b.keys(), "runs were evaluated on different patients"
    d = np.array([b[k] - a[k] for k in sorted(a)])
    lo, hi = bootstrap_ci(d, n_boot, seed)
    wins = int((d > 0).sum())
    return (f"- `{spec_b.partition('=')[0]}` vs `{spec_a.partition('=')[0]}`: per-patient Dice difference "
            f"{d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); better on {wins} of {len(d)} patients")


def row(spec: str) -> tuple[str, dict]:
    spec, _, label = spec.partition("=")
    run, _, suffix = spec.partition(":")
    m = json.loads((OUTPUT_DIR / run / (f"test_metrics_{suffix}.json" if suffix else "test_metrics.json")).read_text())
    cfg = json.loads((OUTPUT_DIR / run / "config.json").read_text())
    model = cfg["model"]["name"] if isinstance(cfg["model"], dict) else cfg["model"]
    post = f", min comp. {m['min_component_size']} px" if m.get("min_component_size") else ""
    lo, hi = bootstrap_ci(list(m["per_patient_dice"].values()))
    folder = f"`{run}`" + (f" (`test_metrics_{suffix}.json`)" if suffix else "")
    cells = [label or spec, folder, f"{MODEL_NAMES.get(model, model)} ({cfg['n_params'] / 1e6:.2f}M)",
             f"{m['threshold']}{post}"] + [f"{m[k]:.3f}" for k, _ in COLUMNS]
    cells.insert(4 + [k for k, _ in COLUMNS].index("patient_dice") + 1, f"{lo:.2f}–{hi:.2f}")
    return "| " + " | ".join(cells) + " |", m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--paired", action="append", default=[], metavar="RUN_A,RUN_B",
                    help="add a paired bootstrap comparison of per-patient Dice (B minus A)")
    args = ap.parse_args()

    headers = [c[1] for c in COLUMNS]
    headers.insert([k for k, _ in COLUMNS].index("patient_dice") + 1, "95% CI (per patient)")
    lines = ["| Run | Run folder | Model (params) | Threshold | " + " | ".join(headers) + " |",
             "|---|---|---|---|" + "---|" * len(headers)]
    metrics = []
    for spec in args.runs:
        line, m = row(spec)
        lines.append(line)
        metrics.append(m)
    splits = sorted({m["split"] for m in metrics})
    first = metrics[0]
    lines += ["", f"Test set: {first['n_patients']} patients, {first['n_slices']} slices ({first['n_pos_slices']} with "
              f"tumor), split `{splits[0]}`. Metrics at the native 256x256 resolution. 95% CI: percentile "
              f"bootstrap over test patients (10,000 resamples) of the mean per-patient Dice."]
    if args.paired:
        lines += ["", "Paired comparisons on the same test patients (paired bootstrap, 10,000 resamples):", ""]
        lines += [paired_difference(*pair.split(",")) for pair in args.paired]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
