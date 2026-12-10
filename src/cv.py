"""k-fold cross-validation by patient for the main recipes (A, B, C, D).

    python -m src.make_split --seed 42 --cv 5                 # fold files in splits/
    python -m src.cv run --configs run_c run_d run_b baseline_a
    python -m src.cv summary --out results/cv_results.md

`run` trains, tunes (on that fold's val patients, for C and D) and tests every (fold, config) pair,
fold by fold. It is resumable: finished steps are skipped, so re-running the same command continues
after an interruption. Each patient is in exactly one test fold, so the per-patient Dice values of
the 5 folds together cover all 110 patients once.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.data import cv_split_path
from src.results_table import bootstrap_ci
from src.utils import CHECKPOINT_DIR, OUTPUT_DIR

LONG = ["--pipeline", "fixed", "--loss", "bce_dice", "--optimizer", "adamw", "--weight-decay", "0.05",
        "--schedule", "cosine", "--warmup-epochs", "1", "--epochs", "60", "--patience", "15", "--num-workers", "4"]
# config -> (train arguments, tune threshold + post-processing on val); same recipes as the main results
CONFIGS = {
    "baseline_a": (["--pipeline", "original"], False),
    "run_b": (["--pipeline", "fixed", "--num-workers", "4"], False),
    "run_c": (LONG, True),
    "run_d": (LONG + ["--model", "unet"], True),
}
LABELS = {"baseline_a": "A: 2024 model + 2024 recipe", "run_b": "B: + fixed data pipeline",
          "run_c": "C: + BCE/Dice loss, AdamW, cosine, longer training", "run_d": "D: U-Net, same recipe as C"}
METRICS = [("global_dice", "Dice (global)"), ("global_iou", "IoU (global)"), ("patient_dice", "Dice (per patient)"),
           ("patient_iou", "IoU (per patient)"), ("pos_slice_dice", "Dice (tumor slices)"),
           ("empty_fp_rate", "FP rate (empty slices)")]


def run_name(prefix: str, k: int, fold: int, config: str) -> str:
    return f"{prefix}{k}_f{fold}_{config}"


def step(cmd: list[str], log: Path) -> None:
    with open(log, "a") as f:
        subprocess.run([sys.executable, "-m", *cmd], stdout=f, stderr=subprocess.STDOUT, check=True)


def run(args) -> None:
    for fold in (args.folds if args.folds is not None else range(args.k)):
        split = str(cv_split_path(args.seed, args.k, fold))
        for config in args.configs:
            train_args, tune = CONFIGS[config]
            name = run_name(args.prefix, args.k, fold, config)
            out = OUTPUT_DIR / name
            if (out / "test_metrics.json").exists():
                print(f"[skip] {name}: already tested", flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            log = out / "stdout.log"
            t0 = time.time()
            if not ((out / "train_summary.json").exists() and (CHECKPOINT_DIR / name / "best.pt").exists()):
                step(["src.train", "--run", name, "--split", split, *train_args, *args.extra_args], log)
            if tune and not (out / "threshold.json").exists():
                step(["src.tune_threshold", "--run", name, "--postprocess"], log)
            step(["src.evaluate", "--run", name], log)
            m = json.loads((out / "test_metrics.json").read_text())
            print(f"[done] {name}: test per-patient Dice {m['patient_dice']:.3f}, global Dice {m['global_dice']:.3f} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)


def summary(args) -> None:
    results = {}
    for config in CONFIGS:
        names = [run_name(args.prefix, args.k, f, config) for f in range(args.k)]
        paths = [OUTPUT_DIR / n / "test_metrics.json" for n in names]
        if all(p.exists() for p in paths):
            results[config] = [json.loads(p.read_text()) for p in paths]
    if not results:
        raise SystemExit("no complete configuration yet")

    def pooled(config):  # per-patient Dice of all patients, each tested once
        d = {}
        for m in results[config]:
            d.update(m["per_patient_dice"])
        return d

    n_pat = len(pooled(next(iter(results))))
    sizes = json.loads(cv_split_path(args.seed, args.k, 0).read_text())
    n = {part: len(sizes[part]) for part in ("train", "val", "test")}
    lines = [f"# {args.k}-fold cross-validation by patient", "",
             f"{args.k} folds over all {n_pat} patients (seed {args.seed}, `splits/cv{args.k}_seed{args.seed}_fold*.json`). "
             f"In each fold: {n['test']} test patients, {n['val']} validation patients (best epoch, threshold, "
             f"post-processing) and {n['train']} training patients. Same recipes as the single-split results. "
             "Metrics at 256x256.", "",
             "## Mean ± standard deviation over the folds", "",
             "| Run | " + " | ".join(c for _, c in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for config, ms in results.items():
        cells = [f"{np.mean([m[k] for m in ms]):.3f} ± {np.std([m[k] for m in ms], ddof=1):.3f}" for k, _ in METRICS]
        lines.append(f"| {LABELS[config]} | " + " | ".join(cells) + " |")

    lines += ["", f"## Per-patient Dice pooled over all {n_pat} patients", "",
              "| Run | Mean | 95% CI | Median | Patients with Dice 0 |", "|---|---|---|---|---|"]
    for config in results:
        v = np.array(list(pooled(config).values()))
        lo, hi = bootstrap_ci(v)
        lines.append(f"| {LABELS[config]} | {v.mean():.3f} | {lo:.3f}–{hi:.3f} | {np.median(v):.3f} | "
                     f"{int((v == 0).sum())} of {len(v)} |")

    pairs = [("baseline_a", "run_b"), ("run_b", "run_c"), ("baseline_a", "run_c"), ("run_c", "run_d")]
    pairs = [p for p in pairs if p[0] in results and p[1] in results]
    if pairs:
        lines += ["", f"## Paired comparisons on the same {n_pat} patients", "",
                  "Per-patient Dice of the second run minus the first; percentile bootstrap over patients "
                  "(10,000 resamples).", "", "| Comparison | Mean difference | 95% CI | Second run better on |",
                  "|---|---|---|---|"]
        for a, b in pairs:
            da, db = pooled(a), pooled(b)
            d = np.array([db[p] - da[p] for p in sorted(da)])
            lo, hi = bootstrap_ci(d)
            lines.append(f"| {LABELS[b].split(':')[0]} vs {LABELS[a].split(':')[0]} | {d.mean():+.3f} | "
                         f"{lo:+.3f} to {hi:+.3f} | {int((d > 0).sum())} of {len(d)} patients |")

    lines += ["", "## Per fold", "", "| Run | Fold | Best epoch | Threshold | Min component | Per-patient Dice | Global Dice |",
              "|---|---|---|---|---|---|---|"]
    for config, ms in results.items():
        for f, m in enumerate(ms):
            lines.append(f"| {LABELS[config].split(':')[0]} | {f} | {m['checkpoint_epoch']} | {m['threshold']} | "
                         f"{m.get('min_component_size', 0)} | {m['patient_dice']:.3f} | {m['global_dice']:.3f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "summary"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="run only these folds (default: all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefix", default="cv", help="run name prefix: <prefix><k>_f<fold>_<config>")
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[],
                    help="appended to every train command (smoke tests only, e.g. --epochs 1 --max-batches 2)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args) if args.command == "run" else summary(args)


if __name__ == "__main__":
    main()
