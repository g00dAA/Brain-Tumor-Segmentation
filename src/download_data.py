"""Download the LGG MRI segmentation dataset (Buda et al.) and put it at data/kaggle_3m.

    python -m src.download_data                 # download with kagglehub (no Kaggle login needed)
    python -m src.download_data --from-dir DIR  # use an existing download instead
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.data import DATA_DIR


def find_kaggle_3m(root: Path) -> Path:
    """The first folder named kaggle_3m under root that contains TCGA_* patient folders."""
    candidates = [root] if root.name == "kaggle_3m" else []
    candidates += sorted(Path(root).rglob("kaggle_3m"))
    for p in candidates:
        if p.is_dir() and any(c.is_dir() and c.name.startswith("TCGA_") for c in p.iterdir()):
            return p
    raise FileNotFoundError(f"no kaggle_3m folder with patient folders under {root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-dir", default=None, help="existing download to copy from")
    args = ap.parse_args()

    if DATA_DIR.exists():
        raise SystemExit(f"{DATA_DIR} already exists")
    if args.from_dir:
        root = Path(args.from_dir)
    else:
        import kagglehub
        root = Path(kagglehub.dataset_download("mateuszbuda/lgg-mri-segmentation"))
    src = find_kaggle_3m(root)
    print(f"copying {src} -> {DATA_DIR}")
    shutil.copytree(src, DATA_DIR)
    n = sum(1 for p in DATA_DIR.iterdir() if p.is_dir())
    print(f"done: {n} patient folders")


if __name__ == "__main__":
    main()
