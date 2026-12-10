"""Create a train/val/test split and print how many slices land in each part.

    python -m src.make_split --seed 42                 # patient-level split (used by every experiment)
    python -m src.make_split --seed 42 --level slice   # leaky slice-level split (leakage demo only)
"""
import argparse
import json

from src.data import (SPLIT_DIR, load_dataset, make_patient_split, make_slice_split, split_indices, split_path,
                      split_summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--level", default="patient", choices=["patient", "slice"])
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = ap.parse_args()

    data = load_dataset()
    path = split_path(args.seed, args.level)
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists; every experiment must use the same split (use --force to overwrite)")
    if args.level == "patient":
        split = make_patient_split(data["patients"], args.seed)
    else:
        split = make_slice_split(data["patients"], data["slices"], args.seed)
    split["summary"] = split_summary(data, split_indices(data["patients"], split, data["slices"]))
    SPLIT_DIR.mkdir(exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=2)
        f.write("\n")
    print(f"wrote {path}")
    print(json.dumps(split["summary"], indent=2))


if __name__ == "__main__":
    main()
