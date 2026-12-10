"""Data loading for the LGG MRI segmentation dataset (kaggle_3m).

Layout: data/kaggle_3m/<patient>/<patient>_<slice>.tif and <patient>_<slice>_mask.tif.
Images are 256x256 RGB (pre-contrast, FLAIR, post-contrast); masks are 256x256, values {0, 255}.

The whole dataset is small (3,929 slices), so it is loaded into RAM once and cached as a .npz
file under data/ (gitignored). Models work at 224x224: images are resized once with the same
PIL bilinear resize as the original notebook (`transforms.Resize((224, 224))`). Ground-truth
masks are also kept at the native 256x256 for evaluation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

DATA_DIR = Path("data/kaggle_3m")
CACHE_PATH = Path("data/cache_kaggle_3m.npz")
SPLIT_DIR = Path("splits")
INPUT_SIZE = 224

_SLICE_RE = re.compile(r"^(?P<patient>.+)_(?P<idx>\d+)\.tif$")


def find_slices(data_dir: Path = DATA_DIR) -> list[dict]:
    """All image/mask pairs, sorted by patient and slice number."""
    records = []
    for patient_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        for img_path in patient_dir.glob("*.tif"):
            if img_path.name.endswith("_mask.tif"):
                continue
            m = _SLICE_RE.match(img_path.name)
            if m is None:
                raise ValueError(f"Unexpected file name: {img_path}")
            mask_path = img_path.with_name(img_path.stem + "_mask.tif")
            if not mask_path.exists():
                raise FileNotFoundError(f"Mask not found for {img_path}")
            records.append({
                "patient": patient_dir.name,
                "slice": int(m["idx"]),
                "image_path": str(img_path),
                "mask_path": str(mask_path),
            })
    records.sort(key=lambda r: (r["patient"], r["slice"]))
    return records


def _build_cache(data_dir: Path, cache_path: Path) -> None:
    records = find_slices(data_dir)
    resize = transforms.Resize((INPUT_SIZE, INPUT_SIZE))  # PIL bilinear, as in the original notebook
    n = len(records)
    images224 = np.empty((n, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    masks256 = np.empty((n, 256, 256), dtype=bool)
    for i, r in enumerate(records):
        img = Image.open(r["image_path"]).convert("RGB")
        mask = np.array(Image.open(r["mask_path"]))
        if img.size != (256, 256) or mask.shape != (256, 256):
            raise ValueError(f"Unexpected size for {r['image_path']}")
        images224[i] = np.array(resize(img))
        masks256[i] = mask > 0
    np.savez(
        cache_path,
        images224=images224,
        masks256=masks256,
        patients=np.array([r["patient"] for r in records]),
        slices=np.array([r["slice"] for r in records]),
    )


def load_dataset(data_dir: Path = DATA_DIR, cache_path: Path = CACHE_PATH) -> dict:
    """Return dict with images224 (N,224,224,3) uint8, masks256 (N,256,256) bool,
    patients (N,) str and slices (N,) int. Builds the cache on first use."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        print(f"Building data cache {cache_path} from {data_dir} ...", flush=True)
        _build_cache(Path(data_dir), cache_path)
    with np.load(cache_path) as z:
        data = {k: z[k] for k in z.files}
    data["patients"] = data["patients"].astype(str)
    return data


def masks_to_224(masks256: np.ndarray) -> np.ndarray:
    """Binary masks resized to 224x224 with nearest interpolation (training/val targets)."""
    t = torch.from_numpy(masks256).unsqueeze(1).to(torch.uint8)
    t = torch.nn.functional.interpolate(t, size=(INPUT_SIZE, INPUT_SIZE), mode="nearest")
    return t.squeeze(1).bool().numpy()


# ---------------------------------------------------------------- patient-level split

def make_patient_split(patients, seed: int, fractions=(0.70, 0.15, 0.15)) -> dict:
    """Shuffle the unique patients with a fixed seed and cut them into train/val/test."""
    unique = sorted(set(patients))
    order = np.random.default_rng(seed).permutation(len(unique))
    shuffled = [unique[i] for i in order]
    n_train = round(fractions[0] * len(unique))
    n_val = round(fractions[1] * len(unique))
    return {
        "seed": seed,
        "fractions": list(fractions),
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def make_cv_splits(patients, seed: int, k: int = 5, val_fraction: float = 0.15) -> list[dict]:
    """k-fold cross-validation by patient: the shuffled patients are cut into k test folds; for each
    fold, the other patients are split into train and val (val_fraction of all patients)."""
    unique = np.array(sorted(set(patients)))
    folds = np.array_split(unique[np.random.default_rng(seed).permutation(len(unique))], k)
    n_val = round(val_fraction * len(unique))
    splits = []
    for i in range(k):
        rest = np.concatenate([f for j, f in enumerate(folds) if j != i])
        rest = rest[np.random.default_rng([seed, i]).permutation(len(rest))]
        splits.append({
            "seed": seed,
            "cv": {"k": k, "fold": i},
            "val_fraction": val_fraction,
            "train": sorted(rest[n_val:].tolist()),
            "val": sorted(rest[:n_val].tolist()),
            "test": sorted(folds[i].tolist()),
        })
    return splits


def cv_split_path(seed: int, k: int, fold: int) -> Path:
    return SPLIT_DIR / f"cv{k}_seed{seed}_fold{fold}.json"


def make_slice_split(patients, slices, seed: int, fractions=(0.70, 0.15, 0.15)) -> dict:
    """Random slice-level split, like the original notebook's train_test_split. It LEAKS patients
    across parts; it exists only to show how much that inflates the metrics."""
    ids = [f"{p}/{s}" for p, s in zip(patients, slices)]
    order = np.random.default_rng(seed).permutation(len(ids))
    n_train = round(fractions[0] * len(ids))
    n_val = round(fractions[1] * len(ids))
    parts = np.split(order, [n_train, n_train + n_val])
    return {
        "level": "slice",
        "seed": seed,
        "fractions": list(fractions),
        **{k: sorted(ids[i] for i in p) for k, p in zip(("train", "val", "test"), parts)},
    }


def split_path(seed: int, level: str = "patient") -> Path:
    return SPLIT_DIR / f"{level}_split_seed{seed}.json"


def load_split(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def split_indices(patients: np.ndarray, split: dict, slices: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Slice indices of each part of a split. For a patient split, checks the parts share no patient."""
    if split.get("level") == "slice":
        assert slices is not None, "a slice-level split needs the slice numbers"
        ids = np.array([f"{p}/{s}" for p, s in zip(patients, slices)])
        return {k: np.flatnonzero(np.isin(ids, split[k])) for k in ("train", "val", "test")}
    parts = {k: set(split[k]) for k in ("train", "val", "test")}
    assert not (parts["train"] & parts["val"]) and not (parts["train"] & parts["test"]) \
        and not (parts["val"] & parts["test"]), "patient overlap between split parts"
    missing = set(patients) - parts["train"] - parts["val"] - parts["test"]
    assert not missing, f"patients not in split: {sorted(missing)[:5]}"
    return {k: np.flatnonzero(np.isin(patients, list(v))) for k, v in parts.items()}


def split_summary(data: dict, idx: dict[str, np.ndarray]) -> dict:
    tumor = data["masks256"].reshape(len(data["masks256"]), -1).any(axis=1)
    out = {}
    for k, ix in idx.items():
        out[k] = {
            "patients": int(len(set(data["patients"][ix]))),
            "slices": int(len(ix)),
            "tumor_slices": int(tumor[ix].sum()),
            "tumor_pixel_fraction": float(data["masks256"][ix].mean()),
        }
    return out


# ---------------------------------------------------------------- datasets

class SegDataset(torch.utils.data.Dataset):
    """Images (N,224,224,3) uint8 and targets (N,224,224) in [0,1] (bool or uint8/255).

    Returns image float (3,224,224) in [0,1] and target float (1,224,224). An optional
    `transform(image, target) -> (image, target)` is applied on the fly (the fixed pipeline, `--pipeline fixed`).
    """

    def __init__(self, images: np.ndarray, targets: np.ndarray, transform=None):
        assert len(images) == len(targets)
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i]).permute(2, 0, 1).float().div_(255)
        tgt = self.targets[i]
        tgt = torch.from_numpy(tgt).float() if tgt.dtype == bool \
            else torch.from_numpy(tgt).float().div_(255)
        tgt = tgt.unsqueeze(0)
        if self.transform is not None:
            img, tgt = self.transform(img, tgt)
        return img, tgt


def original_recipe_train_arrays(images224: np.ndarray, masks256: np.ndarray, seed: int):
    """Reproduce the original notebook's training data, including its bugs.

    The notebook applied RandomHorizontalFlip, RandomRotation(10) and ColorJitter to the images
    once at load time (not every epoch) and did NOT apply the flip/rotation to the masks.
    Masks were resized with PIL bilinear interpolation and fed as soft targets in [0, 1].
    Images here are already resized to 224 with the same resize, so only the augmentation is applied.
    """
    aug = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ])
    resize = transforms.Resize((INPUT_SIZE, INPUT_SIZE))
    torch.manual_seed(seed)
    imgs = np.empty_like(images224)
    masks = np.empty((len(masks256), INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    for i in range(len(images224)):
        imgs[i] = np.array(aug(Image.fromarray(images224[i])))
        masks[i] = np.array(resize(Image.fromarray(masks256[i].astype(np.uint8) * 255)))
    return imgs, masks
