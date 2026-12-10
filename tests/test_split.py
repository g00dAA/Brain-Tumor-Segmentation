import numpy as np

from src.data import make_cv_splits, make_patient_split, make_slice_split, split_indices


def _toy():
    patients = np.array([f"P{i:02d}" for i in range(20) for _ in range(5)])
    slices = np.array([s for _ in range(20) for s in range(1, 6)])
    return patients, slices


def test_patient_split_is_disjoint_complete_and_deterministic():
    patients, slices = _toy()
    a = make_patient_split(patients, seed=1)
    assert a == make_patient_split(patients, seed=1)
    assert a != make_patient_split(patients, seed=2)
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (14, 3, 3)
    ix = split_indices(patients, a, slices)
    assert sorted(np.concatenate(list(ix.values())).tolist()) == list(range(len(patients)))
    for k1, k2 in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(patients[ix[k1]]) & set(patients[ix[k2]])


def test_slice_split_covers_every_slice_once():
    patients, slices = _toy()
    s = make_slice_split(patients, slices, seed=1)
    ix = split_indices(patients, s, slices)
    assert sorted(np.concatenate(list(ix.values())).tolist()) == list(range(len(patients)))
    assert (len(ix["train"]), len(ix["val"]), len(ix["test"])) == (70, 15, 15)


def test_cv_folds_test_every_patient_once():
    patients, slices = _toy()
    folds = make_cv_splits(patients, seed=1, k=5, val_fraction=0.15)
    assert folds == make_cv_splits(patients, seed=1, k=5, val_fraction=0.15)
    tested = sorted(p for f in folds for p in f["test"])
    assert tested == sorted(set(patients))
    for f in folds:
        assert (len(f["train"]), len(f["val"]), len(f["test"])) == (13, 3, 4)
        ix = split_indices(patients, f, slices)  # asserts no patient overlap between parts
        assert sum(len(v) for v in ix.values()) == len(patients)
