import pandas as pd

from dr_project.make_manifest import build_manifest
from dr_project.make_splits import make_splits


def _splits(root, seed=42):
    df, _ = build_manifest(root)
    return make_splits(df, seed=seed)


def test_patient_disjoint_and_no_image_overlap(synth_root):
    out, info = _splits(synth_root)
    assert all(v == 0 for v in info["patient_overlap"].values())
    assert all(v == 0 for v in info["image_overlap"].values())
    assert (out.groupby("pid").split.nunique() == 1).all()


def test_official_val_excluded_and_test_intact(synth_root):
    out, info = _splits(synth_root)
    assert (out.orig_split == "val").sum() == 0
    assert info["excluded"]["official_val_eyes"] == 20
    assert set(out[out.split == "test"].orig_split) == {"test"} and (out.split == "test").sum() == 60
    assert set(out[out.split.isin(["train", "val"])].orig_split) == {"train"}


def test_deterministic(synth_root):
    a, _ = _splits(synth_root, 42)
    b, _ = _splits(synth_root, 42)
    pd.testing.assert_frame_equal(a, b)


def test_ratio_reported_not_assumed(synth_root):
    _, info = _splits(synth_root)
    per = info["per_split"]
    frac = info["actual_val_frac_of_official_train_eyes"]
    assert abs(frac - per["val"]["eyes"] / (per["train"]["eyes"] + per["val"]["eyes"])) < 1e-12
    assert 0.05 < frac < 0.30
    for s in ("train", "val", "test"):
        assert per[s]["female_eyes"] + per[s]["male_eyes"] == per[s]["eyes"]
        assert per[s]["pos"] + per[s]["neg"] == per[s]["eyes"]
