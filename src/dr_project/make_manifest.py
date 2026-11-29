"""Build an eye-level manifest and an aggregate data audit from the course ODIR npz files.

    python -m dr_project.make_manifest --data-root <.../ODIR_Data>

The manifest (patient IDs, labels, sex) stays out of Git; the audit JSON is aggregate-only.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import IMAGE_KEY, LABEL_KEY, SEX_KEY, SUBTYPE_KEY, load_npz, sha256_file, write_json

SPLITS = ("train", "val", "test")


def parse_name(stem: str) -> tuple[str, str]:
    pid, eye = stem.rsplit("_", 1)
    if eye not in ("left", "right"):
        raise ValueError(f"unexpected eye token in {stem!r}")
    return pid, eye


def build_manifest(data_root: Path) -> tuple[pd.DataFrame, list[dict]]:
    rows, errors = [], []
    for split in SPLITS:
        for p in sorted((Path(data_root) / split).glob("*.npz")):
            try:
                pid, eye = parse_name(p.stem)
                d = load_npz(p)
                img = d[IMAGE_KEY]
                rows.append(dict(
                    orig_split=split, pid=pid, eye=eye, relpath=f"{split}/{p.name}",
                    dr_class=int(d[LABEL_KEY]), dr_subtype=str(d[SUBTYPE_KEY]), male=int(d[SEX_KEY]),
                    height=int(img.shape[0]), width=int(img.shape[1]),
                    channels=int(img.shape[2]) if img.ndim == 3 else 1, dtype=str(img.dtype),
                    img_md5=hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest(),
                    mean_intensity=float(img.mean()),
                ))
            except Exception as e:  # corrupt / unreadable / malformed
                errors.append(dict(file=f"{split}/{p.name}", error=repr(e)))
    return pd.DataFrame(rows), errors


def _sex_label_counts(g: pd.DataFrame) -> dict:
    return {
        "eyes": int(len(g)), "patients": int(g.pid.nunique()),
        "pos": int(g.dr_class.sum()), "neg": int((g.dr_class == 0).sum()),
        "female_pos": int(((g.male == 0) & (g.dr_class == 1)).sum()),
        "female_neg": int(((g.male == 0) & (g.dr_class == 0)).sum()),
        "male_pos": int(((g.male == 1) & (g.dr_class == 1)).sum()),
        "male_neg": int(((g.male == 1) & (g.dr_class == 0)).sum()),
    }


def audit(df: pd.DataFrame, errors: list[dict]) -> dict:
    out: dict = {"n_files_read": int(len(df)), "n_unreadable": len(errors), "unreadable": errors}
    out["counts_by_split"] = {s: _sex_label_counts(g) for s, g in df.groupby("orig_split")}
    out["label_vs_subtype"] = {f"{a}|{b}": int(v) for (a, b), v in df.groupby(["dr_subtype", "dr_class"]).size().items()}
    out["label_values"] = sorted(int(x) for x in df.dr_class.unique())
    out["sex_values"] = sorted(int(x) for x in df.male.unique())
    out["image_shapes"] = {f"{h}x{w}x{c}": int(v) for (h, w, c), v in df.groupby(["height", "width", "channels"]).size().items()}
    out["dtypes"] = {k: int(v) for k, v in df.dtype.value_counts().items()}
    out["near_blank_images"] = int((df.mean_intensity < 1.0).sum())

    sp = df.groupby("pid").orig_split.agg(lambda s: "|".join(sorted(set(s))))
    out["pids_by_split_membership"] = {k: int(v) for k, v in sp.value_counts().items()}

    md5 = {s: set(g.img_md5) for s, g in df.groupby("orig_split")}
    out["exact_image_overlap"] = {f"{a}&{b}": len(md5.get(a, set()) & md5.get(b, set()))
                                  for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    out["exact_duplicates_within_split"] = {s: int(g.img_md5.duplicated().sum()) for s, g in df.groupby("orig_split")}
    out["val_images_total"] = len(md5.get("val", set()))
    out["val_is_subset_of_test"] = md5.get("val", set()) <= md5.get("test", set())

    # metadata agreement for duplicated val/test images
    if out["exact_image_overlap"]["val&test"]:
        v = df[df.orig_split == "val"][["img_md5", "pid", "eye", "dr_class", "male"]]
        t = df[df.orig_split == "test"][["img_md5", "pid", "eye", "dr_class", "male"]]
        m = v.merge(t, on="img_md5", suffixes=("_v", "_t"))
        out["val_test_duplicate_metadata_agreement"] = {
            c: float((m[f"{c}_v"] == m[f"{c}_t"]).mean()) for c in ("pid", "eye", "dr_class", "male")}

    per_patient = df.groupby(["orig_split", "pid"])
    out["patients_sex_inconsistent"] = int((per_patient.male.nunique() > 1).sum())
    sizes = per_patient.size()
    out["eyes_per_patient_within_split"] = {str(k): int(v) for k, v in sizes.value_counts().items()}
    two = sizes[sizes == 2].index
    nun = per_patient.dr_class.nunique().loc[two]
    out["two_eye_patients"] = int(len(nun))
    out["two_eye_patients_label_discordant"] = int((nun > 1).sum())
    out["duplicate_pid_eye_within_split"] = int((df.groupby(["orig_split", "pid", "eye"]).size() > 1).sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-manifest", default="data/manifest.csv", type=Path)
    ap.add_argument("--out-audit", default="results/summaries/data_audit.json", type=Path)
    a = ap.parse_args(argv)
    df, errors = build_manifest(a.data_root)
    a.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_manifest, index=False)
    rep = audit(df, errors)
    rep["manifest_sha256"] = sha256_file(a.out_manifest)
    write_json(rep, a.out_audit)
    for k in ("n_files_read", "n_unreadable", "exact_image_overlap", "val_is_subset_of_test",
              "two_eye_patients", "two_eye_patients_label_discordant", "label_vs_subtype"):
        print(k, rep[k])


if __name__ == "__main__":
    main()
