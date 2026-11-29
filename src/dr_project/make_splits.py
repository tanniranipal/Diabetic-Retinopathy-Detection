"""Deterministic patient-grouped train/val split carved from the official train set.

- Official `test` stays intact and is used for the final locked evaluation only.
- Official `val` is DISCARDED: all of its images are byte-identical copies of test images
  (docs/dataset_verification.md), so tuning on it would leak test data.
- Validation ~15% of official-train eyes via StratifiedGroupKFold (groups = patient ID,
  strata = DR label x sex). Fold sizes are not exactly 15%: all candidate folds are scored
  on size/label/sex deviation, the best is chosen deterministically, and actual ratios are reported.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .utils import sha256_file, write_json

TARGET_VAL_FRAC = 0.15
PAIRS = [("train", "val"), ("train", "test"), ("val", "test")]


def make_splits(manifest: pd.DataFrame, seed: int = 42, n_splits: int = 7,
                target_val_frac: float = TARGET_VAL_FRAC) -> tuple[pd.DataFrame, dict]:
    dev = manifest[manifest.orig_split == "train"].sort_values(["pid", "eye"]).reset_index(drop=True)
    test = manifest[manifest.orig_split == "test"].sort_values(["pid", "eye"]).reset_index(drop=True)
    strata = dev.dr_class.astype(int) * 2 + dev.male.astype(int)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    pos_rate, male_rate = dev.dr_class.mean(), dev.male.mean()
    cands = []
    for k, (_, va_idx) in enumerate(sgkf.split(dev, strata, groups=dev.pid)):
        va = dev.iloc[va_idx]
        frac = len(va) / len(dev)
        score = abs(frac - target_val_frac) + abs(va.dr_class.mean() - pos_rate) + abs(va.male.mean() - male_rate)
        cands.append(dict(fold=k, val_eyes=int(len(va)), val_frac=float(frac),
                          val_pos_rate=float(va.dr_class.mean()), val_male_rate=float(va.male.mean()),
                          score=float(score), idx=va_idx))
    best = min(cands, key=lambda c: (c["score"], c["fold"]))

    dev["split"] = "train"
    dev.loc[best["idx"], "split"] = "val"
    test["split"] = "test"
    out = pd.concat([dev, test], ignore_index=True)
    for c in cands:
        c.pop("idx")
    info = {"seed": seed, "n_splits": n_splits, "target_val_frac": target_val_frac,
            "selection_rule": "min |val_frac-0.15| + |pos_rate diff| + |male_rate diff| over SGKF folds (train labels only)",
            "chosen_fold": best["fold"], "candidate_folds": cands,
            "excluded": {"official_val_eyes": int((manifest.orig_split == "val").sum()),
                         "reason": "official val images are byte-identical copies of official test images"}}
    info.update(split_summary(out))
    return out, info


def split_summary(df: pd.DataFrame) -> dict:
    per = {}
    for s, g in df.groupby("split"):
        per[s] = {
            "eyes": int(len(g)), "patients": int(g.pid.nunique()),
            "pos": int(g.dr_class.sum()), "neg": int((g.dr_class == 0).sum()), "pos_rate": float(g.dr_class.mean()),
            "female_eyes": int((g.male == 0).sum()), "male_eyes": int((g.male == 1).sum()),
            "male_rate": float(g.male.mean()),
            "female_pos": int(((g.male == 0) & (g.dr_class == 1)).sum()),
            "female_neg": int(((g.male == 0) & (g.dr_class == 0)).sum()),
            "male_pos": int(((g.male == 1) & (g.dr_class == 1)).sum()),
            "male_neg": int(((g.male == 1) & (g.dr_class == 0)).sum()),
        }
    pids = {s: set(g.pid) for s, g in df.groupby("split")}
    res = {
        "per_split": per,
        "actual_val_frac_of_official_train_eyes": per["val"]["eyes"] / (per["train"]["eyes"] + per["val"]["eyes"]),
        "actual_val_frac_of_official_train_patients":
            per["val"]["patients"] / (per["train"]["patients"] + per["val"]["patients"]),
        "patient_overlap": {f"{a}&{b}": len(pids.get(a, set()) & pids.get(b, set())) for a, b in PAIRS},
    }
    if "img_md5" in df:
        md5 = {s: set(g.img_md5) for s, g in df.groupby("split")}
        res["image_overlap"] = {f"{a}&{b}": len(md5.get(a, set()) & md5.get(b, set())) for a, b in PAIRS}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv", type=Path)
    ap.add_argument("--out", default="data/splits.csv", type=Path)
    ap.add_argument("--out-summary", default="results/summaries/split_summary.json", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    man = pd.read_csv(a.manifest, dtype={"pid": str})
    df, info = make_splits(man, seed=a.seed)
    if any(info["patient_overlap"].values()) or any(info.get("image_overlap", {}).values()):
        raise SystemExit(f"LEAK: {info['patient_overlap']} {info.get('image_overlap')}")
    cols = ["split", "orig_split", "pid", "eye", "relpath", "dr_class", "male", "img_md5"]
    df[cols].to_csv(a.out, index=False)
    info["splits_sha256"] = sha256_file(a.out)
    info["manifest_sha256"] = sha256_file(a.manifest)
    write_json(info, a.out_summary)
    for s, v in info["per_split"].items():
        print(s, v)
    print("val frac (eyes)", round(info["actual_val_frac_of_official_train_eyes"], 4),
          "overlap", info["patient_overlap"], info.get("image_overlap"))


if __name__ == "__main__":
    main()
