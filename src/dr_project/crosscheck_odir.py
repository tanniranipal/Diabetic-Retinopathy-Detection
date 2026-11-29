"""Secondary label check: course eye-level `dr_class` / `male` vs ODIR per-eye diagnostic keywords.

The reference is a third-party CSV export of the ODIR-5K training annotations (columns: ID, Patient Sex,
Left-/Right-Diagnostic Keywords, N..O patient-level tags). It is NOT an official release, so agreement is
supporting evidence only. Output is aggregate counts only.

    python -m dr_project.crosscheck_odir --manifest data/manifest.csv --odir-csv data/ref/odir_keywords.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .utils import sha256_file, write_json

DR_RE = re.compile(r"(non ?proliferative retinopathy|proliferative (diabetic )?retinopathy|diabetic retinopathy)", re.I)


def keyword_dr(kw: str) -> int:
    """1 if an eye's keyword string names diabetic retinopathy (any NPDR/PDR grade); hypertensive excluded."""
    parts = [p.strip() for p in re.split(r"[，,;]", str(kw))]
    return int(any(DR_RE.search(p) and "hypertensive" not in p.lower() for p in parts))


def crosscheck(man: pd.DataFrame, ref: pd.DataFrame) -> dict:
    ref = ref.copy()
    ref["pid"] = ref["ID"].astype(str)
    eyes = []
    for eye, col in (("left", "Left-Diagnostic Keywords"), ("right", "Right-Diagnostic Keywords")):
        e = ref[["pid", "Patient Sex", "D", col]].rename(columns={col: "keywords"})
        e["eye"] = eye
        eyes.append(e)
    ref_eye = pd.concat(eyes, ignore_index=True)
    ref_eye["kw_dr"] = ref_eye.keywords.map(keyword_dr)
    ref_eye["ref_male"] = (ref_eye["Patient Sex"].str.strip().str.lower() == "male").astype(int)

    m = man[man.orig_split != "val"].merge(ref_eye, on=["pid", "eye"], how="left", indicator=True)
    matched = m[m._merge == "both"]
    out = {"reference_rows_patients": int(len(ref)), "course_eyes_excl_val": int(len(m)),
           "matched_eyes": int(len(matched)), "unmatched_eyes": int((m._merge == "left_only").sum())}
    ct = pd.crosstab(matched.dr_class, matched.kw_dr)
    out["dr_class_vs_keyword_dr"] = {f"dr_class={i}|kw_dr={j}": int(ct.loc[i, j]) for i in ct.index for j in ct.columns}
    out["eye_label_agreement_with_eye_keywords"] = float((matched.dr_class == matched.kw_dr).mean())
    out["eye_label_agreement_with_patient_D_tag"] = float((matched.dr_class == matched.D).mean())
    out["sex_agreement"] = float((matched.male == matched.ref_male).mean())
    # eyes where patient-level D=1 but this eye's keyword has no DR -> patient tag would mislabel the eye
    out["eyes_D1_but_no_dr_keyword"] = int(((matched.D == 1) & (matched.kw_dr == 0)).sum())
    out["of_those_course_label_0"] = int(((matched.D == 1) & (matched.kw_dr == 0) & (matched.dr_class == 0)).sum())
    # disagreement keyword examples (keywords only, no IDs)
    dis = matched[matched.dr_class != matched.kw_dr]
    out["n_disagreements"] = int(len(dis))
    out["disagreement_keyword_examples"] = dis.keywords.value_counts().head(15).to_dict()
    out["by_split_agreement"] = {s: float((g.dr_class == g.kw_dr).mean()) for s, g in matched.groupby("orig_split")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv", type=Path)
    ap.add_argument("--odir-csv", required=True, type=Path)
    ap.add_argument("--out", default="results/summaries/label_crosscheck.json", type=Path)
    a = ap.parse_args(argv)
    man = pd.read_csv(a.manifest, dtype={"pid": str})
    ref = pd.read_csv(a.odir_csv)
    rep = crosscheck(man, ref)
    rep["reference_csv_sha256"] = sha256_file(a.odir_csv)
    rep["reference_source"] = "third-party export of ODIR-5K training annotations (images_keywords_filtered.csv)"
    write_json(rep, a.out)
    for k, v in rep.items():
        if k != "disagreement_keyword_examples":
            print(k, v)
    print("examples", rep["disagreement_keyword_examples"])


if __name__ == "__main__":
    main()
