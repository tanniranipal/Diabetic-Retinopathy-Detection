"""Collect completed runs into the experiment registry and the main results tables.

    python -m dr_project.aggregate --runs results/runs --exclude-tag _smoke
Outputs (aggregate only, safe to commit):
    results/summaries/experiment_registry.csv
    results/tables/per_run_results.csv
    results/tables/main_results.csv     (mean ± SD over seeds per model)
    results/tables/main_results.md / .tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["auc", "sensitivity", "specificity", "female_auc", "male_auc", "auc_gap_abs"]
PRETTY = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet121", "vgg16_bn": "VGG16-BN", "vit_b_16": "ViT-B/16"}


def load_runs(runs_root: Path, exclude_tag: str | None):
    reg, res = [], []
    for d in sorted(Path(runs_root).iterdir()):
        mp = d / "metadata.json"
        if not mp.exists() or (exclude_tag and exclude_tag in d.name):
            continue
        meta = json.loads(mp.read_text())
        row = {k: meta.get(k) for k in ("run_id", "status", "model", "seed", "config_hash", "splits_sha256",
                                        "git_commit", "best_epoch", "best_val_auc", "epochs_run",
                                        "train_seconds", "checkpoint_sha256", "max_gpu_mem_gb")}
        env = meta.get("env", {})
        row.update(slurm_job_id=env.get("slurm_job_id"), slurm_array_job_id=env.get("slurm_array_job_id"),
                   slurm_array_task_id=env.get("slurm_array_task_id"), gpu=env.get("gpu"),
                   node=env.get("slurm_job_nodelist"), torch=env.get("torch"),
                   pretrained_weights=(meta.get("model_info") or {}).get("pretrained_weights"),
                   run_path=str(d), failure_reason=(meta.get("error") or "").strip().splitlines()[-1:] or None)
        if isinstance(row["failure_reason"], list):
            row["failure_reason"] = row["failure_reason"][0] if row["failure_reason"] else None
        mfile = d / "metrics.json"
        if meta.get("status") == "completed" and mfile.exists():
            m = json.loads(mfile.read_text())
            t, b = m["test"], m["test_bootstrap"]
            r = {"model": meta["model"], "seed": meta["seed"], "run_id": meta["run_id"], "threshold": m["threshold"],
                 "best_epoch": m["best_epoch"], "val_auc": m["best_val_auc"], "test_n": t["n"],
                 "test_pos": t["n_pos"], "test_neg": t["n_neg"],
                 "female_n": t["female_n"], "female_pos": t["female_n_pos"],
                 "male_n": t["male_n"], "male_pos": t["male_n_pos"]}
            for k in METRICS:
                r[k] = t[k]; r[f"{k}_lo"] = b[k]["lo"]; r[f"{k}_hi"] = b[k]["hi"]
            row.update({f"test_{k}": t[k] for k in METRICS})
            res.append(r)
        reg.append(row)
    return pd.DataFrame(reg), pd.DataFrame(res)


def summarize(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in per_run.groupby("model", sort=False):
        r = {"model": model, "n_seeds": len(g), "seeds": ",".join(str(s) for s in sorted(g.seed)),
             "test_n": int(g.test_n.iloc[0])}
        for k in METRICS + ["threshold", "val_auc"]:
            r[f"{k}_mean"] = g[k].mean(); r[f"{k}_sd"] = g[k].std(ddof=1) if len(g) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def to_markdown(summary: pd.DataFrame) -> str:
    cols = ["auc", "sensitivity", "specificity", "female_auc", "male_auc", "auc_gap_abs", "threshold"]
    head = "| Model | Seeds | " + " | ".join(cols) + " | Test N |\n|" + "---|" * (len(cols) + 3) + "\n"
    body = ""
    for _, r in summary.iterrows():
        cells = [f"{r[f'{c}_mean']:.3f} ± {r[f'{c}_sd']:.3f}" for c in cols]
        body += f"| {PRETTY.get(r.model, r.model)} | {r.n_seeds} | " + " | ".join(cells) + f" | {r.test_n} |\n"
    return head + body


def to_latex(summary: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Model & AUC & Sens. & Spec. & Female AUC & Male AUC & $|\Delta|$ \\", r"\midrule"]
    for _, r in summary.iterrows():
        cells = [f"{r[f'{c}_mean']:.3f}$\\pm${r[f'{c}_sd']:.3f}" for c in METRICS]
        lines.append(f"{PRETTY.get(r.model, r.model)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs", type=Path)
    ap.add_argument("--exclude-tag", default="_smoke")
    ap.add_argument("--out", default="results", type=Path)
    a = ap.parse_args(argv)
    reg, per = load_runs(a.runs, a.exclude_tag)
    (a.out / "summaries").mkdir(parents=True, exist_ok=True); (a.out / "tables").mkdir(parents=True, exist_ok=True)
    reg.to_csv(a.out / "summaries" / "experiment_registry.csv", index=False)
    if per.empty:
        print("no completed runs"); return
    order = {m: i for i, m in enumerate(PRETTY)}
    per = per.sort_values(["model", "seed"], key=lambda s: s.map(order) if s.name == "model" else s)
    per.to_csv(a.out / "tables" / "per_run_results.csv", index=False)
    summ = summarize(per)
    summ.to_csv(a.out / "tables" / "main_results.csv", index=False)
    (a.out / "tables" / "main_results.md").write_text(to_markdown(summ))
    (a.out / "tables" / "main_results.tex").write_text(to_latex(summ))
    print(to_markdown(summ))


if __name__ == "__main__":
    main()
