"""Metrics: AUC from probabilities, thresholded sens/spec, sex subgroups, patient bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def safe_auc(y, p) -> float:
    """ROC-AUC from continuous scores; NaN when only one class is present (undefined)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(p, dtype=float)))


def youden_threshold(y, p) -> float:
    """Threshold maximizing sensitivity + specificity - 1. Call on VALIDATION data only."""
    fpr, tpr, thr = roc_curve(np.asarray(y), np.asarray(p, dtype=float))
    j = tpr - fpr
    k = int(np.argmax(j))  # first max -> deterministic
    t = float(thr[k])
    return min(t, 1.0) if np.isfinite(t) else 1.0


def sens_spec(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p, dtype=float) >= threshold).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan")}


def evaluate_predictions(df: pd.DataFrame, threshold: float) -> dict:
    """df columns: y, prob, male (1/0). Eye-level metrics."""
    out = {"n": int(len(df)), "n_pos": int(df.y.sum()), "n_neg": int((df.y == 0).sum()),
           "threshold": float(threshold), "auc": safe_auc(df.y, df.prob)}
    out.update(sens_spec(df.y, df.prob, threshold))
    for name, val in (("female", 0), ("male", 1)):
        g = df[df.male == val]
        out[f"{name}_n"] = int(len(g)); out[f"{name}_n_pos"] = int(g.y.sum()); out[f"{name}_n_neg"] = int((g.y == 0).sum())
        out[f"{name}_auc"] = safe_auc(g.y, g.prob)
        ss = sens_spec(g.y, g.prob, threshold)
        out[f"{name}_sensitivity"] = ss["sensitivity"]; out[f"{name}_specificity"] = ss["specificity"]
    fa, ma = out["female_auc"], out["male_auc"]
    out["auc_gap_abs"] = abs(fa - ma) if np.isfinite(fa) and np.isfinite(ma) else float("nan")
    return out


BOOT_KEYS = ("auc", "sensitivity", "specificity", "female_auc", "male_auc", "auc_gap_abs")


def patient_bootstrap(df: pd.DataFrame, threshold: float, n_rep: int = 1000, seed: int = 2026,
                      alpha: float = 0.05) -> dict:
    """Percentile CIs resampling PATIENTS (all eyes of a sampled patient move together)."""
    rng = np.random.default_rng(seed)
    pids = df.pid.unique()
    groups = {pid: idx for pid, idx in df.groupby("pid").indices.items()}
    vals = {k: [] for k in BOOT_KEYS}
    for _ in range(n_rep):
        samp = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([groups[p] for p in samp])
        m = evaluate_predictions(df.iloc[idx], threshold)
        for k in BOOT_KEYS:
            vals[k].append(m[k])
    out = {"n_replicates": n_rep, "seed": seed, "unit": "patient", "n_patients": int(len(pids))}
    for k, v in vals.items():
        v = np.asarray(v, dtype=float)
        ok = v[np.isfinite(v)]
        out[k] = {"lo": float(np.quantile(ok, alpha / 2)) if len(ok) else float("nan"),
                  "hi": float(np.quantile(ok, 1 - alpha / 2)) if len(ok) else float("nan"),
                  "n_undefined": int((~np.isfinite(v)).sum())}
    return out
