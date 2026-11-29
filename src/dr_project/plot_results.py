"""Figures from completed runs (reads eye-level preds locally; writes only aggregate plots).

    python -m dr_project.plot_results --runs results/runs --out results/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

PRETTY = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet121", "vgg16_bn": "VGG16-BN", "vit_b_16": "ViT-B/16"}
COLORS = {"resnet50": "#1f77b4", "efficientnet_b0": "#d62728", "densenet121": "#2ca02c", "vgg16_bn": "#9467bd", "vit_b_16": "#ff7f0e"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def completed(runs_root: Path, exclude_tag="_smoke"):
    out = []
    for d in sorted(runs_root.iterdir()):
        if exclude_tag in d.name or not (d / "metrics.json").exists():
            continue
        meta = json.loads((d / "metadata.json").read_text())
        if meta.get("status") == "completed":
            out.append((d, meta, json.loads((d / "metrics.json").read_text())))
    return out


def roc_plot(runs, out: Path):
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    seen = set()
    for d, meta, m in runs:
        p = pd.read_csv(d / "preds_test.csv")
        fpr, tpr, _ = roc_curve(p.y, p.prob)
        lab = PRETTY[meta["model"]] if meta["model"] not in seen else None
        seen.add(meta["model"])
        ax.plot(fpr, tpr, color=COLORS[meta["model"]], lw=1, alpha=0.8, label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=0.6)
    ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.set_title("Test ROC (one curve per seed)")
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(out / "roc_test.png"); fig.savefig(out / "roc_test.pdf")
    plt.close(fig)


def subgroup_plot(per_run: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    models = list(dict.fromkeys(per_run.model))
    groups = [("auc", "Overall"), ("female_auc", "Female"), ("male_auc", "Male")]
    w = 0.8 / len(models)
    for i, mdl in enumerate(models):
        g = per_run[per_run.model == mdl]
        means = [g[k].mean() for k, _ in groups]
        sds = [g[k].std(ddof=1) if len(g) > 1 else 0 for k, _ in groups]
        ax.bar(np.arange(3) + i * w - 0.4 + w / 2, means, w, yerr=sds, capsize=2,
               color=COLORS[mdl], label=PRETTY[mdl])
    r = per_run.iloc[0]
    ax.set_xticks(range(3), [f"Overall\nn={r.test_n}\nDR={r.test_pos}", f"Female\nn={r.female_n}\nDR={r.female_pos}",
                             f"Male\nn={r.male_n}\nDR={r.male_pos}"], fontsize=7)
    lo = min(per_run[[k for k, _ in groups]].min()) - 0.03
    ax.set_ylim(max(0.5, lo), 0.85); ax.set_ylabel("Test ROC-AUC\n(mean ± SD over seeds)")
    ax.legend(frameon=False, fontsize=6.2, ncol=min(3, len(models)), loc="lower center", bbox_to_anchor=(0.5, 1.0),
              columnspacing=0.8, handlelength=1.2); fig.tight_layout(); fig.savefig(out / "subgroup_auc.png"); fig.savefig(out / "subgroup_auc.pdf")
    plt.close(fig)


def curves_plot(runs, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    for d, meta, _ in runs:
        h = pd.read_csv(d / "history.csv"); c = COLORS[meta["model"]]
        axes[0].plot(h.epoch, h.train_loss, color=c, lw=0.8, alpha=0.8)
        axes[1].plot(h.epoch, h.val_auc, color=c, lw=0.8, alpha=0.8)
    for mdl in dict.fromkeys(meta["model"] for _, meta, _ in runs):
        axes[1].plot([], [], color=COLORS[mdl], label=PRETTY[mdl])
    axes[0].set(xlabel="Epoch", ylabel="Train loss (weighted BCE)"); axes[1].set(xlabel="Epoch", ylabel="Validation AUC")
    axes[1].legend(frameon=False); fig.tight_layout(); fig.savefig(out / "training_curves.png"); fig.savefig(out / "training_curves.pdf")
    plt.close(fig)


def confusion_plot(runs, out: Path):
    models = list(dict.fromkeys(meta["model"] for _, meta, _ in runs))
    fig, axes = plt.subplots(1, len(models), figsize=(1.9 * len(models), 1.9))
    axes = np.atleast_1d(axes)
    for ax, mdl in zip(axes, models):
        ms = [m["test"] for _, meta, m in runs if meta["model"] == mdl]
        cm = np.array([[np.mean([t["tn"] for t in ms]), np.mean([t["fp"] for t in ms])],
                       [np.mean([t["fn"] for t in ms]), np.mean([t["tp"] for t in ms])]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["No DR", "DR"]); ax.set_yticks([0, 1], ["No DR", "DR"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{PRETTY[mdl]} (mean of {len(ms)} seeds)", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "confusion_test.png"); fig.savefig(out / "confusion_test.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs", type=Path)
    ap.add_argument("--per-run", default="results/tables/per_run_results.csv", type=Path)
    ap.add_argument("--out", default="results/figures", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    runs = completed(a.runs)
    roc_plot(runs, a.out); curves_plot(runs, a.out); confusion_plot(runs, a.out)
    subgroup_plot(pd.read_csv(a.per_run), a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
