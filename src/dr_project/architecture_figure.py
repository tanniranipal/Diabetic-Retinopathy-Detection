"""Pipeline/architecture diagram for the report (no patient images used).

    python -m dr_project.architecture_figure --out results/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BOXES = [
    ("Fundus photo\n(one eye)\n200×200 RGB", "#eeeeee"),
    ("Resize 224×224\nImageNet norm.\n(train: flip, rot ±15°,\nbright./contrast)", "#e8f0fb"),
    ("ImageNet backbone\nResNet50 | EfficientNet-B0\n(required)\nDenseNet121 | VGG16-BN\n| ViT-B/16", "#d6e6f7"),
    ("Pooled feature /\n[CLS] token\n→ Linear → 1 logit", "#d6e6f7"),
    ("σ(logit) = P(DR)\nthreshold t*\n(Youden J on val)", "#fde9d9"),
]


def draw(out: Path):
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    ax.set_xlim(-0.05, 10.05); ax.set_ylim(0, 2); ax.axis("off")
    w, h, gap = 1.7, 1.45, 0.3
    xs = [0.05 + i * (w + gap) for i in range(len(BOXES))]
    for x, (txt, col) in zip(xs, BOXES):
        ax.add_patch(FancyBboxPatch((x, 0.28), w, h, boxstyle="round,pad=0.02", fc=col, ec="#444444", lw=0.8))
        ax.text(x + w / 2, 0.28 + h / 2, txt, ha="center", va="center", fontsize=6.2)
    for x in xs[:-1]:
        ax.annotate("", xy=(x + w + gap - 0.03, 1.0), xytext=(x + w + 0.03, 1.0),
                    arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.text(5.0, 0.05, "Training: AdamW (lr 1e-4, wd 1e-4), BCE with train-only pos_weight, AMP, early stop on val AUC "
            "(patience 5, ≤30 epochs)", ha="center", va="center", fontsize=6.2, style="italic")
    fig.tight_layout(pad=0.1)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "architecture.pdf"); fig.savefig(out / "architecture.png", dpi=300)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/figures", type=Path)
    draw(ap.parse_args(argv).out)


if __name__ == "__main__":
    main()
