import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _write(path, img, label, male):
    np.savez(path, slo_fundus=img, dr_class=np.int64(label), male=np.int64(male),
             dr_subtype=np.array("pdr" if label else "no.dr.diagnosis"), race=np.int64(0))


@pytest.fixture
def repo_root():
    return ROOT


@pytest.fixture
def synth_root(tmp_path):
    """Synthetic ODIR-like tree. Positives carry a bright blob so a model can learn.
    Official val = copies of some test images (mirrors the real course data)."""
    rng = np.random.default_rng(0)
    root = tmp_path / "ODIR_Data"
    imgs = {}
    for split, pids in (("train", range(0, 60)), ("test", range(100, 130))):
        (root / split).mkdir(parents=True)
        for pid in pids:
            male = pid % 2
            for eye in ("left", "right"):
                label = int(rng.random() < 0.35)
                img = rng.integers(0, 120, (32, 32, 3), dtype=np.uint8)
                if label:
                    img[8:20, 8:20] = 250
                _write(root / split / f"{pid}_{eye}.npz", img, label, male)
                imgs[(split, pid, eye)] = (img, label, male)
    (root / "val").mkdir()
    for pid in range(100, 110):
        for eye in ("left", "right"):
            img, label, male = imgs[("test", pid, eye)]
            _write(root / "val" / f"{pid}_{eye}.npz", img, label, male)
    return root
