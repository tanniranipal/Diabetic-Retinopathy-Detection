import numpy as np
import torch

from dr_project.datasets import FundusDataset, build_transforms
from dr_project.make_manifest import build_manifest

CFG = {"img_size": 224, "augment": {"hflip": 0.5, "rotation_deg": 15, "brightness": 0.1, "contrast": 0.1}}


def test_shape_and_normalization(synth_root):
    df, _ = build_manifest(synth_root)
    ds = FundusDataset(df[df.orig_split == "test"].head(8), synth_root, build_transforms(CFG, train=False))
    x, y, i = ds[0]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert y.item() in (0.0, 1.0) and i == 0
    t = build_transforms(CFG, train=False)(np.zeros((32, 32, 3), np.uint8))
    expect = torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225])
    assert torch.allclose(t[:, 0, 0], expect, atol=1e-4)


def test_eval_transform_deterministic(synth_root):
    df, _ = build_manifest(synth_root)
    ds = FundusDataset(df.head(2), synth_root, build_transforms(CFG, train=False))
    assert torch.equal(ds[0][0], ds[0][0])


def test_train_transform_shape(synth_root):
    df, _ = build_manifest(synth_root)
    ds = FundusDataset(df.head(2), synth_root, build_transforms(CFG, train=True))
    assert ds[0][0].shape == (3, 224, 224)
