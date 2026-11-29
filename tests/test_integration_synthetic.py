"""No-GPU end-to-end: manifest -> splits -> train 2 epochs -> locked eval -> aggregate."""
import json

import yaml

from dr_project import aggregate, make_manifest, make_splits, train


def test_end_to_end(synth_root, tmp_path, repo_root):
    man, spl = tmp_path / "manifest.csv", tmp_path / "splits.csv"
    make_manifest.main(["--data-root", str(synth_root), "--out-manifest", str(man),
                        "--out-audit", str(tmp_path / "a.json")])
    make_splits.main(["--manifest", str(man), "--out", str(spl), "--out-summary", str(tmp_path / "s.json")])
    cfg = yaml.safe_load((repo_root / "configs" / "efficientnet_b0.yaml").read_text())
    cfg.update(pretrained=False, img_size=64, batch_size=8, num_workers=0, max_epochs=2,
               bootstrap={"n_replicates": 20, "seed": 1})
    runs = tmp_path / "runs"
    d = train.run(cfg, 42, synth_root, spl, runs)
    meta = json.loads((d / "metadata.json").read_text())
    m = json.loads((d / "metrics.json").read_text())
    assert meta["status"] == "completed" and meta["splits_sha256"]
    assert m["test"]["n"] == 60 and 0 <= m["threshold"] <= 1
    assert m["threshold"] == m["val"]["threshold"]  # threshold chosen on val
    for f in ("history.csv", "preds_val.csv", "preds_test.csv", "best.pt"):
        assert (d / f).stat().st_size > 0
    aggregate.main(["--runs", str(runs), "--out", str(tmp_path / "res")])
    assert (tmp_path / "res" / "tables" / "main_results.csv").stat().st_size > 0
