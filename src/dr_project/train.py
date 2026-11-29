"""Train one (model, seed) run, select the checkpoint on validation AUC, then do the single
locked test evaluation with a validation-chosen threshold.

    python -m dr_project.train --config configs/resnet50.yaml --seed 42 \
        --data-root data/raw/ODIR_Data --splits data/splits.csv --out-root results/runs
"""
from __future__ import annotations

import argparse
import copy
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .datasets import FundusDataset, build_transforms
from .metrics import evaluate_predictions, patient_bootstrap, safe_auc, youden_threshold
from .models import build_model
from .utils import config_hash, env_info, git_commit, set_seed, sha256_file, write_json


def predict(model, loader, device, amp: bool) -> np.ndarray:
    model.eval()
    out = np.zeros(len(loader.dataset), dtype=np.float64)
    with torch.no_grad():
        for x, _, idx in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logit = model(x.to(device, non_blocking=True)).squeeze(1)
            out[idx.numpy()] = torch.sigmoid(logit.float()).cpu().numpy()
    return out


def run(cfg: dict, seed: int, data_root: Path, splits_path: Path, out_root: Path,
        max_epochs: int | None = None, max_batches: int | None = None, tag: str = "") -> Path:
    t0 = time.time()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    epochs = max_epochs or cfg["max_epochs"]

    splits = pd.read_csv(splits_path, dtype={"pid": str})
    parts = {s: splits[splits.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    job = env_info().get("slurm_job_id") or "local"
    run_dir = Path(out_root) / f"{cfg['model']}_s{seed}{tag}_{stamp}_{job}"
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run

    meta = {"run_id": run_dir.name, "model": cfg["model"], "seed": seed, "config": cfg,
            "config_hash": config_hash(cfg), "splits_path": str(splits_path),
            "splits_sha256": sha256_file(splits_path), "git_commit": git_commit(),
            "start_utc": stamp, "env": env_info(), "max_epochs_effective": epochs,
            "max_batches": max_batches, "status": "running",
            "n": {s: int(len(d)) for s, d in parts.items()}}
    write_json(meta, run_dir / "metadata.json")
    try:
        g = torch.Generator().manual_seed(seed)
        nw = int(cfg.get("num_workers", 4))
        ds = {s: FundusDataset(parts[s], data_root, build_transforms(cfg, train=(s == "train"))) for s in parts}
        dl_train = DataLoader(ds["train"], batch_size=cfg["batch_size"], shuffle=True, num_workers=nw,
                              generator=g, drop_last=True, pin_memory=True, persistent_workers=nw > 0)
        dl_eval = {s: DataLoader(ds[s], batch_size=128, shuffle=False, num_workers=nw, pin_memory=True)
                   for s in ("val", "test")}

        model, minfo = build_model(cfg["model"], pretrained=cfg.get("pretrained", True))
        model.to(device)
        meta["model_info"] = minfo
        ytr = parts["train"].dr_class.to_numpy()
        pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
        meta["pos_weight"] = pos_weight
        crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        yval = parts["val"].dr_class.to_numpy()

        hist, best_auc, best_epoch, best_state, bad = [], -1.0, -1, None, 0
        for ep in range(1, epochs + 1):
            te = time.time(); model.train(); tot, nb = 0.0, 0
            for b, (x, y, _) in enumerate(dl_train):
                if max_batches and b >= max_batches:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    loss = crit(model(x).squeeze(1), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tot += loss.item(); nb += 1
            pv = predict(model, dl_eval["val"], device, amp)
            val_loss = float(torch.nn.functional.binary_cross_entropy(
                torch.tensor(pv).clamp(1e-7, 1 - 1e-7), torch.tensor(yval, dtype=torch.float64)))
            vauc = safe_auc(yval, pv)
            hist.append(dict(epoch=ep, train_loss=tot / max(nb, 1), val_loss_unweighted=val_loss, val_auc=vauc,
                             lr=opt.param_groups[0]["lr"], epoch_sec=time.time() - te))
            print(f"[{cfg['model']} s{seed}] ep {ep} train_loss {tot/max(nb,1):.4f} val_loss {val_loss:.4f} "
                  f"val_auc {vauc:.4f} ({time.time()-te:.1f}s)", flush=True)
            pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
            if vauc > best_auc:
                best_auc, best_epoch, bad = vauc, ep, 0
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"state_dict": best_state, "epoch": ep, "val_auc": vauc, "config": cfg, "seed": seed},
                           run_dir / "best.pt")
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    print(f"early stop at epoch {ep} (best {best_epoch})", flush=True)
                    break
        train_sec = time.time() - t0

        # ---- locked evaluation: best-val checkpoint, val-chosen threshold, then test once ----
        model.load_state_dict(best_state)
        preds = {}
        for s in ("val", "test"):
            p = predict(model, dl_eval[s], device, amp)
            preds[s] = parts[s][["pid", "eye", "male", "dr_class"]].rename(columns={"dr_class": "y"}).assign(prob=p)
            preds[s].to_csv(run_dir / f"preds_{s}.csv", index=False)  # git-ignored (eye-level)
        thr = youden_threshold(preds["val"].y, preds["val"].prob)
        bcfg = cfg.get("bootstrap", {})
        metrics = {
            "threshold_rule": "youden_on_val", "threshold": thr, "best_epoch": best_epoch, "best_val_auc": best_auc,
            "val": evaluate_predictions(preds["val"], thr),
            "test": evaluate_predictions(preds["test"], thr),
            "test_bootstrap": patient_bootstrap(preds["test"], thr, n_rep=bcfg.get("n_replicates", 1000),
                                                seed=bcfg.get("seed", 2026)),
        }
        write_json(metrics, run_dir / "metrics.json")
        meta.update(status="completed", best_epoch=best_epoch, best_val_auc=best_auc, epochs_run=len(hist),
                    train_seconds=train_sec, total_seconds=time.time() - t0,
                    end_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                    checkpoint="best.pt", checkpoint_sha256=sha256_file(run_dir / "best.pt"),
                    max_gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else None)
        write_json(meta, run_dir / "metadata.json")
        t = metrics["test"]
        print(f"DONE {run_dir.name} test auc {t['auc']:.4f} sens {t['sensitivity']:.4f} spec {t['specificity']:.4f} "
              f"F-auc {t['female_auc']:.4f} M-auc {t['male_auc']:.4f} thr {thr:.4f}", flush=True)
        return run_dir
    except Exception:
        meta.update(status="failed", error=traceback.format_exc(), total_seconds=time.time() - t0)
        write_json(meta, run_dir / "metadata.json")
        raise


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--splits", default="data/splits.csv", type=Path)
    ap.add_argument("--out-root", default="results/runs", type=Path)
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--max-batches", type=int, default=None, help="limit train batches/epoch (smoke tests only)")
    ap.add_argument("--tag", default="", help="suffix for run id, e.g. _smoke")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    if a.no_pretrained:
        cfg["pretrained"] = False
    run(cfg, a.seed, a.data_root, a.splits, a.out_root, a.max_epochs, a.max_batches, a.tag)


if __name__ == "__main__":
    main()
