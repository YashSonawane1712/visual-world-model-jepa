"""Training driver: early stopping on validation objective, resumable, fully logged."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import PendulumWindowDataset
from src.models.world_model import WorldModel
from src.training.engine import NonFiniteLossError, evaluate_epoch, train_one_epoch
from src.utils.checkpoint import load_checkpoint, pick_device, save_checkpoint, sha256_file
from src.utils.config import config_hash, dump_config, get_dir
from src.utils.logging import CSVLogger, collect_env_info, get_logger, write_json
from src.utils.seed import make_generator, set_seed


def run_dirs(cfg: dict) -> tuple[Path, Path]:
    name = cfg["run_name"]
    return get_dir(cfg, "ckpt_dir") / name, get_dir(cfg, "log_dir") / name


def train(cfg: dict, resume: bool = False, device: str | None = None) -> dict:
    log = get_logger()
    tc = cfg["train"]
    set_seed(cfg["seed"], tc.get("deterministic_algos", False))
    dev = pick_device(device)
    ckpt_dir, log_dir = run_dirs(cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    K = int(tc["horizon_K"])
    ds_tr = PendulumWindowDataset(cfg, "train", K, cfg["data"]["window_stride_train"])
    ds_va = PendulumWindowDataset(cfg, "val", K, cfg["data"]["window_stride_eval"])
    g = make_generator(cfg["seed"])
    dl_tr = DataLoader(ds_tr, tc["batch_size"], shuffle=True, drop_last=True, generator=g,
                       num_workers=tc["num_workers"])
    dl_va = DataLoader(ds_va, tc["batch_size"], shuffle=False, num_workers=tc["num_workers"])

    model = WorldModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    params = model.count_parameters()
    log.info(f"run={cfg['run_name']} device={dev} train_windows={len(ds_tr)} val_windows={len(ds_va)} "
             f"trainable_params={params['trainable']:,}")

    start_epoch, best_val, bad, history = 1, float("inf"), 0, []
    last_path, best_path = ckpt_dir / "last_model.pt", ckpt_dir / "best_model.pt"
    if resume and last_path.exists():
        st = load_checkpoint(last_path, dev)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        start_epoch, best_val, bad, history = st["epoch"] + 1, st["best_val"], st["bad_epochs"], st["history"]
        log.info(f"resumed from epoch {st['epoch']}")

    dump_config(cfg, ckpt_dir / "model_config.yaml")
    train_csv = CSVLogger(log_dir / "train_log.csv", overwrite=not resume)
    val_csv = CSVLogger(log_dir / "validation_log.csv", overwrite=not resume)
    stop_reason, t0 = "max_epochs", time.time()

    for epoch in range(start_epoch, tc["epochs"] + 1):
        try:
            tr = train_one_epoch(model, dl_tr, opt, cfg, dev, epoch)
        except NonFiniteLossError as e:
            stop_reason = f"non_finite_loss: {e}"
            log.info(stop_reason)
            break
        va = evaluate_epoch(model, dl_va, cfg, dev)
        train_csv.log({"epoch": epoch, **tr})
        val_csv.log({"epoch": epoch, **va})
        history.append({"epoch": epoch, "train": tr, "val": va})
        log.info(f"epoch {epoch:03d} train {tc['monitor']}={tr[tc['monitor']]:.4f} "
                 f"val {tc['monitor']}={va[tc['monitor']]:.4f} latent_std={va['latent_std']:.3f}")

        improved = va[tc["monitor"]] < best_val
        if improved:
            best_val, bad = va[tc["monitor"]], 0
        else:
            bad += 1
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                 "best_val": best_val, "bad_epochs": bad, "cfg": cfg, "history": history}
        save_checkpoint(last_path, state)
        if improved:
            save_checkpoint(best_path, state)

        if va["latent_std"] < tc["collapse_std_threshold"]:
            stop_reason = f"collapsed_latents (val latent std {va['latent_std']:.2e})"
            log.info(stop_reason)
            break
        if bad >= tc["patience"]:
            stop_reason = f"early_stopping (no val improvement for {bad} epochs)"
            log.info(stop_reason)
            break

    summary = {"run_name": cfg["run_name"], "stop_reason": stop_reason, "best_val": best_val,
               "epochs_completed": len(history), "train_seconds": time.time() - t0,
               "device": str(dev), "params": params, "config_hash": config_hash(cfg),
               "best_checkpoint": str(best_path) if best_path.exists() else None,
               "best_checkpoint_sha256": sha256_file(best_path) if best_path.exists() else None}
    write_json({**summary, "seed": cfg["seed"], "config": cfg, "env": collect_env_info(),
                "dataset_manifest": json.loads((get_dir(cfg, "data_dir") / "manifests" / "split_manifest.json").read_text())},
               log_dir / "run_metadata.json")

    if cfg["run_name"] == "default":  # mirror to the paths named in the blueprint
        for f in ("best_model.pt", "last_model.pt", "model_config.yaml"):
            if (ckpt_dir / f).exists():
                shutil.copy(ckpt_dir / f, get_dir(cfg, "ckpt_dir") / f)
        for f in ("train_log.csv", "validation_log.csv", "run_metadata.json"):
            if (log_dir / f).exists():
                shutil.copy(log_dir / f, get_dir(cfg, "log_dir") / f)
    return summary
