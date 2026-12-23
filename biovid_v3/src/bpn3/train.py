"""Deep trainer with val_loss early stopping, top-k checkpoint averaging,
and inner-validation class-bias calibration."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .calibration import apply_class_bias, fit_class_bias
from .data import BioVidV3Windows, SubjectGroupedBatchSampler, make_eval_loader
from .losses import painnet_loss
from .metrics import compute_metrics
from .model import PainNetV3
from .utils import ROOT, set_seed

PROB_COLS = [f"p{i}" for i in range(5)]


def make_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.AdamW:
    tr = cfg.get("train", {})
    lr = float(tr.get("lr_max", 2e-4))
    wd = float(tr.get("weight_decay", 0.08))
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_weight = p.ndim >= 2 and name.endswith("weight")
        is_emb = any(k in name for k in ("latents", "null_token", "modal_emb", "branch_emb"))
        if is_weight and not is_emb:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.999),
    )


def lr_at_epoch(epoch: int, cfg: dict) -> float:
    tr = cfg.get("train", {})
    lr_max = float(tr.get("lr_max", 2e-4))
    lr_min = float(tr.get("lr_min", 1e-6))
    warmup = int(tr.get("warmup_epochs", 3))
    total = int(tr.get("epochs", 50))
    if epoch < warmup:
        return lr_max * (epoch + 1) / max(1, warmup)
    denom = max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + np.cos(np.pi * (epoch - warmup) / denom))


def _move(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


def _average_state_dicts(states: list[dict]) -> dict:
    if len(states) == 1:
        return states[0]
    avg = {}
    for key in states[0]:
        t0 = states[0][key]
        if t0.is_floating_point():
            avg[key] = (sum(s[key].float() for s in states) / float(len(states))).to(t0.dtype)
        else:
            avg[key] = t0.clone()
    return avg


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, cfg: dict, device: torch.device) -> tuple[pd.DataFrame, float]:
    model.eval()
    rows = []
    loss_sum = 0.0
    n_seen = 0
    for batch in loader:
        batch = _move(batch, device)
        out = model(eda=batch["eda"], ecg=batch["ecg"], emg=batch["emg"],
                    disp=batch["disp"], vfeat=batch["vfeat"], vmask=batch["vmask"])
        loss, _ = painnet_loss(out, batch["y"], subject_ids=None, cfg=cfg,
                               include_aux=False, include_rank=False)
        bs = batch["y"].shape[0]
        loss_sum += float(loss) * bs
        n_seen += bs

        p = out["p"].float().cpu().numpy()
        score = out["s"].float().cpu().numpy()
        y = batch["y"].cpu().numpy()
        for i in range(bs):
            row = {
                "window_id": batch["window_id"][i],
                "subject": batch["subject"][i],
                "y_true": int(y[i]),
                "y_pred": int(np.argmax(p[i])),
                "score": float(score[i]),
            }
            for k in range(5):
                row[f"p{k}"] = float(p[i, k])
            rows.append(row)
    return pd.DataFrame(rows), loss_sum / max(1, n_seen)


def _train_epoch(model, loader, optimizer, cfg: dict, device: torch.device) -> float:
    model.train()
    tr = cfg.get("train", {})
    amp = bool(tr.get("amp", True)) and device.type == "cuda"
    clip_norm = float(tr.get("grad_clip", 1.0))
    loss_sum = 0.0
    n_seen = 0
    for batch in loader:
        batch = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(eda=batch["eda"], ecg=batch["ecg"], emg=batch["emg"],
                        disp=batch["disp"], vfeat=batch["vfeat"], vmask=batch["vmask"])
            loss, _ = painnet_loss(out, batch["y"], subject_ids=batch["subject_id"], cfg=cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        bs = batch["y"].shape[0]
        loss_sum += float(loss.detach()) * bs
        n_seen += bs
    return loss_sum / max(1, n_seen)


def train_fold_single_seed(cfg: dict, data, split: dict, fold: int, seed: int,
                           device: torch.device, mode: str = "fused",
                           y_override: np.ndarray | None = None,
                           max_epochs: int | None = None,
                           verbose: bool = True) -> dict:
    set_seed(seed)
    tr = cfg.get("train", {})
    epochs = int(max_epochs if max_epochs is not None else tr.get("epochs", 50))
    patience = int(tr.get("patience", 10))
    top_k = max(1, int(tr.get("top_k_avg", 3)))
    es_metric = str(tr.get("early_stop_metric", "val_loss"))
    eval_bs = int(tr.get("batch_size_eval", 64))

    model = PainNetV3(cfg, mode=mode, video_dim=data.video_dim).to(device)
    optimizer = make_optimizer(model, cfg)

    train_ds = BioVidV3Windows(data, split["train_idx"], train=True,
                               seed=seed * 10000 + fold, aug_cfg=tr.get("augment", {}),
                               y_override=y_override)
    val_ds = BioVidV3Windows(data, split["val_idx"], train=False, y_override=y_override)
    test_ds = BioVidV3Windows(data, split["test_idx"], train=False, y_override=y_override)

    sampler = SubjectGroupedBatchSampler(
        train_ds.subset_subject_ids,
        subjects_per_batch=int(tr.get("subjects_per_batch", 8)),
        windows_per_subject=int(tr.get("windows_per_subject_batch", 8)),
        seed=seed * 10000 + fold,
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available()
    )
    val_loader = make_eval_loader(val_ds, batch_size=eval_bs)
    test_loader = make_eval_loader(test_ds, batch_size=eval_bs)

    best_score = -float("inf")
    best_epoch = -1
    bad_epochs = 0
    top_ckpts: list[tuple[float, int, dict]] = []
    history = []
    t0 = time.time()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        lr = lr_at_epoch(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        train_loss = _train_epoch(model, train_loader, optimizer, cfg, device)
        val_df, val_loss = evaluate(model, val_loader, cfg, device)
        vm = compute_metrics(val_df["y_true"].to_numpy(), val_df["y_pred"].to_numpy())
        score = -float(val_loss) if es_metric == "val_loss" else float(vm["qwk"] if es_metric == "val_qwk" else vm["macro_f1"])

        improved = score > best_score + 1e-9
        if improved:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

        if len(top_ckpts) < top_k or score > top_ckpts[-1][0]:
            cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_ckpts.append((score, epoch, cpu_state))
            top_ckpts.sort(key=lambda x: x[0], reverse=True)
            top_ckpts = top_ckpts[:top_k]

        history.append({
            "epoch": epoch + 1, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
            "val_macro_f1": vm["macro_f1"], "val_qwk": vm["qwk"],
            "is_best": bool(improved), "elapsed_s": time.time() - t0,
        })
        if verbose and (epoch % 5 == 0 or improved or epoch == epochs - 1):
            mark = "*" if improved else " "
            print(f"    f{fold:02d} s{seed} ep {epoch+1:02d}/{epochs} lr {lr:.2e} "
                  f"tr {train_loss:.4f} vl {val_loss:.4f} f1 {vm['macro_f1']:.3f} qwk {vm['qwk']:.3f}{mark}", flush=True)
        if bad_epochs >= patience:
            break

    model.load_state_dict(_average_state_dicts([c[2] for c in top_ckpts]))
    val_df, val_loss = evaluate(model, val_loader, cfg, device)
    test_df, test_loss = evaluate(model, test_loader, cfg, device)
    return {
        "val_df": val_df, "test_df": test_df, "val_loss": val_loss, "test_loss": test_loss,
        "best_epoch": best_epoch + 1, "epochs_run": len(history),
        "history": history, "elapsed_s": time.time() - t0,
    }


def run_fold(cfg: dict, data, split: dict, fold: int, device: torch.device,
             tag: str = "deep_fused", mode: str = "fused", seeds: list[int] | None = None,
             y_override: np.ndarray | None = None, max_epochs: int | None = None,
             output_root: Path | None = None, verbose: bool = True) -> dict:
    seeds = seeds or [int(cfg.get("train", {}).get("seed", 0))]
    out_root = output_root or ROOT

    val_dfs, test_dfs, histories = [], [], []
    total_elapsed = 0.0
    best_epochs = []
    for sd in seeds:
        res = train_fold_single_seed(cfg, data, split, fold, int(sd), device,
                                     mode=mode, y_override=y_override,
                                     max_epochs=max_epochs, verbose=verbose)
        val_dfs.append(res["val_df"])
        test_dfs.append(res["test_df"])
        histories.append(res["history"])
        best_epochs.append(res["best_epoch"])
        total_elapsed += res["elapsed_s"]

    val_df = val_dfs[0].copy()
    test_df = test_dfs[0].copy()
    for col in PROB_COLS + ["score"]:
        val_df[col] = np.mean([d[col].to_numpy(dtype=np.float64) for d in val_dfs], axis=0)
        test_df[col] = np.mean([d[col].to_numpy(dtype=np.float64) for d in test_dfs], axis=0)

    val_probs = val_df[PROB_COLS].to_numpy(dtype=np.float64)
    test_probs = test_df[PROB_COLS].to_numpy(dtype=np.float64)
    test_df["y_pred"] = np.argmax(test_probs, axis=1)

    cal_cfg = cfg.get("calibration", {})
    if cal_cfg.get("enabled", True):
        bias, _ = fit_class_bias(val_probs, val_df["y_true"].to_numpy(),
                                 max_bias=float(cal_cfg.get("max_bias", 1.0)),
                                 n_grid=int(cal_cfg.get("n_grid", 21)))
        test_df["y_pred_cal"] = apply_class_bias(test_probs, bias)
    else:
        bias = np.zeros(5, dtype=np.float64)
        test_df["y_pred_cal"] = test_df["y_pred"]

    preds_dir = out_root / "outputs" / f"preds_{tag}"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_path = preds_dir / f"fold_{fold:02d}.csv"
    test_df.to_csv(pred_path, index=False, encoding="utf-8", float_format="%.6f")

    val_dir = out_root / "outputs" / f"val_preds_{tag}"
    val_dir.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(val_dir / f"fold_{fold:02d}.csv", index=False, encoding="utf-8", float_format="%.6f")

    hist_dir = out_root / "outputs" / f"history_{tag}"
    hist_dir.mkdir(parents=True, exist_ok=True)
    for sd, hist in zip(seeds, histories):
        pd.DataFrame(hist).to_csv(hist_dir / f"fold_{fold:02d}_s{sd}.csv", index=False, encoding="utf-8")

    m_raw = compute_metrics(test_df["y_true"].to_numpy(), test_df["y_pred"].to_numpy())
    m_cal = compute_metrics(test_df["y_true"].to_numpy(), test_df["y_pred_cal"].to_numpy())
    if verbose:
        print(f"  fold {fold:02d} ({total_elapsed/60:.1f}m) | raw acc {m_raw['accuracy']:.3f} qwk {m_raw['qwk']:.3f} | "
              f"cal acc {m_cal['accuracy']:.3f} f1 {m_cal['macro_f1']:.3f}", flush=True)
    return {
        "fold": fold, "test_subject": split["test_subject"],
        "best_epoch_mean": float(np.mean(best_epochs)), "elapsed_s": total_elapsed,
        "raw": m_raw, "cal": m_cal, "bias": bias.tolist(),
    }
