"""Step 07: Fast 87-fold LOSO for Tabular Family (Ridge + LightGBM + XGBoost).

Run:
    python scripts/07_run_tabular_loso.py --mode physio   # works before video extraction
    python scripts/07_run_tabular_loso.py --mode all      # physio, video, fused, shuffled
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.calibration import apply_class_bias, fit_class_bias  # noqa: E402
from bpn3.metrics import compute_metrics  # noqa: E402
from bpn3.tabular_models import fit_fold_pca, run_tabular_fold  # noqa: E402
from bpn3.utils import fmt_seconds, load_config  # noqa: E402


def _save_fold_df(out_dir: Path, fold: int, index: pd.DataFrame, idx: np.ndarray,
                  y_true: np.ndarray, probs: np.ndarray, y_cal: np.ndarray | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "window_id": index["window_id"].to_numpy()[idx],
        "subject": index["subject"].to_numpy()[idx],
        "y_true": y_true,
        "y_pred": np.argmax(probs, axis=1),
    })
    if y_cal is not None:
        df["y_pred_cal"] = y_cal
    for k in range(5):
        df[f"p{k}"] = probs[:, k]
    df.to_csv(out_dir / f"fold_{fold:02d}.csv", index=False, encoding="utf-8", float_format="%.6f")


def _run_mode(mode_tag: str, X_phys: np.ndarray, X_vid: np.ndarray | None,
              emb: np.ndarray | None, index: pd.DataFrame, folds: list[dict],
              cfg: dict, shuffle_labels: bool = False) -> None:
    y = index["label"].to_numpy(dtype=np.int64).copy()
    if shuffle_labels:
        np.random.default_rng(123).shuffle(y)
    pca_k = int(cfg.get("tabular", {}).get("pca_components", 48))
    cal_cfg = cfg.get("calibration", {})
    t0 = time.time()

    all_te_y, all_te_raw, all_te_cal = [], [], []
    for f in tqdm(folds, desc=f"Tabular [{mode_tag}]"):
        fold = f["fold"]
        tr_idx = np.asarray(f["train_idx"], dtype=np.int64)
        va_idx = np.asarray(f["val_idx"], dtype=np.int64)
        te_idx = np.asarray(f["test_idx"], dtype=np.int64)

        parts_tr, parts_va, parts_te = [], [], []
        if X_phys is not None and mode_tag in ("physio", "fused", "physio_shuffled"):
            parts_tr.append(X_phys[tr_idx])
            parts_va.append(X_phys[va_idx])
            parts_te.append(X_phys[te_idx])
        if X_vid is not None and mode_tag in ("video", "fused"):
            parts_tr.append(X_vid[tr_idx])
            parts_va.append(X_vid[va_idx])
            parts_te.append(X_vid[te_idx])
        if emb is not None and mode_tag in ("video", "fused"):
            p_tr, p_va, p_te = fit_fold_pca(emb, tr_idx, va_idx, te_idx, n_components=pca_k, seed=fold)
            parts_tr.append(p_tr); parts_va.append(p_va); parts_te.append(p_te)

        X_tr = np.concatenate(parts_tr, axis=1)
        X_va = np.concatenate(parts_va, axis=1)
        X_te = np.concatenate(parts_te, axis=1)

        res = run_tabular_fold(X_tr, y[tr_idx], X_va, y[va_idx], X_te, cfg, seed=fold)
        for mname, (pv, pt) in res.items():
            bias, _ = fit_class_bias(pv, y[va_idx], max_bias=float(cal_cfg.get("max_bias", 1.0)),
                                     n_grid=int(cal_cfg.get("n_grid", 21)))
            y_cal = apply_class_bias(pt, bias)
            _save_fold_df(ROOT / "outputs" / f"preds_tab_{mode_tag}_{mname}", fold, index, te_idx, y[te_idx], pt, y_cal)
            _save_fold_df(ROOT / "outputs" / f"val_preds_tab_{mode_tag}_{mname}", fold, index, va_idx, y[va_idx], pv)

        pv, pt = res["tab_ens"]
        bias, _ = fit_class_bias(pv, y[va_idx], max_bias=float(cal_cfg.get("max_bias", 1.0)),
                                 n_grid=int(cal_cfg.get("n_grid", 21)))
        all_te_y.append(y[te_idx])
        all_te_raw.append(np.argmax(pt, axis=1))
        all_te_cal.append(apply_class_bias(pt, bias))

    yt = np.concatenate(all_te_y)
    mr = compute_metrics(yt, np.concatenate(all_te_raw))
    mc = compute_metrics(yt, np.concatenate(all_te_cal))
    print(f"[{mode_tag:15s}] {fmt_seconds(time.time()-t0)} | "
          f"raw acc={mr['accuracy']:.4f} f1={mr['macro_f1']:.4f} qwk={mr['qwk']:.4f} | "
          f"cal acc={mc['accuracy']:.4f} f1={mc['macro_f1']:.4f} qwk={mc['qwk']:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["physio", "video", "fused", "all"], default="all")
    args = ap.parse_args()

    cfg = load_config()
    index = pd.read_csv(ROOT / "cache" / "index.csv", encoding="utf-8")
    with open(ROOT / "outputs" / "splits.json", encoding="utf-8") as fh:
        folds = json.load(fh)["folds"]

    X_phys = np.load(ROOT / "cache" / "physio_tab.npz")["X"].astype(np.float32)
    vid_tab_path = ROOT / "cache" / "video_tab.npz"
    if vid_tab_path.is_file():
        vt = np.load(vid_tab_path)
        X_vid = vt["X"].astype(np.float32)
        emb = vt["emb"].astype(np.float32)
    else:
        X_vid, emb = None, None
        if args.mode in ("video", "fused"):
            print("ERROR: missing cache/video_tab.npz. Run scripts 04 and 05 first.")
            return 1

    if args.mode in ("physio", "all"):
        _run_mode("physio", X_phys, None, None, index, folds, cfg)
        _run_mode("physio_shuffled", X_phys, None, None, index, folds, cfg, shuffle_labels=True)
    if args.mode in ("video", "all") and X_vid is not None:
        _run_mode("video", None, X_vid, emb, index, folds, cfg)
    if args.mode in ("fused", "all") and X_vid is not None:
        _run_mode("fused", X_phys, X_vid, emb, index, folds, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
