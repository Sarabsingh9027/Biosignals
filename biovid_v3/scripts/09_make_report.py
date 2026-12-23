"""Step 09: Full 87-fold LOSO report + leak-free Hybrid (Tabular + Deep) ensemble."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.calibration import apply_class_bias, fit_class_bias  # noqa: E402
from bpn3.metrics import (  # noqa: E402
    binary_views,
    bootstrap_pooled_ci,
    confusion_frames,
    evaluate_predictions,
)
from bpn3.utils import load_config  # noqa: E402

PROB_COLS = [f"p{k}" for k in range(5)]


def _build_hybrid(tab_tag: str, deep_tag: str, out_tag: str, cfg: dict) -> bool:
    """Combine inner-val-calibrated Tabular + Deep predictions per fold (zero test leakage)."""
    t_dir = ROOT / "outputs" / f"preds_{tab_tag}"
    d_dir = ROOT / "outputs" / f"preds_{deep_tag}"
    vt_dir = ROOT / "outputs" / f"val_preds_{tab_tag}"
    vd_dir = ROOT / "outputs" / f"val_preds_{deep_tag}"
    if not (t_dir.is_dir() and d_dir.is_dir() and vt_dir.is_dir() and vd_dir.is_dir()):
        return False

    t_files = {p.name: p for p in t_dir.glob("fold_*.csv")}
    d_files = {p.name: p for p in d_dir.glob("fold_*.csv")}
    common = sorted(set(t_files) & set(d_files))
    if not common:
        return False

    cal_cfg = cfg.get("calibration", {})
    out_dir = ROOT / "outputs" / f"preds_{out_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in common:
        dt = pd.read_csv(t_files[fn])
        dd = pd.read_csv(d_files[fn])
        vt = pd.read_csv(vt_dir / fn)
        vd = pd.read_csv(vd_dir / fn)

        pt = 0.5 * dt[PROB_COLS].to_numpy() + 0.5 * dd[PROB_COLS].to_numpy()
        pv = 0.5 * vt[PROB_COLS].to_numpy() + 0.5 * vd[PROB_COLS].to_numpy()
        bias, _ = fit_class_bias(pv, vt["y_true"].to_numpy(),
                                 max_bias=float(cal_cfg.get("max_bias", 1.0)),
                                 n_grid=int(cal_cfg.get("n_grid", 21)))
        df = dt[["window_id", "subject", "y_true"]].copy()
        df["y_pred"] = np.argmax(pt, axis=1)
        df["y_pred_cal"] = apply_class_bias(pt, bias)
        for k in range(5):
            df[f"p{k}"] = pt[:, k]
        df.to_csv(out_dir / fn, index=False, encoding="utf-8", float_format="%.6f")
    return True


def _summarize(tag: str, n_boot: int, ci: float) -> dict | None:
    pdir = ROOT / "outputs" / f"preds_{tag}"
    files = sorted(pdir.glob("fold_*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    res = {}
    for col, lbl in (("y_pred", "raw"), ("y_pred_cal", "cal")):
        if col not in df.columns:
            continue
        ev = evaluate_predictions(df, pred_col=col)
        bci = bootstrap_pooled_ci(df["y_true"].to_numpy(), df[col].to_numpy(), df["subject"].to_numpy(),
                                  n_boot=n_boot, ci=ci)
        cm_r, cm_n = confusion_frames(df["y_true"], df[col])
        cm_r.to_csv(ROOT / "outputs" / f"report_{tag}_{lbl}_confusion_raw.csv", encoding="utf-8")
        cm_n.to_csv(ROOT / "outputs" / f"report_{tag}_{lbl}_confusion_row_norm.csv", encoding="utf-8")
        res[lbl] = {"pooled": ev["pooled"], "per_subject_mean": ev["per_subject_mean"],
                    "bootstrap_ci": bci, "per_subject": ev["per_subject"]}

    out_doc = {
        "tag": tag, "n_folds": len(files), "n_windows": len(df),
        "binary_views": binary_views(df, PROB_COLS),
        "raw": {k: v for k, v in res["raw"].items() if k != "per_subject"},
        "cal": {k: v for k, v in res["cal"].items() if k != "per_subject"} if "cal" in res else None,
    }
    with open(ROOT / "outputs" / f"report_{tag}_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(out_doc, fh, indent=2)

    p_r = res["raw"]["pooled"]
    b_r = res["raw"]["bootstrap_ci"]["accuracy"]
    rec_r = " ".join(f"{v:.3f}" for v in p_r["per_class_recall"])
    print(f"[{tag:28s}] ({len(files):2d} folds) | "
          f"RAW acc={p_r['accuracy']:.4f} ({b_r['ci_low']:.3f}-{b_r['ci_high']:.3f}) "
          f"f1={p_r['macro_f1']:.4f} qwk={p_r['qwk']:.4f} | rec=[{rec_r}]")
    if "cal" in res:
        p_c = res["cal"]["pooled"]
        b_c = res["cal"]["bootstrap_ci"]["accuracy"]
        rec_c = " ".join(f"{v:.3f}" for v in p_c["per_class_recall"])
        print(f"{'':31s}          | "
              f"CAL acc={p_c['accuracy']:.4f} ({b_c['ci_low']:.3f}-{b_c['ci_high']:.3f}) "
              f"f1={p_c['macro_f1']:.4f} qwk={p_c['qwk']:.4f} | rec=[{rec_c}]")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None, help="optional explicit tags to report")
    args = ap.parse_args()

    cfg = load_config()
    n_boot = int(cfg.get("eval", {}).get("n_bootstrap", 1000))
    ci = float(cfg.get("eval", {}).get("ci", 0.95))

    _build_hybrid("tab_physio_tab_ens", "deep_physio_only", "hybrid_physio", cfg)
    _build_hybrid("tab_fused_tab_ens", "deep_fused", "hybrid_fused", cfg)

    if args.tags:
        tags = args.tags
    else:
        tags = [p.name[len("preds_"):] for p in sorted((ROOT / "outputs").glob("preds_*")) if p.is_dir()]

    print("\n=== BioVid PainNet v3 — 87-Fold LOSO Summary ===")
    all_res = {}
    for t in tags:
        r = _summarize(t, n_boot=n_boot, ci=ci)
        if r is not None:
            all_res[t] = r

    if "tab_physio_tab_ens" in all_res and "hybrid_fused" in all_res:
        s1 = {r["subject"]: r["accuracy"] for r in all_res["tab_physio_tab_ens"]["raw"]["per_subject"]}
        s2 = {r["subject"]: r["accuracy"] for r in all_res["hybrid_fused"]["raw"]["per_subject"]}
        common = sorted(set(s1) & set(s2))
        if len(common) >= 5:
            a1 = np.array([s1[s] for s in common])
            a2 = np.array([s2[s] for s in common])
            diff = a2 - a1
            _, pval = wilcoxon(a2, a1) if np.any(diff != 0) else (0.0, 1.0)
            print(f"\nWilcoxon (hybrid_fused vs tab_physio_tab_ens, n={len(common)}): "
                  f"mean diff={diff.mean():+.4f}, p={pval:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
