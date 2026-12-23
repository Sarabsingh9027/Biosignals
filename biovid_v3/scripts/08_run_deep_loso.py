"""Step 08: Run PainNetV3 deep 87-fold LOSO (resumable per fold).

Examples:
    python scripts/08_run_deep_loso.py --mode fused --folds 0:10
    python scripts/08_run_deep_loso.py --mode physio_only
    python scripts/08_run_deep_loso.py --mode fused --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.data import BioVidV3Data  # noqa: E402
from bpn3.metrics import compute_metrics  # noqa: E402
from bpn3.model import PainNetV3  # noqa: E402
from bpn3.train import run_fold  # noqa: E402
from bpn3.utils import fmt_seconds, load_config, upsert_csv  # noqa: E402


def parse_folds(text: str | None, n: int) -> list[int]:
    if not text:
        return list(range(n))
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":", 1)
            out.extend(range(int(a) if a else 0, int(b) if b else n))
        else:
            out.append(int(part))
    return sorted({f for f in out if 0 <= f < n})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fused", "physio_only", "video_only", "eda_only"], default="fused")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tag = args.tag or f"deep_{args.mode}" + ("_shuffled" if args.shuffle_labels else "")
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [int(cfg["train"].get("seed", 0))]

    with open(ROOT / "outputs" / "splits.json", encoding="utf-8") as fh:
        folds = json.load(fh)["folds"]
    which = parse_folds(args.folds, len(folds))

    require_video = args.mode in ("fused", "video_only")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = BioVidV3Data(ROOT, require_video=require_video)
    tmp = PainNetV3(cfg, mode=args.mode, video_dim=data.video_dim)
    print(f"PainNetV3 | tag={tag} mode={args.mode} params={tmp.count_parameters():,} | device={device}", flush=True)
    del tmp

    y_override = None
    if args.shuffle_labels:
        y_override = data.y.copy()
        np.random.default_rng(123).shuffle(y_override)

    preds_dir = ROOT / "outputs" / f"preds_{tag}"
    metrics_csv = ROOT / "outputs" / f"loso_{tag}_fold_metrics.csv"
    t_total = 0.0
    ran = 0
    for idx_i, fold in enumerate(which):
        pp = preds_dir / f"fold_{fold:02d}.csv"
        if pp.is_file() and not args.force:
            df = pd.read_csv(pp)
            mr = compute_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy())
            mc = compute_metrics(df["y_true"].to_numpy(), df["y_pred_cal"].to_numpy())
            print(f"fold {fold:02d}: cached | raw {mr['accuracy']:.3f} | cal {mc['accuracy']:.3f}", flush=True)
            continue

        res = run_fold(cfg, data, folds[fold], fold, device, tag=tag, mode=args.mode,
                       seeds=seeds, y_override=y_override, max_epochs=args.max_epochs,
                       output_root=ROOT, verbose=not args.quiet)
        t_total += res["elapsed_s"]
        ran += 1
        upsert_csv(metrics_csv, {
            "fold": fold, "test_subject": res["test_subject"],
            "best_epoch_mean": res["best_epoch_mean"], "elapsed_s": res["elapsed_s"],
            "raw_acc": res["raw"]["accuracy"], "raw_f1": res["raw"]["macro_f1"], "raw_qwk": res["raw"]["qwk"],
            "cal_acc": res["cal"]["accuracy"], "cal_f1": res["cal"]["macro_f1"], "cal_qwk": res["cal"]["qwk"],
        }, key="fold")
        if idx_i + 1 < len(which):
            eta = (t_total / ran) * (len(which) - (idx_i + 1))
            print(f"  progress {idx_i+1}/{len(which)} | elapsed {fmt_seconds(t_total)} | ETA {fmt_seconds(eta)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
