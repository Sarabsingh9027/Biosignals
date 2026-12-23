"""Step 05: Build normalized video sequences [138, 62] + tabular summaries + pooled embeddings."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.utils import fmt_seconds, load_config  # noqa: E402
from bpn3.video_features import (  # noqa: E402
    apply_subject_video_norm,
    build_video_sequence_features,
    fit_subject_video_stats,
    summarize_video_tabular,
)


def main() -> int:
    cfg = load_config()
    vcfg = cfg["video"]
    target_t = int(vcfg.get("n_frames", 138))
    b_frames = int(vcfg.get("baseline_frames", 25))
    sigma_floor = float(vcfg.get("sigma_floor", 0.25))
    clip = float(vcfg.get("norm_clip", 6.0))

    index = pd.read_csv(ROOT / "cache" / "index.csv", encoding="utf-8")
    raw_dir = ROOT / "cache" / "video_raw"
    out_dir = ROOT / "cache" / "video"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n = len(index)
    row_pos = {wid: i for i, wid in enumerate(index["window_id"])}
    X_vid = None
    emb_pool = None

    for subject, g in tqdm(index.groupby("subject", sort=True), desc="Video v3 cache"):
        seqs, masks, embs, wids = [], [], [], []
        for row in g.itertuples(index=False):
            rp = raw_dir / f"{row.window_id}.npz"
            if not rp.is_file():
                raise FileNotFoundError(f"Missing {rp}. Run 04_extract_video_features.py first.")
            with np.load(rp) as z:
                aff_scores = z["aff_scores"].astype(np.float32)
                aff_emb = z["aff_emb"].astype(np.float32)
                geom = z["geom"].astype(np.float32)
                valid = z["valid"].astype(bool)
            seq, m = build_video_sequence_features(aff_scores, geom, valid, target_t, b_frames)
            seqs.append(seq)
            masks.append(m)
            # Pool AffectNet embeddings: mean + max over valid frames (or all if none)
            ev = aff_emb[valid] if np.any(valid) else aff_emb
            pooled = np.concatenate([ev.mean(axis=0), ev.max(axis=0)], axis=0).astype(np.float32)
            embs.append(pooled)
            wids.append(row.window_id)

        mu, sd = fit_subject_video_stats(seqs, masks, sigma_floor=sigma_floor)
        # Per-subject center embeddings (removes person identity, keeps expression)
        emb_mat = np.stack(embs, axis=0)
        emb_mat = emb_mat - emb_mat.mean(axis=0, keepdims=True)

        for wid, seq, m, ep in zip(wids, seqs, masks, emb_mat):
            sn = apply_subject_video_norm(seq, mu, sd, clip=clip)
            np.save(out_dir / f"{wid}.npy", sn)
            np.save(out_dir / f"{wid}_mask.npy", m)
            vt = summarize_video_tabular(sn, m)
            pos = row_pos[wid]
            if X_vid is None:
                X_vid = np.empty((n, len(vt)), dtype=np.float32)
                emb_pool = np.empty((n, len(ep)), dtype=np.float16)
            X_vid[pos] = vt
            emb_pool[pos] = ep.astype(np.float16)

    np.savez(ROOT / "cache" / "video_tab.npz", X=X_vid, emb=emb_pool)
    print(f"Video v3 cache complete in {fmt_seconds(time.time() - t0)} | X_vid={X_vid.shape} | emb={emb_pool.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
