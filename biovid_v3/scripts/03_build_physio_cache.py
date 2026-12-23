"""Step 03: Build edge-preserving physio waveforms + autonomic tabular features."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.physio_features import (  # noqa: E402
    build_waveform_outputs,
    extract_autonomic_tabular,
    filter_and_transform_window,
    fit_subject_waveform_stats,
    read_bio_window,
    subject_normalize_tabular,
)
from bpn3.utils import fmt_seconds, load_config  # noqa: E402


def main() -> int:
    cfg = load_config()
    dcfg, pcfg = cfg["data"], cfg["physio"]
    fs = float(dcfg["fs"])
    n_bio = int(dcfg["n_bio_samples"])
    cols = dcfg["bio_columns"]

    index_path = ROOT / "cache" / "index.csv"
    if not index_path.is_file():
        print("ERROR: missing cache/index.csv. Run 02_build_index.py first.")
        return 1
    index = pd.read_csv(index_path, encoding="utf-8")

    out_dir = ROOT / "cache" / "physio"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n = len(index)
    tab_raw = None
    row_pos = {wid: i for i, wid in enumerate(index["window_id"])}

    for subject, g in tqdm(index.groupby("subject", sort=True), desc="Physio v3"):
        tr_list = []
        pooled = {"eda": [], "eda_log_unfilt": [], "ecg": [], "emg": [], "emg_tkeo": []}
        for row in g.itertuples(index=False):
            raw = read_bio_window(row.bio_path, cols, expected_rows=n_bio)
            tr = filter_and_transform_window(raw, fs, pcfg)
            feat = extract_autonomic_tabular(tr, fs=fs)
            if tab_raw is None:
                tab_raw = np.empty((n, len(feat)), dtype=np.float32)
            tab_raw[row_pos[row.window_id]] = feat
            tr_list.append((row.window_id, tr))
            for ch in pooled:
                pooled[ch].append(tr[ch])

        wf_done = all((out_dir / f"{wid}.npz").is_file() for wid in g["window_id"])
        if not wf_done:
            wf_stats = fit_subject_waveform_stats({k: np.concatenate(v) for k, v in pooled.items()})
            for wid, tr in tr_list:
                out = build_waveform_outputs(tr, wf_stats, fs, pcfg)
                np.savez(out_dir / f"{wid}.npz", eda=out["eda"], ecg=out["ecg"], emg=out["emg"])

    X_tab, disp = subject_normalize_tabular(tab_raw, index["subject"].to_numpy())
    np.savez(ROOT / "cache" / "physio_tab.npz", X=X_tab, X_raw=tab_raw, disp=disp)
    print(f"Physio v3 complete in {fmt_seconds(time.time() - t0)} | X_tab={X_tab.shape} | disp={disp.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
