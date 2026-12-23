"""Step 02: Build cache/index.csv pairing every biosignal CSV with its video MP4."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.utils import load_config  # noqa: E402

NAME_RE = re.compile(r"^(?P<subject>.+)-(?P<cls>BL1|PA1|PA2|PA3|PA4)-(?P<rep>\d+?)(?:_bio)?$")


def _parse(stem: str) -> tuple[str, str, str] | None:
    m = NAME_RE.match(stem)
    return (m.group("subject"), m.group("cls"), m.group("rep")) if m else None


def main() -> int:
    cfg = load_config()
    dcfg = cfg["data"]
    sig_root = Path(cfg["paths"]["signals_root"])
    vid_root = Path(cfg["paths"]["video_root"])
    if not sig_root.is_dir():
        print(f"ERROR: signals_root does not exist: {sig_root}")
        return 1
    if not vid_root.is_dir():
        print(f"ERROR: video_root does not exist: {vid_root}")
        return 1
    label_map = dcfg["label_map"]
    expected_bio = int(dcfg["n_bio_samples"])

    vid_map = {}
    for p in sorted(vid_root.rglob("*.mp4")):
        parsed = _parse(p.stem)
        if parsed is not None:
            vid_map[parsed] = p

    rows = []
    for p in sorted(sig_root.rglob("*.csv")):
        parsed = _parse(p.stem)
        if parsed is None:
            continue
        vp = vid_map.get(parsed)
        if vp is None:
            continue
        subj, cls_name, rep = parsed
        df = pd.read_csv(p, sep="\t", usecols=["time"])
        dt = np.diff(df["time"].to_numpy(dtype=np.float64))
        med_dt = float(np.median(dt)) if len(dt) else float("nan")
        fs_bio = (1e6 / med_dt) if med_dt > 100 else (1.0 / med_dt)

        cap = cv2.VideoCapture(str(vp))
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        rows.append({
            "window_id": f"{subj}-{cls_name}-{rep}", "subject": subj, "cls_name": cls_name,
            "label": int(label_map[cls_name]), "rep": int(rep),
            "bio_path": str(p), "video_path": str(vp),
            "n_bio_samples": len(df), "fs_bio": float(fs_bio),
            "n_video_frames": n_vid, "fps": fps,
        })

    if not rows:
        print("ERROR: no paired windows found. Check paths in configs/default.yaml.")
        return 1

    index = pd.DataFrame(rows).sort_values(["subject", "label", "rep"]).reset_index(drop=True)
    out_path = ROOT / "cache" / "index.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out_path, index=False, encoding="utf-8")

    n_subj = index["subject"].nunique()
    per_subj = index.groupby("subject").size()
    per_cls = index.groupby(["subject", "label"]).size()
    print(f"Saved {out_path}: {len(index)} rows, {n_subj} subjects")
    assert n_subj == int(dcfg["n_subjects"])
    assert (per_subj == int(dcfg["n_windows_per_subject"])).all()
    assert (per_cls == int(dcfg["n_per_class"])).all()
    assert (index["n_bio_samples"] == expected_bio).all()
    print("Phase 0 index checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
