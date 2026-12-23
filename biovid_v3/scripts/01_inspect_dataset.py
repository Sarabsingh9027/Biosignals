"""Step 01: Inspect BioVid Part A signals and videos -> outputs/inspect_report.txt."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.utils import load_config  # noqa: E402


def _inspect_tree(root: Path, label: str, lines: list[str]) -> list[Path]:
    lines.append(f"=== {label}: {root} ===")
    if not root.exists():
        lines.append("  ERROR: directory does not exist!")
        return []
    subjects = sorted([p for p in root.iterdir() if p.is_dir()])
    lines.append(f"  Subject folders: {len(subjects)}")
    ext_counts: Counter[str] = Counter()
    per_subj: list[int] = []
    all_files: list[Path] = []
    for s in subjects:
        files = [f for f in s.iterdir() if f.is_file()]
        per_subj.append(len(files))
        for f in files:
            ext_counts[f.suffix.lower()] += 1
            all_files.append(f)
    if per_subj:
        lines.append(f"  Files/subject: min={min(per_subj)} median={int(np.median(per_subj))} max={max(per_subj)}")
    lines.append(f"  Extensions: {dict(ext_counts)}\n")
    return all_files


def main() -> int:
    cfg = load_config()
    lines: list[str] = []
    sig_files = _inspect_tree(Path(cfg["paths"]["signals_root"]), "SIGNALS", lines)
    vid_files = _inspect_tree(Path(cfg["paths"]["video_root"]), "VIDEOS", lines)

    lines.append("=== SAMPLE BIOSIGNAL FILES ===")
    for f in sig_files[:3]:
        df = pd.read_csv(f, sep="\t")
        lines.append(f"{f.name} | shape={df.shape} | cols={list(df.columns)}")
        if "time" in df.columns:
            dt = np.diff(df["time"].to_numpy(dtype=np.float64))
            med_dt = float(np.median(dt))
            fs_est = (1e6 / med_dt) if med_dt > 100 else (1.0 / med_dt)
            lines.append(f"  est fs={fs_est:.2f} Hz")

    lines.append("\n=== SAMPLE VIDEO FILES ===")
    for f in vid_files[:3]:
        cap = cv2.VideoCapture(str(f))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, nf = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        lines.append(f"{f.name} | {w}x{h} | fps={fps:.2f} | frames={nf} | dur={nf/fps if fps>0 else 0:.2f}s")

    report = "\n".join(lines) + "\n"
    out_path = ROOT / "outputs" / "inspect_report.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
