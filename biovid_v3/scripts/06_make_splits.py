"""Step 06: Create deterministic strict 87-fold LOSO splits."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.utils import load_config  # noqa: E402


def main() -> int:
    cfg = load_config()
    tr = cfg["train"]
    n_val = int(tr.get("val_subjects", 8))
    seed_base = int(tr.get("split_seed_base", 1000))

    index = pd.read_csv(ROOT / "cache" / "index.csv", encoding="utf-8")
    subjects = sorted(index["subject"].unique().tolist())
    n_subj = len(subjects)
    idx_by_s = {s: np.where(index["subject"].to_numpy() == s)[0].tolist() for s in subjects}

    folds = []
    for fold, test_s in enumerate(subjects):
        rem = [s for s in subjects if s != test_s]
        rng = np.random.default_rng(seed_base + fold)
        perm = rng.permutation(len(rem)).tolist()
        val_s = sorted(rem[i] for i in perm[:n_val])
        train_s = sorted(rem[i] for i in perm[n_val:])
        assert set(train_s).isdisjoint(val_s) and set(train_s).isdisjoint({test_s}) and set(val_s).isdisjoint({test_s})
        folds.append({
            "fold": fold, "test_subject": test_s, "val_subjects": val_s, "train_subjects": train_s,
            "test_idx": idx_by_s[test_s],
            "val_idx": [i for s in val_s for i in idx_by_s[s]],
            "train_idx": [i for s in train_s for i in idx_by_s[s]],
        })

    out_path = ROOT / "outputs" / "splits.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"n_folds": n_subj, "n_val_subjects": n_val, "folds": folds}, fh)
    print(f"Saved {out_path}: {n_subj} folds ({n_subj - 1 - n_val} train / {n_val} val / 1 test)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
