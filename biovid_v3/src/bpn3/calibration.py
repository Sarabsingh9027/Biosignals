"""Inner-validation class-bias calibration (never touches the test subject)."""
from __future__ import annotations

import numpy as np

from .metrics import compute_metrics


def apply_class_bias(probs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-8, 1.0)) + bias.reshape(1, -1)
    return np.argmax(logp, axis=1)


def fit_class_bias(val_probs: np.ndarray, val_y: np.ndarray,
                   max_bias: float = 1.0, n_grid: int = 21,
                   n_rounds: int = 3) -> tuple[np.ndarray, float]:
    val_probs = np.asarray(val_probs, dtype=np.float64)
    val_y = np.asarray(val_y, dtype=np.int64)
    n_cls = val_probs.shape[1]
    bias = np.zeros(n_cls, dtype=np.float64)
    grid = np.linspace(-float(max_bias), float(max_bias), int(n_grid))
    best_f1 = compute_metrics(val_y, apply_class_bias(val_probs, bias), n_cls)["macro_f1"]

    for _ in range(int(n_rounds)):
        changed = False
        for c in range(n_cls):
            cur = bias[c]
            best_c = cur
            for g in grid:
                cand = bias.copy()
                cand[c] = g
                cand -= cand.mean()
                f1 = compute_metrics(val_y, apply_class_bias(val_probs, cand), n_cls)["macro_f1"]
                if f1 > best_f1 + 1e-6:
                    best_f1 = f1
                    best_c = g
                    changed = True
            bias[c] = best_c
            bias -= bias.mean()
        if not changed:
            break
    return bias, float(best_f1)
