"""Metrics for 5-class pain intensity recognition."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

CLASS_NAMES = ["BL", "PA1", "PA2", "PA3", "PA4"]
N_CLASSES = 5


def confusion_matrix_counts(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def qwk(y_true, y_pred, n_classes: int = N_CLASSES) -> float:
    cm = confusion_matrix_counts(y_true, y_pred, n_classes).astype(np.float64)
    total = cm.sum()
    if total == 0:
        return float("nan")
    O = cm / total
    E = np.outer(O.sum(axis=1), O.sum(axis=0))
    idx = np.arange(n_classes)
    W = (idx[:, None] - idx[None, :]) ** 2 / float((n_classes - 1) ** 2)
    denom = float((W * E).sum())
    if denom <= 0:
        return float("nan")
    return float(1.0 - (W * O).sum() / denom)


def compute_metrics(y_true, y_pred, n_classes: int = N_CLASSES) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix_counts(y_true, y_pred, n_classes)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    diag = np.diag(cm).astype(np.float64)
    recall = np.divide(diag, row, out=np.zeros_like(diag), where=row > 0)
    precision = np.divide(diag, col, out=np.zeros_like(diag), where=col > 0)
    f1 = np.divide(2.0 * precision * recall, precision + recall,
                   out=np.zeros_like(diag), where=(precision + recall) > 0)
    total = float(cm.sum())
    return {
        "n": int(total),
        "accuracy": float(diag.sum() / total) if total > 0 else float("nan"),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_recall": [float(v) for v in recall],
        "per_class_f1": [float(v) for v in f1],
        "adjacent_accuracy": float(np.mean(np.abs(y_pred - y_true) <= 1)) if total > 0 else float("nan"),
        "qwk": qwk(y_true, y_pred, n_classes),
    }


def evaluate_predictions(df: pd.DataFrame, pred_col: str = "y_pred",
                         n_classes: int = N_CLASSES) -> dict:
    pooled = compute_metrics(df["y_true"].to_numpy(), df[pred_col].to_numpy(), n_classes)
    per_subject = []
    for subject, g in df.groupby("subject", sort=True):
        m = compute_metrics(g["y_true"].to_numpy(), g[pred_col].to_numpy(), n_classes)
        m["subject"] = subject
        per_subject.append(m)
    ps_df = pd.DataFrame(per_subject)
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "adjacent_accuracy", "qwk"]
    ps_mean = {k: float(ps_df[k].mean()) for k in keys}
    return {"pooled": pooled, "per_subject_mean": ps_mean, "per_subject": per_subject}


def bootstrap_pooled_ci(y_true, y_pred, subjects, n_boot: int = 1000, seed: int = 0,
                        ci: float = 0.95, n_classes: int = N_CLASSES) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    subjects = np.asarray(subjects)
    uniq = np.unique(subjects)
    idx_by_s = {s: np.where(subjects == s)[0] for s in uniq}
    rng = np.random.default_rng(int(seed))
    names = ["accuracy", "balanced_accuracy", "macro_f1", "qwk"]
    vals = {k: np.empty(n_boot, dtype=np.float64) for k in names}
    for b in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_s[s] for s in chosen])
        m = compute_metrics(y_true[idx], y_pred[idx], n_classes)
        for k in names:
            vals[k][b] = m[k]
    lo_q = (1.0 - ci) / 2.0 * 100.0
    hi_q = (1.0 + ci) / 2.0 * 100.0
    return {
        k: {
            "ci_low": float(np.percentile(vals[k], lo_q)),
            "ci_high": float(np.percentile(vals[k], hi_q)),
            "boot_mean": float(vals[k].mean()),
        }
        for k in names
    }


def confusion_frames(y_true, y_pred, n_classes: int = N_CLASSES) -> tuple[pd.DataFrame, pd.DataFrame]:
    cm = confusion_matrix_counts(y_true, y_pred, n_classes)
    raw = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    norm = np.divide(cm.astype(np.float64), row_sums,
                     out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
    return raw, pd.DataFrame(norm, index=CLASS_NAMES, columns=CLASS_NAMES)


def binary_views(df: pd.DataFrame, prob_cols: Iterable[str]) -> dict:
    prob_cols = list(prob_cols)
    out = {}
    for k in range(1, N_CLASSES):
        sub = df.loc[df["y_true"].isin([0, k])]
        if len(sub) == 0 or len(set(sub["y_true"])) < 2:
            continue
        p_bl = sub[prob_cols[0]].to_numpy(dtype=np.float64)
        p_pk = sub[prob_cols[k]].to_numpy(dtype=np.float64)
        pred = np.where(p_bl > p_pk, 0, k)
        yt = sub["y_true"].to_numpy()
        out[f"BL_vs_PA{k}"] = {
            "n": int(len(sub)),
            "accuracy": float((pred == yt).mean()),
            f"recall_PA{k}": float((pred[yt == k] == k).mean()),
            "recall_BL": float((pred[yt == 0] == 0).mean()),
        }
    return out
