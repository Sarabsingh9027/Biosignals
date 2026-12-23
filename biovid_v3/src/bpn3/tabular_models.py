"""Tabular 5-class & ordinal models (Ridge + LightGBM + XGBoost) with fold-local PCA."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit_fold_pca(emb: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray,
                 n_components: int = 48, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit PCA strictly on training subjects only (zero val/test leakage)."""
    k = min(int(n_components), emb.shape[1], len(tr_idx) - 1)
    pca = PCA(n_components=k, svd_solver="randomized", random_state=int(seed))
    return pca.fit_transform(emb[tr_idx]), pca.transform(emb[va_idx]), pca.transform(emb[te_idx])


def run_tabular_fold(X_tr: np.ndarray, y_tr: np.ndarray,
                     X_va: np.ndarray, y_va: np.ndarray,
                     X_te: np.ndarray, cfg: dict, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Train Ridge, LightGBM (5-class), and XGBoost (5-class) on one fold.

    Returns dict[model_name] -> (val_probs [N_val, 5], test_probs [N_test, 5]).
    """
    import lightgbm as lgb
    import xgboost as xgb

    tcfg = cfg.get("tabular", {})
    scaler = StandardScaler()
    Xs_tr = np.clip(scaler.fit_transform(X_tr), -6.0, 6.0).astype(np.float32)
    Xs_va = np.clip(scaler.transform(X_va), -6.0, 6.0).astype(np.float32)
    Xs_te = np.clip(scaler.transform(X_te), -6.0, 6.0).astype(np.float32)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. RidgeClassifier (select best alpha on inner val log-loss / accuracy)
    best_acc, best_pair = -1.0, None
    for alpha in tcfg.get("ridge_alphas", [500.0, 2000.0, 8000.0]):
        rc = RidgeClassifier(alpha=float(alpha))
        rc.fit(Xs_tr, y_tr)
        pv = _softmax(rc.decision_function(Xs_va))
        pt = _softmax(rc.decision_function(Xs_te))
        acc = float((np.argmax(pv, axis=1) == y_va).mean())
        if acc > best_acc:
            best_acc = acc
            best_pair = (pv, pt)
    out["ridge"] = best_pair

    # 2. LightGBM 5-class
    lg = lgb.LGBMClassifier(
        n_estimators=int(tcfg.get("lgb_n_estimators", 360)),
        learning_rate=float(tcfg.get("lgb_lr", 0.03)),
        num_leaves=int(tcfg.get("lgb_num_leaves", 15)),
        min_child_samples=int(tcfg.get("lgb_min_child_samples", 35)),
        colsample_bytree=float(tcfg.get("lgb_colsample", 0.15)),
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=2.0,
        reg_lambda=12.0,
        objective="multiclass",
        num_class=5,
        random_state=int(seed),
        n_jobs=-1,
        verbose=-1,
    )
    lg.fit(X_tr, y_tr)
    out["lgb_5"] = (lg.predict_proba(X_va), lg.predict_proba(X_te))

    # 3. XGBoost 5-class
    xg = xgb.XGBClassifier(
        n_estimators=int(tcfg.get("xgb_n_estimators", 360)),
        learning_rate=float(tcfg.get("xgb_lr", 0.03)),
        max_depth=int(tcfg.get("xgb_max_depth", 4)),
        min_child_weight=10,
        colsample_bytree=float(tcfg.get("lgb_colsample", 0.15)),
        subsample=0.8,
        reg_alpha=2.0,
        reg_lambda=12.0,
        objective="multi:softprob",
        num_class=5,
        tree_method="hist",
        random_state=int(seed),
        n_jobs=-1,
        verbosity=0,
    )
    xg.fit(X_tr, y_tr)
    out["xgb_5"] = (xg.predict_proba(X_va), xg.predict_proba(X_te))

    # 4. Tabular blend (equal average of Ridge + LightGBM + XGBoost)
    pv_ens = (out["ridge"][0] + out["lgb_5"][0] + out["xgb_5"][0]) / 3.0
    pt_ens = (out["ridge"][1] + out["lgb_5"][1] + out["xgb_5"][1]) / 3.0
    out["tab_ens"] = (pv_ens, pt_ens)
    return out
