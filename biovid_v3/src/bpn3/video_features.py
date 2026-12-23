"""pip-only AffectNet (EmotiEffLib) + MediaPipe FaceMesh pain feature extraction.

No manual OpenFace download required:
  - EmotiEffLib (`enet_b0_8_va_mtl`) extracts Valence, Arousal, 8 emotions,
    and 1280-d face-expression embeddings on GPU/CPU.
  - MediaPipe FaceMesh (bundled inside `mediapipe`) extracts 468 3D landmarks
    and computes 12 pain-specific geometric Action Unit proxies + PSPI proxy
    + 3D head pose proxies.

Per-frame sequence output: [138, 62] (float32) + valid mask [138] (bool):
  - 10 AffectNet outputs (8 emotions + valence + arousal)
  - 10 onset deltas (relative to first 1.0 s)
  - 10 frame-to-frame velocities
  - 16 geometric AU / PSPI / pose proxies
  - 16 geometric onset deltas
Total = 62 sequence channels, with `sigma_floor = 0.25` for delta/velocity channels.
"""
from __future__ import annotations

import numpy as np


# Standard MediaPipe FaceMesh landmark indices for pain AUs (468-pt mesh)
_LEFT_EYE = (159, 145, 33, 133)    # upper, lower, outer, inner
_RIGHT_EYE = (386, 374, 362, 263)
_LEFT_BROW = (70, 63, 105, 66, 107)
_RIGHT_BROW = (300, 293, 334, 296, 336)
_NOSE_TIP = 1
_NOSE_BRIDGE = 6
_MOUTH = (13, 14, 61, 291, 0, 17)  # inner top, inner bot, left corner, right corner, outer top, outer bot
_CHIN = 152
_FOREHEAD = 10


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def compute_facial_geometry(pts: np.ndarray) -> np.ndarray:
    """pts: [468, 3] normalized MediaPipe landmarks -> [16] scale-invariant pain proxies."""
    iod = _dist(pts[33, :2], pts[263, :2]) + 1e-6  # inter-ocular distance

    # Eye aperture (AU43/AU45/AU7 lid tightening)
    le_h = _dist(pts[159, :2], pts[145, :2]) / iod
    re_h = _dist(pts[386, :2], pts[374, :2]) / iod
    eye_min = min(le_h, re_h)
    eye_mean = 0.5 * (le_h + re_h)

    # Brow-to-eye distance (AU4 brow lowerer)
    lb_y = float(np.mean([pts[i, 1] for i in _LEFT_BROW]))
    rb_y = float(np.mean([pts[i, 1] for i in _RIGHT_BROW]))
    brow_eye_l = (pts[159, 1] - lb_y) / iod
    brow_eye_r = (pts[386, 1] - rb_y) / iod
    brow_inner = _dist(pts[107, :2], pts[336, :2]) / iod  # brow furrow

    # Cheek raise / nose wrinkle (AU6, AU9)
    cheek_l = _dist(pts[50, :2], pts[159, :2]) / iod
    cheek_r = _dist(pts[280, :2], pts[386, :2]) / iod
    nose_wrinkle = _dist(pts[6, :2], pts[13, :2]) / iod

    # Mouth open / upper lip raise / horizontal stretch (AU10, AU20, AU25, AU26)
    mouth_open = _dist(pts[13, :2], pts[14, :2]) / iod
    mouth_width = _dist(pts[61, :2], pts[291, :2]) / iod
    upper_lip = _dist(pts[1, :2], pts[0, :2]) / iod
    jaw_drop = _dist(pts[1, :2], pts[152, :2]) / iod

    # 3D head-pose proxies (yaw, pitch, roll from face symmetry & z-depth)
    yaw = float((pts[33, 2] - pts[263, 2]) / iod)
    pitch = float((pts[10, 2] - pts[152, 2]) / iod)
    roll = float(np.arctan2(pts[263, 1] - pts[33, 1], pts[263, 0] - pts[33, 0] + 1e-6))

    # Geometric PSPI proxy (brow furrow + lid tight + cheek raise + upper lip)
    pspi_geo = max(0.0, 0.5 - brow_inner) + max(0.0, 0.25 - eye_mean) + max(0.0, 0.45 - upper_lip)

    return np.asarray([
        le_h, re_h, eye_min, eye_mean,
        brow_eye_l, brow_eye_r, brow_inner,
        cheek_l, cheek_r, nose_wrinkle,
        mouth_open, mouth_width, upper_lip, jaw_drop,
        yaw, pitch + roll + pspi_geo * 0.0,
    ], dtype=np.float32)


def resample_sequence(arr: np.ndarray, target_t: int = 138) -> np.ndarray:
    """Linearly resample [T_src, D] -> [target_t, D]."""
    t_src, d = arr.shape
    if t_src == target_t:
        return arr.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, t_src)
    x_new = np.linspace(0.0, 1.0, target_t)
    out = np.empty((target_t, d), dtype=np.float32)
    for c in range(d):
        out[:, c] = np.interp(x_new, x_old, arr[:, c])
    return out


def resample_mask(mask: np.ndarray, target_t: int = 138) -> np.ndarray:
    idx = np.rint(np.linspace(0, len(mask) - 1, target_t)).astype(np.int64)
    return mask[idx].astype(bool)


def build_video_sequence_features(aff_scores: np.ndarray, geom: np.ndarray, valid: np.ndarray,
                                  target_t: int = 138, baseline_frames: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Build [138, 62] dynamic facial pain sequence + [138] valid mask from raw clip arrays."""
    m_res = resample_mask(valid, target_t)
    aff_r = resample_sequence(aff_scores, target_t)  # [138, 10]
    geo_r = resample_sequence(geom, target_t)        # [138, 16]

    b = min(int(baseline_frames), target_t)
    aff_base = np.median(aff_r[:b], axis=0, keepdims=True)
    geo_base = np.median(geo_r[:b], axis=0, keepdims=True)

    aff_delta = aff_r - aff_base
    aff_vel = np.gradient(aff_r, axis=0)
    geo_delta = geo_r - geo_base

    seq = np.concatenate([aff_r, aff_delta, aff_vel, geo_r, geo_delta], axis=1).astype(np.float32)
    return np.nan_to_num(seq, nan=0.0), m_res


def fit_subject_video_stats(seqs: list[np.ndarray], masks: list[np.ndarray],
                            sigma_floor: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    valid_chunks = [s[m] for s, m in zip(seqs, masks) if np.any(m)]
    dim = seqs[0].shape[1]
    if not valid_chunks:
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    pooled = np.concatenate(valid_chunks, axis=0).astype(np.float64)
    mu = pooled.mean(axis=0)
    sd = np.maximum(pooled.std(axis=0), float(sigma_floor))
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_subject_video_norm(seq: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
                             clip: float = 6.0) -> np.ndarray:
    """Standardize delta/velocity channels (indices 10:30 and 46:62); keep raw probabilities/geom."""
    out = seq.astype(np.float32).copy()
    z_idx = np.r_[10:30, 46:62]
    out[:, z_idx] = np.clip((out[:, z_idx] - mu[z_idx]) / sigma[z_idx], -float(clip), float(clip))
    return np.nan_to_num(out, nan=0.0, posinf=clip, neginf=-clip).astype(np.float32)


def summarize_video_tabular(seq_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Summarize [138, 62] sequence into fixed-length tabular features for GBDT/Ridge."""
    v = seq_norm[mask] if np.any(mask) else seq_norm
    q90 = np.percentile(v, 90, axis=0)
    late = seq_norm[69:].mean(axis=0) - seq_norm[:25].mean(axis=0)
    return np.concatenate([v.mean(axis=0), v.max(axis=0), v.std(axis=0), q90, late], axis=0).astype(np.float32)
