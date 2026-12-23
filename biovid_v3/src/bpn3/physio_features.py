"""Edge-preserving & autonomic physiological feature extraction (BioVid PainNet v3).

Fixes v1's 33% physio ceiling by addressing two core signal-processing issues:
  1. `sosfiltfilt` reflect-pads the rising EDA/GSR surge at t = 5.5 s, flattening
     late pain peaks. We keep an UNFILTERED edge-preserving log-GSR channel in
     the waveform tensor AND compute unfiltered edge-anchor features for GBDT/Ridge.
  2. Adds multiplicative sweat transforms (log/sqrt GSR), EMG Teager-Kaiser
     Energy Operator (TKEO), multi-band EMG power, and ECG HR/IBI dynamics.

Waveform shapes per window (float32, L = 2816 at 512 Hz):
  - eda: [4, L] = [eda_filt_norm, eda2_onset_delta, d_eda, eda_unfilt_log_norm]
  - ecg: [1, L] = [ecg_norm]
  - emg: [3, L] = [emg_env_norm, emg2_onset_delta, emg_tkeo_norm]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

PHYSIO_CHANNELS = ("eda", "ecg", "emg")


def butter_filtfilt(x: np.ndarray, fs: float, btype: str, cutoff, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, cutoff, btype=btype, fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def read_bio_window(path: str | Path, columns: dict[str, str],
                    expected_rows: int | None = None) -> dict[str, np.ndarray]:
    df = pd.read_csv(
        path,
        sep="\t",
        usecols=[columns["eda"], columns["ecg"], columns["emg"]],
        dtype=np.float64,
    )
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, got {len(df)}")
    return {
        "eda": df[columns["eda"]].to_numpy(dtype=np.float64),
        "ecg": df[columns["ecg"]].to_numpy(dtype=np.float64),
        "emg": df[columns["emg"]].to_numpy(dtype=np.float64),
    }


def compute_tkeo(x: np.ndarray) -> np.ndarray:
    """Teager-Kaiser Energy Operator: psi[x[n]] = x[n]^2 - x[n-1]*x[n+1]."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    out[1:-1] = np.maximum(0.0, x[1:-1] ** 2 - x[:-2] * x[2:])
    out[0] = out[1]
    out[-1] = out[-2]
    return out


def filter_and_transform_window(raw: dict[str, np.ndarray], fs: float, pcfg: dict) -> dict[str, np.ndarray]:
    """Compute filtered + unfiltered edge-preserving + TKEO channels for one window."""
    order = int(pcfg.get("filter_order", 4))
    eda_raw = np.asarray(raw["eda"], dtype=np.float64)
    ecg_raw = np.asarray(raw["ecg"], dtype=np.float64)
    emg_raw = np.asarray(raw["emg"], dtype=np.float64)

    eda_filt = butter_filtfilt(eda_raw, fs, "lowpass", float(pcfg.get("eda_lowpass_hz", 5.0)), order=order)
    # Shift so min >= 0 before log1p (handles any small negative baseline offset)
    eda_pos = np.maximum(0.0, eda_raw - min(0.0, float(eda_raw.min())))
    eda_log_unfilt = np.log1p(eda_pos)

    ecg_filt = butter_filtfilt(ecg_raw, fs, "bandpass", list(pcfg.get("ecg_bandpass_hz", [0.5, 40.0])), order=order)

    emg_bp = butter_filtfilt(emg_raw, fs, "bandpass", list(pcfg.get("emg_bandpass_hz", [20.0, 200.0])), order=order)
    emg_env = butter_filtfilt(np.abs(emg_bp), fs, "lowpass", float(pcfg.get("emg_envelope_lowpass_hz", 10.0)), order=order)
    emg_tkeo = butter_filtfilt(
        np.log1p(compute_tkeo(emg_bp)),
        fs,
        "lowpass",
        float(pcfg.get("emg_envelope_lowpass_hz", 10.0)),
        order=order,
    )
    return {
        "eda": eda_filt,
        "eda_log_unfilt": eda_log_unfilt,
        "eda_raw": eda_raw,
        "ecg": ecg_filt,
        "emg": emg_env,
        "emg_bp": emg_bp,
        "emg_tkeo": emg_tkeo,
    }


def extract_autonomic_tabular(tr: dict[str, np.ndarray], fs: float = 512.0) -> np.ndarray:
    """Extract ~44 edge-preserving & autonomic features for one window (before subject norm)."""
    g = tr["eda_raw"]
    g_log = tr["eda_log_unfilt"]
    g_sqrt = np.sqrt(np.maximum(0.0, g - min(0.0, float(g.min()))))
    gf = tr["eda"]
    ecg = tr["ecg"]
    emg_env = tr["emg"]
    emg_bp = tr["emg_bp"]
    tkeo = tr["emg_tkeo"]

    feats: list[float] = []
    # 1. Edge-preserving unfiltered GSR features (captures late PA4 surge at t=5.5s!)
    for arr in (g, g_log, g_sqrt):
        g_end = float(np.median(arr[-64:]))
        g_start = float(np.median(arr[:512]))
        g_mid_min = float(arr[512:2048].min())
        g_p20 = float(np.percentile(arr, 20))
        g_last1s = float(np.median(arr[-1024:]))
        feats.extend([
            g_end - g_mid_min,
            2.0 * g_end - g_last1s - float(arr.min()),
            g_end - g_p20,
            g_end - g_start,
            float(arr.max() - arr[:512].min()),
            float(arr[-1024:].mean() - arr[:1024].mean()),
        ])

    # 2. GSR upward dominance & monotonicity (on filtered EDA)
    dg = np.diff(gf)
    up_sum = float(np.sum(np.maximum(dg, 0.0)))
    dn_sum = float(np.sum(np.maximum(-dg, 0.0)))
    feats.extend([
        float(gf.mean()),
        float(gf.std()),
        float(np.percentile(gf, 90) - np.percentile(gf, 10)),
        up_sum / (up_sum + dn_sum + 1e-6),
        float((dg > 0).mean()),
        float(np.argmax(gf)) / float(len(gf)),
    ])

    # 3. EMG envelope, TKEO, and multi-band spectral power
    feats.extend([
        float(emg_env.mean()),
        float(emg_env.std()),
        float(emg_env.max()),
        float(emg_env[1024:].mean() - emg_env[:512].mean()),
        float(tkeo.mean()),
        float(tkeo.max()),
        float(np.percentile(tkeo, 95)),
    ])
    freqs, psd = signal.welch(emg_bp, fs=fs, nperseg=min(512, len(emg_bp)))
    for f_lo, f_hi in ((20.0, 60.0), (60.0, 120.0), (120.0, 200.0)):
        m = (freqs >= f_lo) & (freqs < f_hi)
        feats.append(float(np.log1p(psd[m].sum())) if np.any(m) else 0.0)

    # 4. ECG R-peak HR / IBI / RMSSD + amplitude stats
    ecg_std = float(ecg.std()) + 1e-6
    peaks, _ = signal.find_peaks(ecg, height=float(ecg.mean() + 0.8 * ecg_std), distance=int(0.35 * fs))
    if len(peaks) >= 3:
        ibi = np.diff(peaks) / fs
        hr = 60.0 / np.clip(ibi, 0.3, 2.0)
        rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)))
        hr_slope = float(hr[-1] - hr[0])
        feats.extend([float(hr.mean()), float(hr.std()), rmssd, hr_slope, float(len(peaks))])
    else:
        feats.extend([70.0, 0.0, 0.0, 0.0, float(len(peaks))])
    feats.extend([float(ecg.std()), float(np.percentile(ecg, 95) - np.percentile(ecg, 5))])

    # 5. Lagged EMG -> GSR coupling (cross-correlation peak in 0..2s lag)
    emg_ds = emg_env[::16] - emg_env[::16].mean()
    eda_ds = gf[::16] - gf[::16].mean()
    denom = float(np.linalg.norm(emg_ds) * np.linalg.norm(eda_ds)) + 1e-6
    max_corr = 0.0
    for lag in range(0, min(64, len(emg_ds) // 2), 4):
        c = float(np.dot(emg_ds[: len(emg_ds) - lag], eda_ds[lag:])) / denom
        if abs(c) > abs(max_corr):
            max_corr = c
    feats.append(max_corr)

    arr = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def fit_subject_waveform_stats(pooled: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    stats_out: dict[str, dict[str, float]] = {}
    for ch, arr in pooled.items():
        x = np.asarray(arr, dtype=np.float64).ravel()
        m = float(np.median(x))
        q = float(np.percentile(x, 75) - np.percentile(x, 25))
        stats_out[ch] = {"median": m, "iqr": q}
    return stats_out


def normalize_channel(x: np.ndarray, median: float, iqr: float,
                      clip: float = 10.0, eps: float = 1e-6) -> np.ndarray:
    return np.clip((np.asarray(x, dtype=np.float64) - median) / (iqr + eps), -clip, clip)


def baseline_subtract(x: np.ndarray, baseline_samples: int = 512) -> np.ndarray:
    b = min(int(baseline_samples), x.shape[-1])
    return x - np.median(x[..., :b], axis=-1, keepdims=True)


def smooth_derivative(x: np.ndarray, fs: float, smooth_hz: float = 2.0,
                      order: int = 4, clip: float = 10.0) -> np.ndarray:
    xs = butter_filtfilt(x, fs, "lowpass", smooth_hz, order=order)
    dx = np.gradient(xs, 1.0 / fs, axis=-1)
    return np.clip(dx, -clip, clip)


def build_waveform_outputs(tr: dict[str, np.ndarray], stats_map: dict[str, dict[str, float]],
                           fs: float, pcfg: dict) -> dict[str, np.ndarray]:
    clip = float(pcfg.get("norm_clip", 10.0))
    eps = float(pcfg.get("norm_eps", 1e-6))
    b_samples = int(pcfg.get("baseline_samples", 512))
    d_hz = float(pcfg.get("eda_deriv_smooth_hz", 2.0))
    order = int(pcfg.get("filter_order", 4))

    eda_n = normalize_channel(tr["eda"], stats_map["eda"]["median"], stats_map["eda"]["iqr"], clip, eps)
    eda_log_n = normalize_channel(tr["eda_log_unfilt"], stats_map["eda_log_unfilt"]["median"],
                                  stats_map["eda_log_unfilt"]["iqr"], clip, eps)
    eda2 = baseline_subtract(eda_n, b_samples)
    d_eda = smooth_derivative(eda_n, fs, smooth_hz=d_hz, order=order, clip=clip)

    ecg_n = normalize_channel(tr["ecg"], stats_map["ecg"]["median"], stats_map["ecg"]["iqr"], clip, eps)

    emg_n = normalize_channel(tr["emg"], stats_map["emg"]["median"], stats_map["emg"]["iqr"], clip, eps)
    emg2 = baseline_subtract(emg_n, b_samples)
    emg_tkeo_n = normalize_channel(tr["emg_tkeo"], stats_map["emg_tkeo"]["median"],
                                   stats_map["emg_tkeo"]["iqr"], clip, eps)

    out = {
        "eda": np.stack([eda_n, eda2, d_eda, eda_log_n], axis=0).astype(np.float32),
        "ecg": ecg_n[None, :].astype(np.float32),
        "emg": np.stack([emg_n, emg2, emg_tkeo_n], axis=0).astype(np.float32),
    }
    for k, v in out.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"non-finite values in {k}")
    return out


def subject_normalize_tabular(X_raw: np.ndarray, subjects: np.ndarray, clip: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Label-free per-subject z-score + Gaussianized rank views, plus unlabeled dispersion [N, 6]."""
    X_raw = np.asarray(X_raw, dtype=np.float64)
    n, d = X_raw.shape
    X_z = np.zeros((n, d), dtype=np.float32)
    X_rk = np.zeros((n, d), dtype=np.float32)
    disp = np.zeros((n, 6), dtype=np.float32)

    for s in np.unique(subjects):
        m = subjects == s
        Xs = X_raw[m]
        mu = Xs.mean(axis=0, keepdims=True)
        sd = np.maximum(Xs.std(axis=0, keepdims=True), 1e-4)
        X_z[m] = np.clip((Xs - mu) / sd, -clip, clip).astype(np.float32)

        # Rank-Gaussianized view per feature within subject (0..1 -> normal quantiles)
        rk = np.zeros_like(Xs)
        ns = Xs.shape[0]
        for j in range(d):
            r = stats.rankdata(Xs[:, j], method="average") / (ns + 1.0)
            rk[:, j] = stats.norm.ppf(np.clip(r, 1e-3, 1.0 - 1e-3))
        X_rk[m] = np.clip(rk, -clip, clip).astype(np.float32)

        # 6 unlabeled dispersion descriptors for PainNetV3's dynamic modality gate
        # (log std of key raw EDA, log-EDA, EMG, TKEO, ECG features)
        pick = [0, 6, 18, 24, 28, 34] if d >= 35 else list(range(min(6, d)))
        d_vec = np.log1p(Xs[:, pick].std(axis=0)).astype(np.float32)
        disp[m] = d_vec[None, :]

    X_tab = np.concatenate([X_z, X_rk], axis=1).astype(np.float32)
    return np.nan_to_num(X_tab, nan=0.0), np.nan_to_num(disp, nan=0.0)
