"""RAM-cached dataset, synchronous augmentation, and subject-grouped batch sampler."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

FS = 512
FPS = 25
N_BIO = 2816
N_VIDEO = 138
EDA_CH = 4
ECG_CH = 1
EMG_CH = 3
VIDEO_SEQ_DIM = 62


def _shift_rows(x: np.ndarray, shift: int, axis: int = 0) -> np.ndarray:
    if shift == 0:
        return x
    out = np.empty_like(x)
    n = x.shape[axis]
    if abs(shift) >= n:
        edge = np.take(x, [0] if shift > 0 else [n - 1], axis=axis)
        return np.repeat(edge, n, axis=axis)
    src = [slice(None)] * x.ndim
    dst = [slice(None)] * x.ndim
    if shift > 0:
        src[axis] = slice(0, n - shift)
        dst[axis] = slice(shift, n)
        out[tuple(dst)] = x[tuple(src)]
        edge = np.take(x, [0], axis=axis)
        dst[axis] = slice(0, shift)
        out[tuple(dst)] = np.repeat(edge, shift, axis=axis)
    else:
        k = -shift
        src[axis] = slice(k, n)
        dst[axis] = slice(0, n - k)
        out[tuple(dst)] = x[tuple(src)]
        edge = np.take(x, [n - 1], axis=axis)
        dst[axis] = slice(n - k, n)
        out[tuple(dst)] = np.repeat(edge, k, axis=axis)
    return out


class BioVidV3Data:
    """Loads waveforms + unlabeled dispersion + optional video sequences into RAM."""

    def __init__(self, root: str | Path, require_video: bool = True):
        self.root = Path(root)
        index = pd.read_csv(self.root / "cache" / "index.csv", encoding="utf-8")
        self.index = index.reset_index(drop=True)
        n = len(self.index)

        self.y = self.index["label"].to_numpy(dtype=np.int64)
        self.window_ids = self.index["window_id"].to_numpy(dtype=object)
        self.subjects = self.index["subject"].to_numpy(dtype=object)
        self.subject_names = sorted(pd.unique(self.index["subject"]).tolist())
        subj_to_idx = {s: i for i, s in enumerate(self.subject_names)}
        self.subject_ids = np.asarray([subj_to_idx[s] for s in self.subjects], dtype=np.int64)

        self.eda = np.empty((n, EDA_CH, N_BIO), dtype=np.float32)
        self.ecg = np.empty((n, ECG_CH, N_BIO), dtype=np.float32)
        self.emg = np.empty((n, EMG_CH, N_BIO), dtype=np.float32)

        for i, wid in enumerate(self.window_ids):
            p = self.root / "cache" / "physio" / f"{wid}.npz"
            if not p.is_file():
                raise FileNotFoundError(f"physio cache missing: {p}")
            with np.load(p) as z:
                self.eda[i] = z["eda"].astype(np.float32, copy=False)
                self.ecg[i] = z["ecg"].astype(np.float32, copy=False)
                self.emg[i] = z["emg"].astype(np.float32, copy=False)

        ptab = np.load(self.root / "cache" / "physio_tab.npz")
        self.disp = ptab["disp"].astype(np.float32, copy=False)

        self.has_video = False
        self.video_dim = VIDEO_SEQ_DIM
        vid_dir = self.root / "cache" / "video"
        sample_vp = vid_dir / f"{self.window_ids[0]}.npy" if n > 0 else None
        if sample_vp is not None and sample_vp.is_file():
            v0 = np.load(sample_vp, mmap_mode="r")
            self.video_dim = int(v0.shape[1])
            self.vfeat = np.empty((n, N_VIDEO, self.video_dim), dtype=np.float32)
            self.vmask = np.empty((n, N_VIDEO), dtype=bool)
            for i, wid in enumerate(self.window_ids):
                vp = vid_dir / f"{wid}.npy"
                mp = vid_dir / f"{wid}_mask.npy"
                self.vfeat[i] = np.load(vp).astype(np.float32, copy=False)
                self.vmask[i] = np.load(mp).astype(bool, copy=False)
            self.has_video = True
        elif require_video:
            raise FileNotFoundError(
                f"video cache missing in {vid_dir}. Run 04_extract_video_features.py and "
                f"05_build_video_cache.py first, or use --mode physio_only."
            )
        else:
            self.vfeat = np.zeros((n, 1, self.video_dim), dtype=np.float32)
            self.vmask = np.zeros((n, 1), dtype=bool)

    def __len__(self) -> int:
        return len(self.y)


class BioVidV3Windows(Dataset):
    def __init__(self, data: BioVidV3Data, indices, train: bool = False, seed: int = 0,
                 aug_cfg: dict | None = None, y_override: np.ndarray | None = None):
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.train = bool(train)
        self.rng = np.random.default_rng(int(seed))
        self.aug = aug_cfg or {}
        self.y_override = None if y_override is None else np.asarray(y_override, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def subset_subject_ids(self) -> np.ndarray:
        return self.data.subject_ids[self.indices]

    def _augment(self, eda, ecg, emg, vfeat, vmask):
        rng = self.rng
        max_shift = float(self.aug.get("time_shift_s", 0.25))
        tau = rng.uniform(-max_shift, max_shift)
        s_bio = int(round(tau * FS))
        s_vid = int(round(tau * FPS))

        eda = _shift_rows(eda, s_bio, axis=1)
        ecg = _shift_rows(ecg, s_bio, axis=1)
        emg = _shift_rows(emg, s_bio, axis=1)

        nf = float(self.aug.get("physio_noise_frac", 0.03))
        lo = float(self.aug.get("physio_scale_low", 0.9))
        hi = float(self.aug.get("physio_scale_high", 1.1))
        for arr in (eda, ecg, emg):
            std = arr.std(axis=1, keepdims=True)
            arr += rng.normal(0.0, 1.0, size=arr.shape).astype(np.float32) * (nf * std)
            arr *= rng.uniform(lo, hi, size=(arr.shape[0], 1)).astype(np.float32)

        if self.data.has_video:
            vfeat = _shift_rows(vfeat, s_vid, axis=0)
            vmask = _shift_rows(vmask, s_vid, axis=0)
            vfeat += rng.normal(0.0, float(self.aug.get("video_noise_std", 0.03)), size=vfeat.shape).astype(np.float32)
            drop = rng.random(vmask.shape[0]) < float(self.aug.get("video_mask_frac", 0.10))
            vmask = vmask & ~drop
            if not vmask.any():
                vmask[int(rng.integers(0, vmask.shape[0]))] = True
        return eda, ecg, emg, vfeat, vmask

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        d = self.data
        eda = d.eda[j].copy()
        ecg = d.ecg[j].copy()
        emg = d.emg[j].copy()
        vfeat = d.vfeat[j].copy()
        vmask = d.vmask[j].copy()
        if self.train:
            eda, ecg, emg, vfeat, vmask = self._augment(eda, ecg, emg, vfeat, vmask)
        y = int(d.y[j] if self.y_override is None else self.y_override[j])
        return {
            "eda": eda,
            "ecg": ecg,
            "emg": emg,
            "disp": d.disp[j].copy(),
            "vfeat": vfeat,
            "vmask": vmask,
            "y": y,
            "subject_id": int(d.subject_ids[j]),
            "subject": str(d.subjects[j]),
            "window_id": str(d.window_ids[j]),
        }


class SubjectGroupedBatchSampler(Sampler[list[int]]):
    def __init__(self, subject_ids: np.ndarray, subjects_per_batch: int = 8,
                 windows_per_subject: int = 8, seed: int = 0):
        self.subject_ids = np.asarray(subject_ids, dtype=np.int64)
        self.spb = int(subjects_per_batch)
        self.wps = int(windows_per_subject)
        self.seed = int(seed)
        self.epoch = 0
        self.by_subject: dict[int, list[int]] = {}
        for pos, sid in enumerate(self.subject_ids):
            self.by_subject.setdefault(int(sid), []).append(pos)
        self.subjects = sorted(self.by_subject.keys())
        self.n_batches = max(1, len(self.subject_ids) // max(1, self.spb * self.wps))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 997)
        chunks: list[list[int]] = []
        for sid in self.subjects:
            idxs = self.by_subject[sid].copy()
            rng.shuffle(idxs)
            for k in range(0, len(idxs) - self.wps + 1, self.wps):
                chunks.append(idxs[k : k + self.wps])
        rng.shuffle(chunks)

        batch: list[int] = []
        used = 0
        for grp in chunks:
            batch.extend(grp)
            used += 1
            if used == self.spb:
                yield batch
                batch = []
                used = 0
        if len(batch) >= 2 * self.wps:
            yield batch


def make_eval_loader(dataset: Dataset, batch_size: int = 64):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        drop_last=False, pin_memory=torch.cuda.is_available(),
    )
