"""Step 04: Extract AffectNet (EmotiEffLib) + MediaPipe FaceMesh features (100% pip).

Resumable per video: saves `cache/video_raw/<window_id>.npz` containing:
  - aff_scores: [T_s, 10] (8 emotions + valence + arousal)
  - aff_emb:    [T_s, D_emb] (AffectNet face embeddings)
  - geom:       [T_s, 16] (pain AU geometry + head pose proxies)
  - valid:      [T_s] bool

Run:
    python scripts/04_extract_video_features.py --estimate
    python scripts/04_extract_video_features.py
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.utils import fmt_seconds, load_config  # noqa: E402
from bpn3.video_features import compute_facial_geometry  # noqa: E402

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


class _FaceTracker:
    """Wrapper supporting both legacy mp.solutions.face_mesh and modern mp.tasks.vision.FaceLandmarker."""

    def __init__(self, cache_dir: Path):
        import mediapipe as mp

        self.mode = None
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.mode = "solutions"
            self._impl = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = cache_dir / "models" / "face_landmarker.task"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if not model_path.is_file() or model_path.stat().st_size < 100_000:
                print(f"Downloading MediaPipe face_landmarker.task to {model_path} ...", flush=True)
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(model_path))

            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.mode = "tasks"
            self._impl = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, rgb: np.ndarray) -> np.ndarray | None:
        """Return [468, 3] normalized landmarks or None if no face found."""
        if self.mode == "solutions":
            res = self._impl.process(rgb)
            if not res.multi_face_landmarks:
                return None
            lm = res.multi_face_landmarks[0].landmark
            return np.asarray([[p.x, p.y, p.z] for p in lm[:468]], dtype=np.float32)

        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._impl.detect(mp_img)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        return np.asarray([[p.x, p.y, p.z] for p in lm[:468]], dtype=np.float32)

    def close(self) -> None:
        if hasattr(self._impl, "close"):
            self._impl.close()


def _read_sampled_frames(video_path: str, n_sample: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = set(np.rint(np.linspace(0, total - 1, min(n_sample, total))).astype(int).tolist())
    frames = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx in indices:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true", help="time 20 videos and print ETA")
    args = ap.parse_args()

    cfg = load_config()
    vcfg = cfg["video"]
    n_sample = int(vcfg.get("sample_frames_extract", 32))
    model_name = str(vcfg.get("affectnet_model", "enet_b0_8_va_mtl"))

    index_path = ROOT / "cache" / "index.csv"
    if not index_path.is_file():
        print("ERROR: missing cache/index.csv. Run 02_build_index.py first.")
        return 1
    index = pd.read_csv(index_path, encoding="utf-8")

    out_dir = ROOT / "cache" / "video_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    from emotiefflib.facial_analysis import EmotiEffLibRecognizer

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    fer = EmotiEffLibRecognizer(engine="torch", model_name=model_name, device=device_str)
    # Patch pickled older-timm EfficientNet blocks when running with newer timm
    if hasattr(fer, "model"):
        for mod in fer.model.modules():
            if mod.__class__.__name__ in (
                "DepthwiseSeparableConv", "InvertedResidual", "EdgeResidual", "CondConvResidual", "ConvBnAct"
            ):
                if not hasattr(mod, "conv_s2d"):
                    mod.conv_s2d = None
                if not hasattr(mod, "aa"):
                    mod.aa = torch.nn.Identity()
                if not hasattr(mod, "drop_path"):
                    mod.drop_path = torch.nn.Identity()
        fer.model.eval()
        # Smoke-test 1 dummy frame immediately so any version mismatch fails fast
        _dummy_emb = fer.extract_features([np.zeros((224, 224, 3), dtype=np.uint8)])
        fer.classify_emotions(_dummy_emb, logits=False)
    face_mesh = _FaceTracker(ROOT / "cache")

    if args.estimate:
        step = max(1, len(index) // 20)
        subset = index.iloc[::step].head(20)
    else:
        subset = index

    t0 = time.time()
    n_done = 0
    for row in tqdm(subset.itertuples(index=False), total=len(subset), desc="Video extract"):
        out_path = out_dir / f"{row.window_id}.npz"
        if out_path.is_file():
            continue
        frames = _read_sampled_frames(row.video_path, n_sample)
        t_len = max(1, len(frames))
        geom = np.zeros((t_len, 16), dtype=np.float32)
        valid = np.zeros((t_len,), dtype=bool)
        crops = []

        for fi, rgb in enumerate(frames):
            h, w, _ = rgb.shape
            pts = face_mesh.detect(rgb)
            if pts is not None:
                geom[fi] = compute_facial_geometry(pts)
                valid[fi] = True
                xs = np.clip((pts[:, 0] * w).astype(int), 0, w - 1)
                ys = np.clip((pts[:, 1] * h).astype(int), 0, h - 1)
                x1, x2 = max(0, int(xs.min()) - 10), min(w, int(xs.max()) + 10)
                y1, y2 = max(0, int(ys.min()) - 10), min(h, int(ys.max()) + 10)
                crop = rgb[y1:y2, x1:x2] if (x2 > x1 + 8 and y2 > y1 + 8) else rgb
            else:
                crop = rgb
            crops.append(crop)

        if crops:
            emb = fer.extract_features(crops)
            _, scores = fer.classify_emotions(emb, logits=False)
            aff_emb = np.asarray(emb, dtype=np.float16)
            aff_scores = np.asarray(scores, dtype=np.float32)
            if aff_scores.shape[1] < 10:
                pad = np.zeros((aff_scores.shape[0], 10 - aff_scores.shape[1]), dtype=np.float32)
                aff_scores = np.concatenate([aff_scores, pad], axis=1)
            elif aff_scores.shape[1] > 10:
                aff_scores = aff_scores[:, :10]
        else:
            aff_emb = np.zeros((1, 1280), dtype=np.float16)
            aff_scores = np.zeros((1, 10), dtype=np.float32)

        np.savez(out_path, aff_scores=aff_scores, aff_emb=aff_emb, geom=geom, valid=valid)
        n_done += 1

    face_mesh.close()
    elapsed = time.time() - t0
    print(f"Extracted {n_done} new videos in {fmt_seconds(elapsed)}")
    if args.estimate and n_done > 0:
        print(f"Projected total for {len(index)} videos: {fmt_seconds((elapsed / n_done) * len(index))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
