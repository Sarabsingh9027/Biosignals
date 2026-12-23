# BioVid PainNet v3 — Hybrid Edge-Preserving Multimodal 5-Class Pipeline

Built from scratch to break **>40% 5-class accuracy** (`BL, PA1, PA2, PA3, PA4`) on **BioVid Part A** under **strict 87-subject Leave-One-Subject-Out (LOSO)** validation, combining:
1. **Fixes for v1's 33% physio / 35% fusion bottlenecks:**
   - **Edge-preserving GSR/EDA features**: fixes `sosfiltfilt` reflect-padding flattening at `t = 5.5 s` where late `PA4` sweat surges peak.
   - **Autonomic + multiplicative physiology**: `log(GSR)`, `sqrt(GSR)`, EMG Teager-Kaiser Energy Operator (TKEO), multi-band EMG power, ECG HR/IBI stats, and 8-channel temporal waveforms.
   - **AffectNet + MediaPipe 52 ARKit Blendshapes + PSPI** (100% `pip`-installable, GPU-accelerated) replacing frozen ImageNet TNT-S, with `sigma_floor = 0.25` so stoic subjects' tracking jitter is never amplified.
   - **Bug-fixed `PainNetV3`**: active attention dropout, `GroupNorm` (safe for subject-grouped ranking batches), balanced 16-token fusion, unlabeled **dispersion-conditioned modality gate**, modality dropout, auxiliary unimodal heads, within-subject ranking loss, `val_loss` early stopping + top-3 checkpoint averaging, and inner-val class-bias calibration.
2. **Hybrid Tabular + Deep Ensemble (v6 breakthrough):**
   - On 87 subjects, regularized `Ridge` + `LightGBM` + `XGBoost` over domain-engineered features complement deep sequence models (`PainNetV3`). Step `09` evaluates each family individually and their **unbiased hybrid ensemble** on strict 87-fold LOSO.

---

## 1. Setup on Your Training PC

```powershell
# 1. Copy the entire biovid_v3 folder to the target PC (e.g. D:\biovid_v3)
cd D:\biovid_v3

# 2. Create and activate a Python 3.10-3.12 virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install PyTorch with CUDA matching your GPU:
#    https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Install all other dependencies (100% pip, no manual OpenFace zip needed)
pip install -r requirements.txt
```

Update `configs/default.yaml` with your dataset paths:
- `paths.signals_root`
- `paths.video_root`

---

## 2. Exact Run Order (One After Another)

Run all commands from the `biovid_v3` root folder. Every long script is **resumable**.

| Step | Command | What It Does | Output |
|---:|---|---|---|
| **0 (Test)** | `pytest -v` | Synthetic unit tests (no dataset needed). | Pass/fail summary |
| **1** | `python scripts/01_inspect_dataset.py` | Verifies folder structure, sample rates (~512 Hz), and video FPS/frame counts. | `outputs/inspect_report.txt` |
| **2** | `python scripts/02_build_index.py` | Builds master 8,700-row index (`87 subjects x 100 windows`, 20/class). | `cache/index.csv` |
| **3** | `python scripts/03_build_physio_cache.py` | Extracts 8-ch waveforms + edge-preserving GSR/ECG/EMG tabular features (`~3-5 min`). | `cache/physio/*.npz`, `cache/physio_tab.npz` |
| **4a** | `python scripts/04_extract_video_features.py --estimate` | Times MediaPipe + AffectNet (`emotiefflib`) on 20 videos and prints ETA. | Console ETA |
| **4b** | `python scripts/04_extract_video_features.py` | Extracts 52 ARKit blendshapes + pose + AffectNet embeddings on all 8,700 videos (resumable). | `cache/video_raw/*.npz` |
| **5** | `python scripts/05_build_video_cache.py` | Builds temporal sequences `[138, 62]` + tabular summaries + pooled embeddings with `sigma_floor`. | `cache/video/*.npy`, `cache/video_tab.npz` |
| **6** | `python scripts/06_make_splits.py` | Creates deterministic 87-fold LOSO splits (`78 train / 8 val / 1 test`). | `outputs/splits.json` |
| **7** | `python scripts/07_run_tabular_loso.py --mode all` | Runs 87-fold LOSO for `Ridge`, `LightGBM`, and `XGBoost` (`physio`, `video`, `fused`, `shuffled`). Fast (~5-10 min)! | `outputs/preds_tab_*` |
| **8a (Screen)** | `python scripts/08_run_deep_loso.py --mode fused --folds 0:10` | Fast 10-fold screen for `PainNetV3`. | `outputs/preds_deep_fused/` |
| **8b (Full)** | `python scripts/08_run_deep_loso.py --mode physio_only` | Full 87-fold LOSO for deep `physio_only`. | `outputs/preds_deep_physio_only/` |
| **8c (Full)** | `python scripts/08_run_deep_loso.py --mode fused` | Full 87-fold LOSO for deep `fused` (`PainNetV3`). Optional: `--seeds 0,1,2`. | `outputs/preds_deep_fused/` |
| **9** | `python scripts/09_make_report.py` | Evaluates Tabular, Deep, and **Hybrid (Tabular + Deep)** on 87-fold LOSO with 95% CIs, QWK, confusion matrices, and Wilcoxon tests. | `outputs/report_*` |

> **Tip:** You can run Steps `01 -> 02 -> 03 -> 06 -> 07 --mode physio -> 08 --mode physio_only` **before** running video extraction (`04`–`05`) to benchmark the new edge-preserving physio pipeline immediately.
