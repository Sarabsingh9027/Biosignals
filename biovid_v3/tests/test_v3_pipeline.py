"""Synthetic unit tests for BioVid PainNet v3 (no raw dataset required)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpn3.calibration import apply_class_bias, fit_class_bias  # noqa: E402
from bpn3.data import SubjectGroupedBatchSampler  # noqa: E402
from bpn3.losses import painnet_loss, within_subject_ranking_loss  # noqa: E402
from bpn3.metrics import compute_metrics  # noqa: E402
from bpn3.model import (  # noqa: E402
    BranchL,
    BranchS,
    CausalConv1d,
    MultiHeadAttention,
    PainNetV3,
    ordinal_to_probs_smooth,
)
from bpn3.physio_features import (  # noqa: E402
    build_waveform_outputs,
    extract_autonomic_tabular,
    filter_and_transform_window,
    fit_subject_waveform_stats,
    subject_normalize_tabular,
)
from bpn3.utils import load_config  # noqa: E402
from bpn3.video_features import (  # noqa: E402
    apply_subject_video_norm,
    build_video_sequence_features,
    compute_facial_geometry,
    fit_subject_video_stats,
    summarize_video_tabular,
)


def test_branch_shapes_exact():
    x = torch.randn(2, 4, 2816)
    assert BranchL(4, 64)(x).shape == (2, 64, 13)
    assert BranchS(4, 64)(x).shape == (2, 64, 58)


def test_causal_conv_is_strictly_causal():
    conv = CausalConv1d(16).eval()
    x1 = torch.randn(1, 16, 20)
    x2 = x1.clone()
    x2[:, :, 12:] += 100.0
    assert torch.allclose(conv(x1)[:, :, :12], conv(x2)[:, :, :12], atol=1e-6)


def test_attention_dropout_active():
    mha = MultiHeadAttention(64, 4, dropout=0.5, use_qkv_proj=True)
    mha.train()
    x = torch.randn(2, 12, 64)
    torch.manual_seed(0)
    y1 = mha(x, x, x)
    torch.manual_seed(1)
    y2 = mha(x, x, x)
    assert not torch.allclose(y1, y2)


def test_edge_preserving_physio_features():
    cfg = load_config()
    rng = np.random.default_rng(0)
    t = np.linspace(0, 5.5, 2816)
    # Simulate late PA4 EDA surge at t=5.5s
    raw_pa4 = {
        "eda": 2.0 + 3.0 * np.exp((t - 5.5) * 1.5) + rng.normal(0, 0.02, 2816),
        "ecg": rng.normal(0, 0.5, 2816),
        "emg": rng.normal(0, 0.2, 2816),
    }
    raw_bl = {
        "eda": 2.0 + rng.normal(0, 0.02, 2816),
        "ecg": rng.normal(0, 0.5, 2816),
        "emg": rng.normal(0, 0.2, 2816),
    }
    tr4 = filter_and_transform_window(raw_pa4, 512.0, cfg["physio"])
    tr0 = filter_and_transform_window(raw_bl, 512.0, cfg["physio"])
    f4 = extract_autonomic_tabular(tr4, 512.0)
    f0 = extract_autonomic_tabular(tr0, 512.0)
    assert f4.shape == f0.shape and len(f4) >= 35
    # First feature (unfiltered edge surge) must be clearly larger for PA4 than BL
    assert f4[0] > f0[0] + 1.0

    wf_stats = fit_subject_waveform_stats({
        k: np.concatenate([tr4[k], tr0[k]]) for k in ("eda", "eda_log_unfilt", "ecg", "emg", "emg_tkeo")
    })
    out = build_waveform_outputs(tr4, wf_stats, 512.0, cfg["physio"])
    assert out["eda"].shape == (4, 2816)
    assert out["ecg"].shape == (1, 2816)
    assert out["emg"].shape == (3, 2816)

    X_tab, disp = subject_normalize_tabular(np.stack([f0, f4]), np.array(["s0", "s0"]))
    assert X_tab.shape == (2, 2 * len(f4))
    assert disp.shape == (2, 6)
    assert np.all(np.isfinite(X_tab)) and np.all(np.isfinite(disp))


def test_video_features_and_sigma_floor():
    pts = np.random.default_rng(0).uniform(0.2, 0.8, size=(468, 3)).astype(np.float32)
    pts[33, :2] = [0.3, 0.4]
    pts[263, :2] = [0.7, 0.4]
    g = compute_facial_geometry(pts)
    assert g.shape == (16,) and np.all(np.isfinite(g))

    aff = np.random.default_rng(1).uniform(0, 1, size=(32, 10)).astype(np.float32)
    geom = np.tile(g, (32, 1))
    valid = np.ones(32, dtype=bool)
    seq, mask = build_video_sequence_features(aff, geom, valid, target_t=138, baseline_frames=25)
    assert seq.shape == (138, 62) and mask.shape == (138,)
    mu, sd = fit_subject_video_stats([seq], [mask], sigma_floor=0.25)
    assert np.all(sd >= 0.25)
    sn = apply_subject_video_norm(seq, mu, sd, clip=6.0)
    vt = summarize_video_tabular(sn, mask)
    assert vt.shape == (62 * 5,) and np.all(np.isfinite(vt))


def test_painnet_v3_modes_and_overfit():
    cfg = load_config()
    b = 8
    eda = torch.randn(b, 4, 2816)
    ecg = torch.randn(b, 1, 2816)
    emg = torch.randn(b, 3, 2816)
    disp = torch.randn(b, 6)
    vfeat = torch.randn(b, 138, 62)
    vmask = torch.ones(b, 138, dtype=torch.bool)

    for mode in ("fused", "physio_only", "video_only", "eda_only"):
        m = PainNetV3(cfg, mode=mode, video_dim=62).eval()
        assert m.count_parameters() < 1_200_000
        out = m(eda=eda, ecg=ecg, emg=emg, disp=disp, vfeat=vfeat, vmask=vmask)
        assert out["p"].shape == (b, 5)
        assert torch.allclose(out["p"].sum(dim=1), torch.ones(b), atol=1e-5)

    # All-invalid video mask must stay finite
    m = PainNetV3(cfg, mode="fused", video_dim=62).eval()
    out_empty = m(eda=eda, ecg=ecg, emg=emg, disp=disp, vfeat=vfeat, vmask=torch.zeros_like(vmask))
    assert torch.all(torch.isfinite(out_empty["p"]))

    # Overfit small batch
    torch.manual_seed(0)
    cfg["model"]["modality_dropout_video"] = 0.0
    cfg["model"]["modality_dropout_physio"] = 0.0
    m = PainNetV3(cfg, mode="fused", video_dim=62)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    y = torch.arange(b) % 5
    sid = torch.arange(b) // 4
    losses = []
    for _ in range(35):
        opt.zero_grad()
        out = m(eda=eda, ecg=ecg, emg=emg, disp=disp, vfeat=vfeat, vmask=vmask)
        loss, _ = painnet_loss(out, y, sid, cfg)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] * 0.5


def test_ordinal_probs_and_calibration():
    p = ordinal_to_probs_smooth(torch.randn(16, 4) * 3.0)
    assert torch.allclose(p.sum(dim=1), torch.ones(16), atol=1e-5)

    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, size=400)
    logits = np.zeros((400, 5))
    logits[np.arange(400), y] = 1.2
    logits[:, 0] += 1.5
    logits += rng.normal(0, 0.5, size=(400, 5))
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    f1_0 = compute_metrics(y, np.argmax(probs, 1))["macro_f1"]
    bias, f1_1 = fit_class_bias(probs, y, max_bias=2.0, n_grid=21)
    assert f1_1 > f1_0 + 0.10
    assert compute_metrics(y, apply_class_bias(probs, bias))["macro_f1"] == f1_1
