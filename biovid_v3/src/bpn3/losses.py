"""Losses for PainNet v3: matched smoothing + ordinal BCE + CE + within-subject ranking."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def within_subject_ranking_loss(score: torch.Tensor, y: torch.Tensor,
                                subject_ids: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    same_subj = subject_ids.unsqueeze(1) == subject_ids.unsqueeze(0)
    higher_y = y.unsqueeze(1) > y.unsqueeze(0)
    pair_mask = same_subj & higher_y
    if not pair_mask.any():
        return score.new_tensor(0.0)
    diff = score.unsqueeze(1) - score.unsqueeze(0)
    return F.relu(float(margin) - diff)[pair_mask].mean()


def painnet_loss(out: dict, y: torch.Tensor, subject_ids: torch.Tensor | None = None,
                 cfg: dict | None = None, include_aux: bool = True,
                 include_rank: bool = True) -> tuple[torch.Tensor, dict]:
    lc = (cfg or {}).get("loss", {})
    o, c, s = out["o"], out["c"], out["s"]
    w = torch.as_tensor(lc.get("ordinal_weights", [1.5, 1.25, 1.0, 1.0]),
                        dtype=o.dtype, device=o.device).view(1, -1)
    ord_w = float(lc.get("ordinal_weight", 1.0))
    ce_w = float(lc.get("ce_weight", 0.5))
    rank_w = float(lc.get("rank_weight", 0.5))
    margin = float(lc.get("rank_margin", 0.5))
    aux_w = float(lc.get("aux_weight", 0.25))
    eps = float(lc.get("label_smoothing", 0.05))

    k = torch.arange(o.shape[1], device=o.device).view(1, -1)
    targets = (y.view(-1, 1) > k).to(o.dtype)
    if eps > 0.0:
        targets = targets * (1.0 - eps) + 0.5 * eps
    l_ord = (F.binary_cross_entropy_with_logits(o, targets, reduction="none") * w).mean()
    l_ce = F.cross_entropy(c, y, label_smoothing=eps)

    total = ord_w * l_ord + ce_w * l_ce
    l_rank = o.new_tensor(0.0)
    if include_rank and rank_w > 0.0 and subject_ids is not None:
        l_rank = within_subject_ranking_loss(s, y, subject_ids, margin=margin)
        total = total + rank_w * l_rank

    l_aux = o.new_tensor(0.0)
    if include_aux and aux_w > 0.0:
        terms = []
        if out.get("aux_video") is not None:
            terms.append(F.cross_entropy(out["aux_video"], y, label_smoothing=eps))
        if out.get("aux_physio") is not None:
            terms.append(F.cross_entropy(out["aux_physio"], y, label_smoothing=eps))
        if terms:
            l_aux = torch.stack(terms).mean()
            total = total + aux_w * l_aux

    return total, {
        "loss": float(total.detach()),
        "loss_ord": float(l_ord.detach()),
        "loss_ce": float(l_ce.detach()),
        "loss_rank": float(l_rank.detach()),
        "loss_aux": float(l_aux.detach()),
    }
