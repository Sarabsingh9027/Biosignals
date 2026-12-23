"""PainNet v3: Edge-preserving waveform encoders + dispersion-gated multimodal fusion."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIGNAL_ORDER = ("eda", "ecg", "emg")
SIGNAL_CHANNELS = {"eda": 4, "ecg": 1, "emg": 3}
WINDOW_SECONDS = 5.5


def _gn(channels: int, groups: int = 8) -> nn.GroupNorm:
    g = min(int(groups), int(channels))
    while channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, channels)


class FourierTimeEncoding(nn.Module):
    def __init__(self, d: int = 64, n_freqs: int = 12, duration: float = WINDOW_SECONDS):
        super().__init__()
        self.duration = float(duration)
        freqs = torch.linspace(1.0, 20.0, int(n_freqs))
        self.register_buffer("freqs", freqs, persistent=True)
        self.proj = nn.Linear(1 + 2 * int(n_freqs), int(d))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        u = 2.0 * t / self.duration - 1.0
        args = math.pi * u.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sc = torch.stack([torch.sin(args), torch.cos(args)], dim=-1).flatten(-2)
        return self.proj(torch.cat([u.unsqueeze(-1), sc], dim=-1))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.2,
                 use_qkv_proj: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.use_qkv_proj = bool(use_qkv_proj)
        if self.use_qkv_proj:
            self.W_Q = nn.Linear(d_model, d_model)
            self.W_K = nn.Linear(d_model, d_model)
            self.W_V = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(float(dropout))
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, _ = q.shape
        m = k.shape[1]
        if self.use_qkv_proj:
            q, k, v = self.W_Q(q), self.W_K(k), self.W_V(v)
        qh = q.view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        kh = k.view(b, m, self.n_heads, self.d_head).transpose(1, 2)
        vh = v.view(b, m, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(self.d_head)
        if key_padding_mask is not None:
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(b, n, self.d_model)
        return self.W_O(out)


class FeedForward(nn.Module):
    def __init__(self, d: int = 64, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class SelfAttnBlock(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, ffn_hidden: int = 128,
                 dropout_attn: float = 0.2, dropout_ffn: float = 0.3):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads, dropout=dropout_attn, use_qkv_proj=True)
        self.drop1 = nn.Dropout(float(dropout_attn))
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, ffn_hidden, dropout=dropout_ffn)
        self.drop2 = nn.Dropout(float(dropout_ffn))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.drop1(self.attn(h, h, h))
        return x + self.drop2(self.ffn(self.ln2(x)))


class CrossAttnBlock(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, ffn_hidden: int = 128,
                 dropout_attn: float = 0.2, dropout_ffn: float = 0.3):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads, dropout=dropout_attn, use_qkv_proj=True)
        self.drop1 = nn.Dropout(float(dropout_attn))
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, ffn_hidden, dropout=dropout_ffn)
        self.drop2 = nn.Dropout(float(dropout_ffn))

    def forward(self, z: torch.Tensor, context: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        kv = self.ln_kv(context)
        z = z + self.drop1(self.attn(self.ln_q(z), kv, kv, key_padding_mask=key_padding_mask))
        return z + self.drop2(self.ffn(self.ln2(z)))


class SEResBlock(nn.Module):
    def __init__(self, channels: int = 64, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = F.relu(self.conv2(F.relu(self.conv1(x))))
        alpha = torch.sigmoid(self.fc2(F.relu(self.fc1(v.mean(dim=-1)))))
        return x + alpha.unsqueeze(-1) * v


class CausalConv1d(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)[..., : x.shape[-1]]


class CausalTcnMhaBlock(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, ffn_hidden: int = 128,
                 dropout_attn: float = 0.2, dropout_ffn: float = 0.3):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.conv_q = CausalConv1d(d)
        self.conv_k = CausalConv1d(d)
        self.conv_v = CausalConv1d(d)
        self.attn = MultiHeadAttention(d, heads, dropout=dropout_attn, use_qkv_proj=False)
        self.drop1 = nn.Dropout(float(dropout_attn))
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, ffn_hidden, dropout=dropout_ffn)
        self.drop2 = nn.Dropout(float(dropout_ffn))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x).transpose(1, 2)
        q, k, v = self.conv_q(h).transpose(1, 2), self.conv_k(h).transpose(1, 2), self.conv_v(h).transpose(1, 2)
        x = x + self.drop1(self.attn(q, k, v))
        return x + self.drop2(self.ffn(self.ln2(x)))


class BranchL(nn.Module):
    """2816 -> 57 -> 27 -> 13."""

    def __init__(self, c_in: int, d: int = 64, dropout: float = 0.4, norm_groups: int = 8):
        super().__init__()
        mid = max(32, d // 2)
        self.conv1 = nn.Conv1d(c_in, mid, kernel_size=400, stride=50, padding=200)
        self.gn1 = _gn(mid, norm_groups)
        self.pool1 = nn.MaxPool1d(4, 2)
        self.drop = nn.Dropout(float(dropout))
        self.conv2 = nn.Conv1d(mid, d, kernel_size=7, stride=1, padding=3)
        self.gn2 = _gn(d, norm_groups)
        self.conv3 = nn.Conv1d(d, d, kernel_size=7, stride=1, padding=3)
        self.gn3 = _gn(d, norm_groups)
        self.pool2 = nn.MaxPool1d(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.pool1(F.gelu(self.gn1(self.conv1(x)))))
        x = F.gelu(self.gn2(self.conv2(x)))
        x = F.gelu(self.gn3(self.conv3(x)))
        return self.pool2(x)


class BranchS(nn.Module):
    """2816 -> 470 -> 232 -> 58."""

    def __init__(self, c_in: int, d: int = 64, dropout: float = 0.4, norm_groups: int = 8):
        super().__init__()
        mid = max(32, d // 2)
        self.conv1 = nn.Conv1d(c_in, mid, kernel_size=50, stride=6, padding=25)
        self.gn1 = _gn(mid, norm_groups)
        self.pool1 = nn.MaxPool1d(8, 2)
        self.drop = nn.Dropout(float(dropout))
        self.conv2 = nn.Conv1d(mid, d, kernel_size=7, stride=1, padding=3)
        self.gn2 = _gn(d, norm_groups)
        self.conv3 = nn.Conv1d(d, d, kernel_size=7, stride=1, padding=3)
        self.gn3 = _gn(d, norm_groups)
        self.pool2 = nn.MaxPool1d(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.pool1(F.gelu(self.gn1(self.conv1(x)))))
        x = F.gelu(self.gn2(self.conv2(x)))
        x = F.gelu(self.gn3(self.conv3(x)))
        return self.pool2(x)


class PhysioSignalEncoder(nn.Module):
    def __init__(self, c_in: int, d: int = 64, heads: int = 4, ffn_hidden: int = 128,
                 dropout_attn: float = 0.2, dropout_ffn: float = 0.3, dropout_mscn: float = 0.4,
                 n_tokens: int = 16, norm_groups: int = 8, duration: float = WINDOW_SECONDS):
        super().__init__()
        self.duration = float(duration)
        self.branch_L = BranchL(c_in, d, dropout_mscn, norm_groups)
        self.branch_S = BranchS(c_in, d, dropout_mscn, norm_groups)
        self.se_L = SEResBlock(d)
        self.se_S = SEResBlock(d)
        self.enc = CausalTcnMhaBlock(d, heads, ffn_hidden, dropout_attn, dropout_ffn)
        self.branch_emb = nn.Parameter(torch.randn(2, d) * 0.02)
        self.latents = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.resample = CrossAttnBlock(d, heads, ffn_hidden, dropout_attn, dropout_ffn)

    def forward(self, x: torch.Tensor, time_enc: FourierTimeEncoding) -> torch.Tensor:
        seqs = []
        for b_idx, (br, se) in enumerate(((self.branch_L, self.se_L), (self.branch_S, self.se_S))):
            seq = self.enc(se(br(x)).transpose(1, 2))
            n = seq.shape[1]
            times = (torch.arange(n, device=seq.device, dtype=seq.dtype) + 0.5) * self.duration / n
            seqs.append(seq + time_enc(times).unsqueeze(0) + self.branch_emb[b_idx].view(1, 1, -1))
        z = self.latents.unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.resample(z, torch.cat(seqs, dim=1))


class VideoSeqEncoder(nn.Module):
    def __init__(self, in_dim: int = 62, d: int = 64, heads: int = 4, ffn_hidden: int = 128,
                 dropout_attn: float = 0.2, dropout_ffn: float = 0.3, n_tokens: int = 16,
                 norm_groups: int = 8, duration: float = WINDOW_SECONDS):
        super().__init__()
        self.duration = float(duration)
        self.ln_in = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, d)
        self.conv1 = nn.Conv1d(d, d, kernel_size=5, stride=1, padding=2)
        self.gn1 = _gn(d, norm_groups)
        self.conv2 = nn.Conv1d(d, d, kernel_size=5, stride=1, padding=2)
        self.gn2 = _gn(d, norm_groups)
        self.drop = nn.Dropout(float(dropout_ffn))
        self.null_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.latents = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.cross = CrossAttnBlock(d, heads, ffn_hidden, dropout_attn, dropout_ffn)
        self.self1 = SelfAttnBlock(d, heads, ffn_hidden, dropout_attn, dropout_ffn)

    def forward(self, vfeat: torch.Tensor, vmask: torch.Tensor,
                time_enc: FourierTimeEncoding) -> torch.Tensor:
        x = self.proj(self.ln_in(vfeat))
        h = F.gelu(self.gn1(self.conv1(x.transpose(1, 2))))
        h = self.drop(F.gelu(self.gn2(self.conv2(h))))
        x = x + h.transpose(1, 2)
        n = x.shape[1]
        times = (torch.arange(n, device=x.device, dtype=x.dtype) + 0.5) * self.duration / n
        x = x + time_enc(times).unsqueeze(0)
        b = x.shape[0]
        context = torch.cat([x, self.null_token.expand(b, -1, -1)], dim=1)
        mask = torch.cat([vmask.bool(), torch.ones(b, 1, dtype=torch.bool, device=x.device)], dim=1)
        return self.self1(self.cross(self.latents.unsqueeze(0).expand(b, -1, -1), context, mask))


class PredictionHead(nn.Module):
    def __init__(self, d: int = 64, dropout: float = 0.35):
        super().__init__()
        mid = max(32, d // 2)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(float(dropout))
        self.fc_ord = nn.Sequential(nn.Linear(d, mid), nn.GELU(), nn.Linear(mid, 4))
        self.fc_cls = nn.Sequential(nn.Linear(d, mid), nn.GELU(), nn.Linear(mid, 5))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.drop(self.ln(tokens.mean(dim=1)))
        o = self.fc_ord(h)
        c = self.fc_cls(h)
        return o, c, torch.sigmoid(o).sum(dim=1)


class AuxClsHead(nn.Module):
    def __init__(self, d: int = 64, dropout: float = 0.35):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(float(dropout))
        self.fc = nn.Linear(d, 5)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.ln(tokens.mean(dim=1))))


def ordinal_to_probs_smooth(o: torch.Tensor) -> torch.Tensor:
    r = torch.sigmoid(o)
    diffs = torch.stack([
        1.0 - r[:, 0],
        F.relu(r[:, 0] - r[:, 1]),
        F.relu(r[:, 1] - r[:, 2]),
        F.relu(r[:, 2] - r[:, 3]),
        r[:, 3],
    ], dim=1)
    p = diffs + 1e-6
    return p / p.sum(dim=1, keepdim=True)


class PainNetV3(nn.Module):
    """Edge-preserving, dispersion-gated multimodal PainNet v3."""

    def __init__(self, cfg: dict | None = None, mode: str = "fused", video_dim: int = 62):
        super().__init__()
        if mode not in ("fused", "physio_only", "video_only", "eda_only"):
            raise ValueError(f"invalid mode: {mode}")
        self.mode = mode
        cfg = cfg or {}
        m = cfg.get("model", {})
        d = int(m.get("d", 64))
        heads = int(m.get("heads", 4))
        ffn = int(m.get("ffn_hidden", 128))
        da = float(m.get("dropout_attn", 0.20))
        df = float(m.get("dropout_ffn", 0.30))
        dh = float(m.get("dropout_head", 0.35))
        dm = float(m.get("dropout_mscn", 0.40))
        n_tok = int(m.get("n_modality_tokens", 16))
        n_lat = int(m.get("n_fusion_latents", 16))
        n_fus = int(m.get("n_fusion_layers", 2))
        ng = int(m.get("norm_groups", 8))
        disp_dim = int(m.get("dispersion_dim", 6))
        self.p_drop_video = float(m.get("modality_dropout_video", 0.20))
        self.p_drop_physio = float(m.get("modality_dropout_physio", 0.15))

        if mode == "eda_only":
            self.use_signals, self.use_video = ["eda"], False
        elif mode == "physio_only":
            self.use_signals, self.use_video = list(SIGNAL_ORDER), False
        elif mode == "video_only":
            self.use_signals, self.use_video = [], True
        else:
            self.use_signals, self.use_video = list(SIGNAL_ORDER), True

        self.time_enc = FourierTimeEncoding(d, int(m.get("n_fourier_freqs", 12)))
        self.physio_encoders = nn.ModuleDict({
            s: PhysioSignalEncoder(SIGNAL_CHANNELS[s], d, heads, ffn, da, df, dm, n_tok, ng)
            for s in self.use_signals
        })
        if self.use_video:
            self.video_encoder = VideoSeqEncoder(int(video_dim), d, heads, ffn, da, df, n_tok, ng)

        self.modal_names = (["video"] if self.use_video else []) + self.use_signals
        self.modal_emb = nn.Parameter(torch.randn(len(self.modal_names), d) * 0.02)

        # Unlabeled per-subject dispersion gate: scales each modality's token strength [B, n_mod]
        self.disp_gate = nn.Sequential(
            nn.LayerNorm(disp_dim),
            nn.Linear(disp_dim, 32),
            nn.GELU(),
            nn.Linear(32, len(self.modal_names)),
        )

        self.fusion_latents = nn.Parameter(torch.randn(n_lat, d) * 0.02)
        self.fusion_layers = nn.ModuleList([
            nn.ModuleDict({
                "cross": CrossAttnBlock(d, heads, ffn, da, df),
                "self": SelfAttnBlock(d, heads, ffn, da, df),
            })
            for _ in range(n_fus)
        ])

        self.head = PredictionHead(d, dropout=dh)
        if self.use_signals:
            self.aux_physio = AuxClsHead(d, dropout=dh)
        if self.use_video:
            self.aux_video = AuxClsHead(d, dropout=dh)

        self.apply(self._init_weights)
        self._init_special()

    @staticmethod
    def _init_weights(mod: nn.Module) -> None:
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def _init_special(self) -> None:
        with torch.no_grad():
            for name, p in self.named_parameters():
                if any(k in name for k in ("latents", "null_token", "modal_emb", "branch_emb")):
                    p.normal_(0.0, 0.02)

    def _modality_keep_mask(self, device: torch.device) -> list[str]:
        if not self.training or len(self.modal_names) <= 1:
            return list(self.modal_names)
        keep = [n for n in self.modal_names
                if not (n == "video" and torch.rand((), device=device).item() < self.p_drop_video)]
        phys = [n for n in keep if n != "video"]
        if len(phys) > 1 and torch.rand((), device=device).item() < self.p_drop_physio:
            keep.remove(phys[int(torch.randint(0, len(phys), (), device=device).item())])
        return keep or [self.modal_names[0]]

    def forward(self, eda=None, ecg=None, emg=None, disp=None, vfeat=None, vmask=None) -> dict:
        tok_by_mod: dict[str, torch.Tensor] = {}
        physio_inputs = {"eda": eda, "ecg": ecg, "emg": emg}

        if self.use_video:
            tok_by_mod["video"] = self.video_encoder(vfeat.float(), vmask, self.time_enc)
        for s in self.use_signals:
            tok_by_mod[s] = self.physio_encoders[s](physio_inputs[s].float(), self.time_enc)

        aux_video = self.aux_video(tok_by_mod["video"]) if self.use_video else None
        aux_physio = self.aux_physio(torch.cat([tok_by_mod[s] for s in self.use_signals], dim=1)) if self.use_signals else None

        b = next(iter(tok_by_mod.values())).shape[0]
        device = next(iter(tok_by_mod.values())).device
        if disp is None:
            disp = torch.zeros(b, 6, device=device, dtype=torch.float32)
        gate = 0.5 + torch.sigmoid(self.disp_gate(disp.float()))  # in (0.5, 1.5)

        keep = self._modality_keep_mask(device)
        ctx_parts = []
        for idx, name in enumerate(self.modal_names):
            if name in keep:
                g_i = gate[:, idx].view(b, 1, 1)
                ctx_parts.append(tok_by_mod[name] * g_i + self.modal_emb[idx].view(1, 1, -1))
        context = torch.cat(ctx_parts, dim=1)

        z = self.fusion_latents.unsqueeze(0).expand(b, -1, -1)
        for layer in self.fusion_layers:
            z = layer["self"](layer["cross"](z, context))

        o, c, s = self.head(z)
        p_ord = ordinal_to_probs_smooth(o)
        p_cls = torch.softmax(c, dim=1)
        return {
            "o": o, "c": c, "s": s,
            "p": 0.5 * p_ord + 0.5 * p_cls,
            "p_ord": p_ord, "p_cls": p_cls,
            "aux_video": aux_video, "aux_physio": aux_physio,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
