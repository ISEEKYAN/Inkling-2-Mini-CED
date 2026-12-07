"""Self-contained Inkling 2 Mini PyTorch model supporting Base, CED, First-Full, NoPE-MLA & Fake NVFP4.

Design invariants from the model spec:
- Exact FP32 arithmetic for RMSNorm, L2Clip, BlockAttentionResidual, MessageGate, SConv, Router,
  SoftcappedSwiGLU, and MoE weighted accumulation.
- True seq_idx isolation for BOTH static (82 calls) and dynamic (3/4 calls) SConv.
- Two MoE backends: 'grouped_mm' (fused grouped_mm tensor cores) and 'eager' (reference verification).
- Two Attention backends: 'triton' (Kernel 1 Forward) and 'eager' (reference verification).
- Zero-shot / Phase 0 experiment hooks:
    * first_full: Visits 23/29/35/41 read Pass-1 KV (Visits 11/17) without writing.
    * w_replay: CED Bounded Replay window; prefix [0, L - w_replay) runs 18-visit Encoder only,
                tail [L - w_replay, L) runs 30-visit Decoder with rectangular Full Attention (q_offset).
    * mla_modules: Optional per-source NoPE-MLA (W_down, W_up_K, W_up_V) for Visits 5, 11, 17, 47.
    * ced_bridge: Optional Visit-47 BlockAttnRes-CED Bridge reading (embed, out_5, out_11_p1, out_17_p1).
    * fake_nvfp4_kv: Optional exact E2M1 + block-16 FP8-E4M3 quantization noise on Full KV / Latents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .inkling2_loader import Inkling2Config
from .triton_attn_fwd import eager_inkling_attention, triton_inkling_attention_fwd


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    y = xf * (threshold / (norm + 1e-6)).clamp(max=1.0)
    return y.to(x.dtype)


def log_scale(x: torch.Tensor, position_ids: torch.Tensor, floor: float, alpha: float) -> torch.Tensor:
    # position_ids: [B, L]
    tau = 1.0 + alpha * torch.log(((position_ids.float() + 1.0) / floor).clamp(min=1.0))
    return (x.float() * tau[:, :, None, None]).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x.float() / cap) * cap


def fake_nvfp4_quant_ste(x: torch.Tensor) -> torch.Tensor:
    """Exact E2M1 + per-16 FP8-E4M3 block scale quantization with STE (aligned to flint-5080 CacheNvfp4)."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % 16 == 0, f"NVFP4 requires last dim divisible by 16, got {D}"
    xf = x.float().reshape(-1, D // 16, 16)
    peak = xf.abs().amax(dim=-1, keepdim=True)
    # Match flint-5080 attention.cu:95 -> __nv_fp8_e4m3((peak / 6.0) * 16.0), shift = 16.0
    raw_scale = (peak / 6.0) * 16.0
    scale_e4m3 = raw_scale.clamp(max=448.0).to(torch.float8_e4m3fn).float()
    nonzero = scale_e4m3 > 0
    inv = torch.where(nonzero, 16.0 / scale_e4m3.clamp(min=1e-12), torch.zeros_like(scale_e4m3))
    scaled = xf * inv
    # Nearest E2M1 levels: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    sign = torch.sign(scaled)
    mag = scaled.abs().clamp(max=6.0)
    # Piecewise nearest rounding to E2M1 grid
    q = torch.where(
        mag < 0.25, torch.zeros_like(mag),
        torch.where(
            mag < 0.75, torch.full_like(mag, 0.5),
            torch.where(
                mag < 1.25, torch.full_like(mag, 1.0),
                torch.where(
                    mag < 1.75, torch.full_like(mag, 1.5),
                    torch.where(
                        mag < 2.5, torch.full_like(mag, 2.0),
                        torch.where(
                            mag < 3.5, torch.full_like(mag, 3.0),
                            torch.where(mag < 5.0, torch.full_like(mag, 4.0), torch.full_like(mag, 6.0)),
                        ),
                    ),
                ),
            ),
        ),
    )
    deq = (sign * q) * (scale_e4m3 * 0.0625)
    deq = torch.where(nonzero, deq, torch.zeros_like(deq)).reshape(orig_shape).to(orig_dtype)
    # Straight-Through Estimator
    return x + (deq - x).detach()


def static_sconv(
    x: torch.Tensor,              # [B, L, C]
    weight: torch.Tensor,         # [C, k=4] FP32 (weight[:, -1] is current token lag=0)
    seq_idx: torch.Tensor | None = None,  # [B, L] int32
    conv_state: torch.Tensor | None = None,  # [B, k-1, C] FP32 for decode step
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal static short conv with true seq_idx document isolation."""
    B, L, C = x.shape
    k = weight.shape[-1]
    assert k == 4
    xf = x.float()

    if conv_state is not None:
        # Incremental decode/prefill-continue path (single document)
        ctx = torch.cat([conv_state.float(), xf], dim=1)  # [B, k-1+L, C]
        new_state = ctx[:, -(k - 1) :, :].detach()
        # weight[:, 3] -> lag 0, weight[:, 2] -> lag 1, weight[:, 1] -> lag 2, weight[:, 0] -> lag 3
        y = (
            ctx[:, 3 : 3 + L] * weight[:, 3]
            + ctx[:, 2 : 2 + L] * weight[:, 2]
            + ctx[:, 1 : 1 + L] * weight[:, 1]
            + ctx[:, 0 : L] * weight[:, 0]
        )
    else:
        new_state = F.pad(xf, (0, 0, k - 1, 0))[:, -(k - 1) :, :].detach()
        y = xf * weight[:, 3]
        for lag in (1, 2, 3):
            if L > lag:
                shifted = F.pad(xf[:, :-lag, :], (0, 0, lag, 0))
                if seq_idx is not None:
                    shifted_sid = F.pad(seq_idx[:, :-lag], (lag, 0), value=-1)
                    same_doc = (shifted_sid == seq_idx).unsqueeze(-1)
                    shifted = torch.where(same_doc, shifted, torch.zeros_like(shifted))
                y = y + shifted * weight[:, 3 - lag]

    out = ((y + xf) / math.sqrt(k + 1)).to(x.dtype)
    return out, new_state


def dynamic_sconv(
    x: torch.Tensor,              # [B, L, C] (C = H_kv * D = 1024)
    condition: torch.Tensor,      # [B, L, hidden_size]
    static_w: torch.Tensor,       # [k=4, C] FP32 (static_w[0] is current token lag=0!)
    weight_proj: torch.Tensor,    # [H_kv * k, hidden_size] BF16
    num_kv_heads: int,
    seq_idx: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal dynamic short conv (note: static_w[0] is lag=0, opposite of static_sconv!)."""
    B, L, C = x.shape
    k = static_w.shape[0]
    assert k == 4
    hd = C // num_kv_heads
    xf = x.float()

    delta = F.linear(condition, weight_proj).float().view(B, L, num_kv_heads, 1, k)
    # static_w: [k, C] -> [1, 1, H_kv, hd, k]
    w_all = static_w.T.view(1, 1, num_kv_heads, hd, k) + delta

    if conv_state is not None:
        ctx = torch.cat([conv_state.float(), xf], dim=1)  # [B, 3+L, C]
        new_state = ctx[:, -(k - 1) :, :].detach()
        y = torch.zeros(B, L, num_kv_heads, hd, dtype=torch.float32, device=x.device)
        for lag in range(k):
            t_slice = ctx[:, (k - 1 - lag) : (k - 1 - lag + L)].view(B, L, num_kv_heads, hd)
            y = y + t_slice * w_all[..., lag]
    else:
        new_state = F.pad(xf, (0, 0, k - 1, 0))[:, -(k - 1) :, :].detach()
        y = xf.view(B, L, num_kv_heads, hd) * w_all[..., 0]
        for lag in (1, 2, 3):
            if L > lag:
                shifted = F.pad(xf[:, :-lag, :], (0, 0, lag, 0))
                if seq_idx is not None:
                    shifted_sid = F.pad(seq_idx[:, :-lag], (lag, 0), value=-1)
                    same_doc = (shifted_sid == seq_idx).unsqueeze(-1)
                    shifted = torch.where(same_doc, shifted, torch.zeros_like(shifted))
                y = y + shifted.view(B, L, num_kv_heads, hd) * w_all[..., lag]

    out = ((y.reshape(B, L, C) + xf) / math.sqrt(2 * k + 1)).to(x.dtype)
    return out, new_state


def block_attn_residual(
    blocks: list[torch.Tensor],   # list of [B, L, H]
    partial: torch.Tensor,        # [B, L, H]
    query: torch.Tensor,          # [H] or [Q, H] FP32
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact Block Attention Residual aggregation in FP32. Returns [B, L, Q, H] (FP32)."""
    stacked = torch.stack([*blocks, partial], dim=-2).float()  # [B, L, S, H]
    normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    q = query.float().view(-1, partial.shape[-1])  # [Q, H]
    # scores: [B, L, Q, S]
    scores = torch.einsum("qh,blsh->blqs", q, normed) * (partial.shape[-1] ** -0.5)
    weights = F.softmax(scores, dim=-1)
    return torch.einsum("blqs,blsh->blqh", weights, normed)


def apply_message_gate(
    x: torch.Tensor,        # [B, L, H] FP32 or BF16
    message: torch.Tensor,  # [B, L, H] FP32
    ctrl: dict[str, torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact Inkling2LoopMessageGate in FP32."""
    xf = x.float()
    mf = message.float()
    xn = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + eps)
    cat = torch.cat([xn, mn], dim=-1).to(ctrl["down"].dtype)
    z = F.linear(cat, ctrl["down"]).float()
    forget = torch.tanh(F.linear(z, ctrl["forget"].float()))
    gain = torch.tanh(F.linear(z, ctrl["gain"].float()))
    return (1.0 - forget) * xf + gain * mf


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    gf = gate.float()
    uf = up.float()
    return (softcap(gf, gate_cap) * torch.sigmoid(gf) * softcap(uf, up_cap)).to(gate.dtype)


def moe_forward_eager(
    x: torch.Tensor,            # [B, L, H] BF16
    router_w: torch.Tensor,     # [E, H] FP32
    router_bias: torch.Tensor,  # [E] FP32
    w13: torch.Tensor,          # [E, 2*I, H] BF16 (concatenated [gate, up])
    w2: torch.Tensor,           # [E, H, I] BF16
    top_k: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Exact reference MoE forward (loop over active experts, FP32 accumulation)."""
    B, L, H = x.shape
    x_flat = x.reshape(-1, H)
    logits = F.linear(x_flat.float(), router_w.float())
    scores = torch.sigmoid(logits)
    _, ids = torch.topk(scores + router_bias.float(), k=top_k, dim=-1, sorted=False)
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * route_scale

    out = torch.zeros_like(x_flat, dtype=torch.float32)
    E = w13.shape[0]
    flat_ids = ids.reshape(-1)
    flat_tok = torch.arange(x_flat.shape[0], device=x.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_w = weights.reshape(-1)

    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_ids, minlength=E).tolist()

    offset = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tok_idx = sorted_tok[offset : offset + cnt]
        ew = sorted_w[offset : offset + cnt]
        gu = F.linear(x_flat[tok_idx], w13[e])
        g, u = gu.chunk(2, dim=-1)
        act = softcapped_swiglu(g, u, gate_cap, up_cap)
        y = F.linear(act, w2[e])
        out.index_add_(0, tok_idx, y.float() * ew[:, None])
        offset += cnt

    return out.reshape(B, L, H).to(x.dtype)


def moe_forward_grouped_mm(
    x: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: torch.Tensor,
    w13_t: torch.Tensor,        # [E, H, 2*I] BF16 (pre-transposed contiguous for _grouped_mm)
    w2_t: torch.Tensor,         # [E, I, H] BF16
    top_k: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Fast torch._grouped_mm MoE forward (FP32 weighted accumulation)."""
    B, L, H = x.shape
    N = B * L
    x_flat = x.reshape(N, H)
    logits = F.linear(x_flat.float(), router_w.float())
    scores = torch.sigmoid(logits)
    _, ids = torch.topk(scores + router_bias.float(), k=top_k, dim=-1, sorted=False)
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * route_scale

    E = w13_t.shape[0]
    flat_ids = ids.reshape(-1)
    flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_w = weights.reshape(-1)

    order = torch.argsort(flat_ids)
    sorted_ids = flat_ids[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]

    counts = torch.bincount(sorted_ids, minlength=E).to(torch.int32)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x_perm = x_flat[sorted_tok]  # [N*top_k, H] BF16
    gu = torch._grouped_mm(x_perm, w13_t, offs=offs, out_dtype=torch.bfloat16)
    g, u = gu.chunk(2, dim=-1)
    act = softcapped_swiglu(g, u, gate_cap, up_cap)
    y_perm = torch._grouped_mm(act, w2_t, offs=offs, out_dtype=torch.bfloat16)

    out = torch.zeros((N, H), dtype=torch.float32, device=x.device)
    out.index_add_(0, sorted_tok, y_perm.float() * sorted_w[:, None])
    return out.reshape(B, L, H).to(x.dtype)


class NoPEMLA(nn.Module):
    """Per-KV-Head balanced NoPE-MLA bottleneck for Inkling Full Attention layers.

    Folding alpha_g and 1/alpha_g directly into W_down and W_up_K ensures zero extra scale
    factors at inference.
    """

    def __init__(self, kv_dim: int = 1024, rank: int = 512, has_down: bool = True):
        super().__init__()
        self.kv_dim = kv_dim
        self.rank = rank
        self.has_down = has_down
        if has_down:
            self.w_down = nn.Parameter(torch.empty(2 * kv_dim, rank, dtype=torch.bfloat16))
        else:
            self.w_down = None
        self.w_up_k = nn.Parameter(torch.empty(rank, kv_dim, dtype=torch.bfloat16))
        self.w_up_v = nn.Parameter(torch.empty(rank, kv_dim, dtype=torch.bfloat16))

    def compress(self, k_raw: torch.Tensor, v_raw: torch.Tensor) -> torch.Tensor:
        # k_raw, v_raw: [B, H_kv, L, D] -> [B, L, 2*kv_dim] -> [B, L, r]
        B, H_kv, L, D = k_raw.shape
        k_flat = k_raw.transpose(1, 2).reshape(B, L, H_kv * D)
        v_flat = v_raw.transpose(1, 2).reshape(B, L, H_kv * D)
        u = torch.cat([k_flat, v_flat], dim=-1)
        return torch.matmul(u, self.w_down)

    def expand(self, c: torch.Tensor, num_kv_heads: int = 8, head_dim: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = c.shape
        k_hat = torch.matmul(c, self.w_up_k).view(B, L, num_kv_heads, head_dim).transpose(1, 2)
        v_hat = torch.matmul(c, self.w_up_v).view(B, L, num_kv_heads, head_dim).transpose(1, 2)
        return k_hat, v_hat


class BlockAttnResCEDBridge(nn.Module):
    """Visit 47 BlockAttnRes-CED Bridge (for optional 1-pass / bridge modes).

    Aggregates [embed, out_5, out_11_p1, out_17_p1] via 2-query FP32 BlockAttentionResidual
    initialized from L23 attn_res.attn_queries.22[1:3], inherits L23 k/v_input_norm, and
    projects 4608d -> r via Ridge-initialized linear + Zero-Init SwiGLU residual (+ optional k=4 conv).
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        init_kv_queries: torch.Tensor,   # [2, H] FP32 from attn_res.attn_queries.22[1:3]
        init_k_norm: torch.Tensor,       # [H] BF16 from layers.23.k_input_norm
        init_v_norm: torch.Tensor,       # [H] BF16 from layers.23.v_input_norm
        use_block_attn_res: bool = True,
        swiglu_dim: int = 768,
        use_conv4: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.use_block_attn_res = use_block_attn_res
        self.use_conv4 = use_conv4
        self.eps = eps

        self.kv_queries = nn.Parameter(init_kv_queries.clone().float())  # [2, H] FP32
        self.k_norm = nn.Parameter(init_k_norm.clone().to(torch.bfloat16))
        self.v_norm = nn.Parameter(init_v_norm.clone().to(torch.bfloat16))

        in_dim = 2 * hidden_size if use_block_attn_res else hidden_size
        self.w_bridge = nn.Parameter(torch.zeros(in_dim, rank, dtype=torch.bfloat16))
        self.swiglu_gate = nn.Linear(in_dim, swiglu_dim, bias=False, dtype=torch.bfloat16)
        self.swiglu_up = nn.Linear(in_dim, swiglu_dim, bias=False, dtype=torch.bfloat16)
        self.swiglu_down = nn.Linear(swiglu_dim, rank, bias=False, dtype=torch.bfloat16)
        nn.init.zeros_(self.swiglu_down.weight)

        if use_conv4:
            self.conv_w = nn.Parameter(torch.zeros(rank, 4, dtype=torch.float32))
        else:
            self.conv_w = None

    def extract_features(
        self,
        embed: torch.Tensor,
        out_5: torch.Tensor,
        out_11_p1: torch.Tensor,
        out_17_p1: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_block_attn_res:
            agg = block_attn_residual([embed, out_5, out_11_p1], out_17_p1, self.kv_queries, self.eps)
            hk = rms_norm(agg[:, :, 0, :], self.k_norm, self.eps).to(torch.bfloat16)
            hv = rms_norm(agg[:, :, 1, :], self.v_norm, self.eps).to(torch.bfloat16)
            return torch.cat([hk, hv], dim=-1)  # [B, L, 4608]
        else:
            # Ablation baseline: only out_17_p1 (V1 buggy design for comparison)
            return rms_norm(out_17_p1, self.k_norm, self.eps).to(torch.bfloat16)

    def forward(
        self,
        embed: torch.Tensor,
        out_5: torch.Tensor,
        out_11_p1: torch.Tensor,
        out_17_p1: torch.Tensor,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self.extract_features(embed, out_5, out_11_p1, out_17_p1)
        c = torch.matmul(feat, self.w_bridge)
        res = self.swiglu_down(F.silu(self.swiglu_gate(feat)) * self.swiglu_up(feat))
        c = c + res
        if self.use_conv4 and self.conv_w is not None:
            # Residual depthwise causal conv (zero-init => identity at step 0)
            cf = c.float()
            y = cf * self.conv_w[:, 3]
            L = cf.shape[1]
            for lag in (1, 2, 3):
                if L > lag:
                    shifted = F.pad(cf[:, :-lag, :], (0, 0, lag, 0))
                    if seq_idx is not None:
                        shifted_sid = F.pad(seq_idx[:, :-lag], (lag, 0), value=-1)
                        shifted = torch.where((shifted_sid == seq_idx).unsqueeze(-1), shifted, torch.zeros_like(shifted))
                    y = y + shifted * self.conv_w[:, 3 - lag]
            c = (cf + y).to(c.dtype)
        return c


@dataclass
class RunMode:
    attn_backend: str = "triton"          # "triton" or "eager"
    moe_backend: str = "grouped_mm"       # "grouped_mm" or "eager"
    first_full: bool = False              # Visits 23/29/35/41 read Pass-1 KV (Visits 11/17)
    w_replay: int | None = None           # If set (< L), skip Decoder on [0, L - w_replay)
    mla_modules: dict[int, NoPEMLA] = field(default_factory=dict)  # keys in {5, 11, 17, 47}
    ced_bridge: BlockAttnResCEDBridge | None = None
    fake_nvfp4_kv: bool = False           # Apply NVFP4 quant noise to Full KV / Latents
    capture_full_kv_visits: set[int] = field(default_factory=set)  # Capture raw (K, V) & bridge inputs
    capture_lse_visits: set[int] = field(default_factory=set)      # Capture attention LSE & Q/K for indexer
    capture_steps: bool = False           # Capture per-visit hidden states (for exact alignment)


class Inkling2Engine:
    """Stateless-friendly runner over loaded GPU weights dict, supporting both Base and CED+MLA modes."""

    TAPS = (5, 23, 41, 48)

    def __init__(self, cfg: Inkling2Config, weights: dict[str, Any], prepare_grouped_mm: bool = True):
        self.cfg = cfg
        self.w = weights
        self.device = weights["embed"].device
        if prepare_grouped_mm:
            for ld in self.w["layers"]:
                if "w13_t" not in ld:
                    ld["w13_t"] = ld["w13"].transpose(1, 2).contiguous()
                    ld["w2_t"] = ld["w2"].transpose(1, 2).contiguous()

    def _run_attn_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_state: torch.Tensor,
        rel_proj: torch.Tensor,
        sinks: torch.Tensor,
        sliding_window: int | None,
        q_offset: int,
        seq_idx_q: torch.Tensor | None,
        seq_idx_kv: torch.Tensor | None,
        backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.cfg.head_dim ** -0.5
        if backend == "triton":
            return triton_inkling_attention_fwd(
                q, k, v, rel_state, rel_proj, sinks,
                sliding_window=sliding_window,
                q_offset=q_offset,
                seq_idx_q=seq_idx_q,
                seq_idx_kv=seq_idx_kv,
                scale=scale,
            )
        return eager_inkling_attention(
            q, k, v, rel_state, rel_proj, sinks,
            sliding_window=sliding_window,
            q_offset=q_offset,
            seq_idx_q=seq_idx_q,
            seq_idx_kv=seq_idx_kv,
            scale=scale,
        )

    def _run_moe(self, ld: dict[str, Any], x: torch.Tensor, backend: str) -> torch.Tensor:
        c = self.cfg
        if backend == "grouped_mm":
            return moe_forward_grouped_mm(
                x, ld["router_w"], ld["router_bias"], ld["w13_t"], ld["w2_t"],
                c.num_experts_per_tok, c.route_scale, c.mlp_gate_softcap, c.mlp_up_softcap,
            )
        return moe_forward_eager(
            x, ld["router_w"], ld["router_bias"], ld["w13"], ld["w2"],
            c.num_experts_per_tok, c.route_scale, c.mlp_gate_softcap, c.mlp_up_softcap,
        )

    def _run_layer(
        self,
        visit: int,
        layer_idx: int,
        x: torch.Tensor,                 # [B, L_cur, H]
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None,   # [B, L_cur, 4, H] FP32
        position_ids: torch.Tensor,      # [B, L_cur]
        seq_idx_cur: torch.Tensor | None,
        seq_idx_full: torch.Tensor | None,
        q_offset: int,
        mode: RunMode,
        shared_full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        captured: dict[str, Any],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        c = self.cfg
        ld = self.w["layers"][layer_idx]
        is_local = ld["is_local"]
        B, L_cur, H = x.shape

        # Determine if this Full visit reads precomputed shared KV instead of computing K/V
        read_shared_source: int | None = None
        if not is_local:
            if mode.first_full and visit in (23, 35):
                read_shared_source = 11
            elif mode.first_full and visit in (29, 41):
                read_shared_source = 17
            elif mode.ced_bridge is not None and visit == 47:
                read_shared_source = 47

        # 1. Block Attention Residual for attention input(s)
        if layer_idx > 0:
            attn_q = self.w["attn_res_attn_queries"][layer_idx - 1]
            agg = block_attn_residual(blocks, x, attn_q, c.rms_norm_eps)  # [B, L, nq, H]
            if is_local:
                in_q = in_k = in_v = agg[:, :, 0, :]
            else:
                in_q, in_k, in_v = agg[:, :, 0, :], agg[:, :, 1, :], agg[:, :, 2, :]
        else:
            in_q = in_k = in_v = x

        # 2. Cross-pass Message Gates + Input RMSNorms
        if messages is not None:
            in_q = apply_message_gate(in_q, messages[:, :, 0, :], ld["controllers"]["attn"], c.rms_norm_eps)
            if read_shared_source is None:
                in_k = apply_message_gate(in_k, messages[:, :, 1, :], ld["controllers"]["k"], c.rms_norm_eps)
                in_v = apply_message_gate(in_v, messages[:, :, 2, :], ld["controllers"]["v"], c.rms_norm_eps)

        if is_local:
            qx = rms_norm(in_q, ld["attn_norm"], c.rms_norm_eps).to(x.dtype)
            if messages is not None:
                kx = rms_norm(in_k, ld["attn_norm"], c.rms_norm_eps).to(x.dtype)
                vx = rms_norm(in_v, ld["attn_norm"], c.rms_norm_eps).to(x.dtype)
            else:
                kx = vx = qx
        else:
            qx = rms_norm(in_q, ld["q_input_norm"], c.rms_norm_eps).to(x.dtype)
            if read_shared_source is None:
                kx = rms_norm(in_k, ld["k_input_norm"], c.rms_norm_eps).to(x.dtype)
                vx = rms_norm(in_v, ld["v_input_norm"], c.rms_norm_eps).to(x.dtype)

        # 3. Query, Relative Bias State & Attention Sinks
        heads = c.swa_num_attention_heads if is_local else c.num_attention_heads
        kv_heads = c.swa_num_key_value_heads if is_local else c.num_key_value_heads
        hd = c.swa_head_dim if is_local else c.head_dim

        q = F.linear(qx, ld["wq"]).view(B, L_cur, heads, hd)
        q = l2_clip(q, c.qk_l2_clip_threshold, ld["q_clip_scale"])
        if not is_local:
            q = log_scale(q, position_ids, c.log_scaling_n_floor, c.log_scaling_alpha)
        q = q.transpose(1, 2)  # [B, H_q, L_cur, D]

        rel_state = F.linear(qx, ld["wr"]).view(B, L_cur, heads, c.d_rel)
        rel_state = l2_clip(rel_state, c.rel_l2_clip_threshold, ld["rel_clip_scale"])
        if not is_local:
            rel_state = log_scale(rel_state, position_ids, c.log_scaling_n_floor, c.log_scaling_alpha)
        rel_state = rel_state.transpose(1, 2)  # [B, H_q, L_cur, 16]

        sinks = F.linear(qx, ld["sink_proj"]).transpose(1, 2)  # [B, H_q, L_cur]

        # 4. Keys & Values (compute or read shared Full KV)
        if read_shared_source is not None:
            k, v = shared_full_kv[read_shared_source]
            cur_q_offset = q_offset
            cur_seq_kv = seq_idx_full
        else:
            k_proj = F.linear(kx, ld["wk"])
            v_proj = F.linear(vx, ld["wv"])
            if is_local:
                k_proj, _ = static_sconv(k_proj, ld["k_sconv_w"], seq_idx=seq_idx_cur)
                v_proj, _ = static_sconv(v_proj, ld["v_sconv_w"], seq_idx=seq_idx_cur)
            else:
                k_proj, _ = dynamic_sconv(k_proj, kx, ld["k_sconv_static"], ld["k_sconv_proj"], kv_heads, seq_idx=seq_idx_cur)
                v_proj, _ = dynamic_sconv(v_proj, vx, ld["v_sconv_static"], ld["v_sconv_proj"], kv_heads, seq_idx=seq_idx_cur)

            k = l2_clip(k_proj.view(B, L_cur, kv_heads, hd), c.qk_l2_clip_threshold).transpose(1, 2)
            v = rms_norm(v_proj.view(B, L_cur, kv_heads, hd), None, c.rms_norm_eps).transpose(1, 2)

            if not is_local:
                if visit in mode.capture_full_kv_visits:
                    captured.setdefault("full_kv_raw", {})[visit] = (k.detach().cpu(), v.detach().cpu())

                # Apply optional NoPE-MLA bottleneck & Fake NVFP4 quant
                if visit in mode.mla_modules:
                    mla = mode.mla_modules[visit]
                    c_lat = mla.compress(k, v)
                    if mode.fake_nvfp4_kv:
                        c_lat = fake_nvfp4_quant_ste(c_lat)
                    if visit in mode.capture_lse_visits:
                        captured.setdefault("latents", {})[visit] = c_lat.detach()
                    k, v = mla.expand(c_lat, kv_heads, hd)
                elif mode.fake_nvfp4_kv:
                    k = fake_nvfp4_quant_ste(k)
                    v = fake_nvfp4_quant_ste(v)

                # Store Pass-1 Full KV for Pass-2/3 sharing
                if mode.first_full and visit in (11, 17):
                    shared_full_kv[visit] = (k, v)

            cur_q_offset = 0
            cur_seq_kv = seq_idx_cur

        # 5. Attention Core
        attn_out, lse = self._run_attn_kernel(
            q, k, v, rel_state, ld["rel_proj"], sinks,
            sliding_window=c.sliding_window_size if is_local else None,
            q_offset=cur_q_offset,
            seq_idx_q=seq_idx_cur,
            seq_idx_kv=cur_seq_kv,
            backend=mode.attn_backend,
        )
        if visit in mode.capture_lse_visits:
            captured.setdefault("lse_data", {})[visit] = {
                "q": q.detach(),
                "k": k.detach(),
                "lse": lse.detach(),
                "qx": qx.detach(),
                "q_offset": cur_q_offset,
            }

        attn_out = attn_out.transpose(1, 2).reshape(B, L_cur, heads * hd)
        gate = torch.sigmoid(F.linear(qx, ld["gate_attn"]).float())
        attn_out = F.linear((attn_out.float() * gate).to(attn_out.dtype), ld["wo"])

        # 6. Attention SConv + Block Residual Update
        partial, _ = static_sconv(attn_out, ld["attn_sconv_w"], seq_idx=seq_idx_cur)
        partial_f = partial.float()
        if layer_idx % c.n_layers_per_attn_res_block == 0:
            blocks = [*blocks, x]
        else:
            partial_f = x.float() + partial_f

        # 7. MLP Block Residual + Message Gate + MoE + MLP SConv
        mlp_q = self.w["attn_res_mlp_queries"][layer_idx]
        mlp_in = block_attn_residual(blocks, partial_f, mlp_q, c.rms_norm_eps)[:, :, 0, :]
        if messages is not None:
            mlp_in = apply_message_gate(mlp_in, messages[:, :, 3, :], ld["controllers"]["mlp"], c.rms_norm_eps)
        mlp_in = rms_norm(mlp_in, ld["mlp_norm"], c.rms_norm_eps).to(x.dtype)
        moe_out = self._run_moe(ld, mlp_in, mode.moe_backend)
        moe_conv, _ = static_sconv(moe_out, ld["mlp_sconv_w"], seq_idx=seq_idx_cur)

        out = (partial_f + moe_conv.float()).to(x.dtype)
        return out, blocks

    def _compute_messages(self, loop_layer_idx: int, prev_blocks: list[torch.Tensor], prev_x: torch.Tensor) -> torch.Tensor:
        qs = torch.stack([
            self.w["cross_pass_q_queries"][loop_layer_idx],
            self.w["cross_pass_k_queries"][loop_layer_idx],
            self.w["cross_pass_v_queries"][loop_layer_idx],
            self.w["cross_pass_mlp_queries"][loop_layer_idx],
        ], dim=0)
        return block_attn_residual(prev_blocks, prev_x, qs, self.cfg.rms_norm_eps)  # [B, L, 4, H]

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,              # [B, L]
        mode: RunMode | None = None,
        position_ids: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
        return_logits: bool = True,
        logits_slice: slice | None = None,    # Optional slice along decoder output seq dim to save VRAM
    ) -> dict[str, Any]:
        if mode is None:
            mode = RunMode()
        c = self.cfg
        B, L = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(L, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, L)

        x = rms_norm(F.embedding(input_ids, self.w["embed"]), self.w["embed_norm"], c.rms_norm_eps)
        embed_out = x
        blocks: list[torch.Tensor] = []
        shared_full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        captured: dict[str, Any] = {"taps": {}}
        if mode.capture_steps:
            captured["steps"] = {}

        visit = 0

        # ---- Encoder Phase 1: Prelude (Layers 0..5, Visits 0..5) ----
        for i in range(c.loop_core_start):
            if visit in self.TAPS:
                captured["taps"][visit] = x
            x, blocks = self._run_layer(
                visit, i, x, blocks, None, position_ids, seq_idx, seq_idx, 0, mode, shared_full_kv, captured
            )
            if mode.capture_steps:
                captured["steps"][visit] = x
            visit += 1

        entry_x, entry_blocks = x, list(blocks)  # entry_x = out_5, entry_blocks = [embed]

        # ---- Encoder Phase 2: Loop Pass 1 (Layers 6..17, Visits 6..17) ----
        for i in range(c.loop_core_start, c.loop_core_end):
            x, blocks = self._run_layer(
                visit, i, x, blocks, None, position_ids, seq_idx, seq_idx, 0, mode, shared_full_kv, captured
            )
            if mode.capture_steps:
                captured["steps"][visit] = x
            visit += 1

        # 4-Tensor CED Boundary: (embed, out_5, out_11_p1, out_17_p1)
        out_11_p1 = blocks[len(entry_blocks) + 1]  # blocks = [embed, out_5, out_11_p1]
        out_17_p1 = x
        if 47 in mode.capture_full_kv_visits:
            captured["bridge_inputs"] = (
                embed_out.detach().cpu(),
                entry_x.detach().cpu(),
                out_11_p1.detach().cpu(),
                out_17_p1.detach().cpu(),
            )

        # Compute Visit-47 KV via CED Bridge on FULL length [0, L) before truncating to replay window
        if mode.ced_bridge is not None:
            c3 = mode.ced_bridge(embed_out, entry_x, out_11_p1, out_17_p1, seq_idx=seq_idx)
            if mode.fake_nvfp4_kv:
                c3 = fake_nvfp4_quant_ste(c3)
            if 47 in mode.capture_lse_visits:
                captured.setdefault("latents", {})[47] = c3.detach()
            mla47 = mode.mla_modules[47]
            shared_full_kv[47] = mla47.expand(c3, c.num_key_value_heads, c.head_dim)

        # ---- CED Truncation / Bounded Replay Boundary ----
        if mode.w_replay is not None and mode.w_replay < L:
            t_replay = L - mode.w_replay
            dec_pos_ids = position_ids[:, t_replay:]
            dec_seq_idx = seq_idx[:, t_replay:] if seq_idx is not None else None
            dec_entry_x = entry_x[:, t_replay:, :]
            dec_entry_blocks = [b[:, t_replay:, :] for b in entry_blocks]
            prev_blocks = [out_11_p1[:, t_replay:, :]]
            prev_x = out_17_p1[:, t_replay:, :]
            q_offset = t_replay
        else:
            t_replay = 0
            dec_pos_ids = position_ids
            dec_seq_idx = seq_idx
            dec_entry_x = entry_x
            dec_entry_blocks = entry_blocks
            prev_blocks = [out_11_p1]
            prev_x = out_17_p1
            q_offset = 0

        # ---- Decoder Phase 1: Loop Pass 2 & Pass 3 (Visits 18..41) ----
        for p in range(1, c.loop_num_passes):
            x = dec_entry_x
            blocks = list(dec_entry_blocks)
            for l_idx, i in enumerate(range(c.loop_core_start, c.loop_core_end)):
                if visit in self.TAPS:
                    captured["taps"][visit] = x
                messages = self._compute_messages(l_idx, prev_blocks, prev_x)
                x, blocks = self._run_layer(
                    visit, i, x, blocks, messages, dec_pos_ids, dec_seq_idx, seq_idx,
                    q_offset, mode, shared_full_kv, captured
                )
                if mode.capture_steps:
                    captured["steps"][visit] = x
                visit += 1
            prev_blocks = blocks[len(dec_entry_blocks) + 1 :]
            prev_x = x

        # ---- Decoder Phase 2: Epilogue (Layers 18..23, Visits 42..47) ----
        for i in range(c.loop_core_end, c.num_hidden_layers):
            if visit in self.TAPS:
                captured["taps"][visit] = x
            x, blocks = self._run_layer(
                visit, i, x, blocks, None, dec_pos_ids, dec_seq_idx, seq_idx,
                q_offset, mode, shared_full_kv, captured
            )
            if mode.capture_steps:
                captured["steps"][visit] = x
            visit += 1

        # ---- Final Output Residual + Norm + Softcapped Unembed ----
        final = block_attn_residual(blocks, x, self.w["attn_res_output_query"], c.rms_norm_eps)[:, :, 0, :]
        final = rms_norm(final, self.w["norm"], c.rms_norm_eps).to(x.dtype)
        captured["taps"][48] = final
        captured["final_hidden"] = final
        captured["t_replay"] = t_replay

        if return_logits:
            h_for_logits = final[:, logits_slice, :] if logits_slice is not None else final
            raw_logits = F.linear(h_for_logits, self.w["unembed"])
            captured["logits"] = softcap(raw_logits, c.final_logit_softcapping)

        return captured
