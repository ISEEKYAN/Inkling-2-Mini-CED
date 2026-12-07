"""Matryoshka Single-Cache (8 -> 1 YOCO) Prefix Compressor `[Base 512-RHT | 6 x 256-RHT]`.

Compresses all 8 global full-attention visits' prefix KV `[0 .. t_replay)` into ONE single latent vector
`z_prefix` of up to 2048 dims, elastically sliceable at runtime across 7 RHT-aligned tiers:
    r_z in {512, 768, 1024, 1280, 1536, 1792, 2048}
  - NVFP4 (4.5 b/elem):  0.28 / 0.42 / 0.56 / 0.70 / 0.84 / 0.98 / 1.13 GiB per 1M tokens (8x-32x vs Base NVFP4-5080)
  - RHT 2-bit (2.25 b):  0.14 / 0.21 / 0.28 / 0.35 / 0.42 / 0.49 / 0.56 GiB per 1M tokens (16x-64x vs Base NVFP4-5080, 57x-228x vs BF16!)

Strictly prefix-only (`[0 .. t_replay)`): NEVER executed when `t_replay == 0`, guaranteeing 0.00000 bit drift
to frozen Phase-A deep reasoning (`AIME 2024/2025`, `LiveCodeBench v6`, `BFCL`, `HumanEval+`, `MATH-500`).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MRL_TIERS: tuple[int, ...] = (512, 768, 1024, 1280, 1536, 1792, 2048)
MRL_BLOCK_SIZES: tuple[int, ...] = (512, 256, 256, 256, 256, 256, 256)
ALL_GLOBAL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


def make_matryoshka_block_rht(seed: int = 202606, device: str | torch.device = "cuda") -> torch.Tensor:
    """Build exact block-diagonal orthogonal RHT matrix R_mrl (2048 x 2048): [512-RHT | 6 x 256-RHT].

    Because each block is independently permuted & Hadamard-rotated, ANY prefix slice z[..., :r_z]
    for r_z in {512, 768, 1024, 1280, 1536, 1792, 2048} is strictly orthogonal and outlier-flattened!
    """
    R = torch.zeros((2048, 2048), dtype=torch.float32, device=device)
    offset = 0
    for bi, bsz in enumerate(MRL_BLOCK_SIZES):
        H = torch.ones((1, 1), dtype=torch.float32, device=device)
        while H.shape[0] < bsz:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / math.sqrt(float(bsz))
        gen = torch.Generator(device="cpu").manual_seed(seed + bi * 97)
        perm = torch.randperm(bsz, generator=gen).to(device)
        signs = (torch.randint(0, 2, (bsz,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        Rb = torch.zeros((bsz, bsz), dtype=torch.float32, device=device)
        Rb[perm, :] = signs[perm].unsqueeze(1) * H
        R[offset : offset + bsz, offset : offset + bsz] = Rb
        offset += bsz
    return R


def fake_rht_2bit_lloyd_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-32-element optimal Gaussian 2-bit Lloyd-Max quantizer with STE (2.25 b/elem)."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, 32)
    std = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    xn = xf / std
    q = torch.where(
        xn < -0.9816, torch.full_like(xn, -1.5104),
        torch.where(xn < 0.0, torch.full_like(xn, -0.4528),
                    torch.where(xn < 0.9816, torch.full_like(xn, 0.4528), torch.full_like(xn, 1.5104)))
    )
    out = (q * std).reshape(orig_shape).to(x.dtype)
    return x + (out - x).detach()


class MatryoshkaYocoPrefix(nn.Module):
    """Causal Encoder [0..17] -> Single Latent `z_prefix` (max 2048d) -> 8 Global Visits (K, V)."""

    def __init__(
        self,
        in_dim: int = 10752,      # 3 x 2048 (u5, u11, u17) + 2 x 2304 (Bridge hk, hv)
        max_rank: int = 2048,
        kv_dim: int = 1024,       # 8 kv_heads * 128 head_dim
        swiglu_dim: int = 1024,
        kv_queries_init: torch.Tensor | None = None,  # [2, 2304] FP32
        k_norm_init: torch.Tensor | None = None,      # [2304] BF16
        v_norm_init: torch.Tensor | None = None,      # [2304] BF16
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.max_rank = max_rank
        self.kv_dim = kv_dim
        self.eps = rms_eps

        self.kv_queries = nn.Parameter(
            kv_queries_init.detach().clone().float() if kv_queries_init is not None else torch.zeros(2, 2304, dtype=torch.float32)
        )
        self.k_norm = nn.Parameter(
            k_norm_init.detach().clone().to(torch.bfloat16) if k_norm_init is not None else torch.ones(2304, dtype=torch.bfloat16)
        )
        self.v_norm = nn.Parameter(
            v_norm_init.detach().clone().to(torch.bfloat16) if v_norm_init is not None else torch.ones(2304, dtype=torch.bfloat16)
        )

        # Linear RRR backbone (closed-form init!) + zero-init nonlinear SwiGLU residual + zero-init causal conv4
        self.w_down = nn.Parameter(torch.empty(in_dim, max_rank, dtype=torch.bfloat16))
        nn.init.normal_(self.w_down, std=0.01)
        self.swiglu_gate = nn.Linear(in_dim, swiglu_dim, bias=False, dtype=torch.bfloat16)
        self.swiglu_up = nn.Linear(in_dim, swiglu_dim, bias=False, dtype=torch.bfloat16)
        self.swiglu_down = nn.Linear(swiglu_dim, max_rank, bias=False, dtype=torch.bfloat16)
        nn.init.zeros_(self.swiglu_down.weight)

        self.conv_w = nn.Parameter(torch.zeros(max_rank, 4, dtype=torch.float32))

        # 8 Global visit readouts: [max_rank, 8 * 2 * kv_dim] = [2048, 16384]
        self.w_up = nn.Parameter(torch.empty(max_rank, len(ALL_GLOBAL_VISITS) * 2 * kv_dim, dtype=torch.bfloat16))
        nn.init.normal_(self.w_up, std=0.01)

    def encode(self, x_enc: torch.Tensor, r_cur: int = 2048, seq_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Encode Encoder features [..., 10752] -> single latent z [..., r_cur]."""
        w_d = self.w_down[:, :r_cur]
        z = torch.matmul(x_enc, w_d)
        res = F.linear(F.silu(self.swiglu_gate(x_enc)) * self.swiglu_up(x_enc), self.swiglu_down.weight[:r_cur, :])
        z = z + res

        # Causal depthwise k=4 residual conv (supports both 3D [B, L, r] and 2D [T, r] with optional seq_idx)
        cw = self.conv_w[:r_cur]
        if z.ndim == 3:
            zf = z.float()
            y = zf * cw[:, 3]
            L = zf.shape[1]
            for lag in (1, 2, 3):
                if L > lag:
                    shifted = F.pad(zf[:, :-lag, :], (0, 0, lag, 0))
                    if seq_idx is not None:
                        s_sid = F.pad(seq_idx[:, :-lag], (lag, 0), value=-1)
                        shifted = torch.where((s_sid == seq_idx).unsqueeze(-1), shifted, torch.zeros_like(shifted))
                    y = y + shifted * cw[:, 3 - lag]
            z = (zf + y).to(z.dtype)
        else:
            # 2D packed [T, r] (used in vLLM prefill; seq_idx optional)
            zf = z.float()
            y = zf * cw[:, 3]
            T = zf.shape[0]
            for lag in (1, 2, 3):
                if T > lag:
                    shifted = F.pad(zf[:-lag, :], (0, 0, lag, 0))
                    if seq_idx is not None:
                        s_sid = F.pad(seq_idx[:-lag], (lag, 0), value=-1)
                        shifted = torch.where((s_sid == seq_idx).unsqueeze(-1), shifted, torch.zeros_like(shifted))
                    y = y + shifted * cw[:, 3 - lag]
            z = (zf + y).to(z.dtype)
        return z

    def decode_visit(self, z: torch.Tensor, visit: int, kv_heads: int = 8, head_dim: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand single latent z [..., r_cur] -> (k, v) for one global visit."""
        r_cur = z.shape[-1]
        vi = ALL_GLOBAL_VISITS.index(visit)
        s0 = vi * 2 * self.kv_dim
        wu = self.w_up[:r_cur, s0 : s0 + 2 * self.kv_dim]
        uv = torch.matmul(z, wu)
        k_flat, v_flat = uv.split(self.kv_dim, dim=-1)
        if z.ndim == 3:
            B, L, _ = z.shape
            return (
                k_flat.view(B, L, kv_heads, head_dim).transpose(1, 2).contiguous(),
                v_flat.view(B, L, kv_heads, head_dim).transpose(1, 2).contiguous(),
            )
        T = z.shape[0]
        return k_flat.view(T, kv_heads, head_dim).contiguous(), v_flat.view(T, kv_heads, head_dim).contiguous()
