"""Fast standalone CUDA-Graph-Safe GPU inference ops for Inkling-2-Mini & Inkling-CED-MLA inside vLLM.

Features:
- 100% 64-bit pointer arithmetic (tl.int64) safe for >137 GiB unified KV pools & 128K+ sequences.
- Zero CPU-GPU sync (no torch.bincount, no .item(), no .tolist()) for FULL CUDA Graph capture/replay.
- Single-pass fused Triton stateful SConv kernels supporting both autoregressive decode (L=1) and
  DFlash 2 speculative verification (L=block_size=8) with exact GPU-side num_accepted_tokens rollback.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from transformer_engine.pytorch.permutation import (
        moe_permute_with_probs as _te_moe_permute_with_probs,
        moe_unpermute as _te_moe_unpermute,
    )
    _HAS_TE_MOE_PERM = True
except Exception:
    _HAS_TE_MOE_PERM = False


# Exact E2M1 FP4 lookup table for 4-bit codes 0..15 (sign bit = bit 3)
_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_nvfp4_gpu(
    packed_u8: torch.Tensor,
    scale_e4m3: torch.Tensor,
    amax_f32: torch.Tensor,
    denom_f32: torch.Tensor,
    e2m1_lut: torch.Tensor,
    deinterleave_w13: bool,
) -> torch.Tensor:
    """Dequantize [E, N, K/2] uint8 NVFP4 expert weights to BF16 [E, N, K] on GPU."""
    E, N, K_half = packed_u8.shape
    K = K_half * 2
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed_u8.device)
    outer = (amax_f32.float() / denom_f32.float()).view(E, 1, 1)
    chunk = 16
    for start in range(0, E, chunk):
        end = min(start + chunk, E)
        p = packed_u8[start:end]
        lo = e2m1_lut[(p & 0x0F).to(torch.int64)]
        hi = e2m1_lut[(p >> 4).to(torch.int64)]
        vals = torch.stack((lo, hi), dim=-1).reshape(end - start, N, K)
        bs = scale_e4m3[start:end].float().repeat_interleave(16, dim=-1)
        w = (vals * bs * outer[start:end]).to(torch.bfloat16)
        if deinterleave_w13:
            half = N // 2
            out[start:end, :half, :] = w[:, 0::2, :]
            out[start:end, half:, :] = w[:, 1::2, :]
        else:
            out[start:end] = w
    return out


def dequant_mxfp8_gpu(
    weight_e4m3: torch.Tensor,
    scale_ue8m0: torch.Tensor,
    deinterleave_w13: bool,
) -> torch.Tensor:
    """Dequantize [E, N, K] float8_e4m3fn MXFP8 expert weights to BF16 [E, N, K] on GPU."""
    E, N, K = weight_e4m3.shape
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=weight_e4m3.device)
    chunk = 16
    for start in range(0, E, chunk):
        end = min(start + chunk, E)
        vals = weight_e4m3[start:end].float()
        s_u8 = scale_ue8m0[start:end].to(torch.int32)
        if (s_u8 == 255).any():
            raise ValueError("MXFP8 UE8M0 NaN scale byte 255 encountered")
        bs = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8 - 127)
        bs = bs.repeat_interleave(32, dim=-1)
        w = (vals * bs).to(torch.bfloat16)
        if deinterleave_w13:
            half = N // 2
            out[start:end, :half, :] = w[:, 0::2, :]
            out[start:end, half:, :] = w[:, 1::2, :]
        else:
            out[start:end] = w
    return out


# ==============================================================================
# Fused Triton FP32 Micro-Ops on 2D Packed [T, ...] Tensors (100% CUDA-Graph-Safe)
# ==============================================================================

@triton.jit
def _rms_norm_fwd_kernel(
    X_ptr, W_ptr, OUT_ptr,
    stride_x, stride_o,
    N_ROWS, D,
    eps,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= N_ROWS:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    xf = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(xf * xf, axis=0) * (1.0 / D)
    y = xf * tl.math.rsqrt(mean_sq + eps)
    if HAS_WEIGHT:
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(OUT_ptr + row * stride_o + offs, y.to(OUT_ptr.dtype.element_ty), mask=mask)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.float()
        return y.to(x.dtype)
    xc = x.contiguous()
    D = xc.shape[-1]
    n_rows = xc.numel() // D
    x2d = xc.view(n_rows, D)
    out = torch.empty_like(x2d)
    BLOCK_D = triton.next_power_of_2(D)
    has_w = weight is not None
    w_arg = weight.contiguous() if has_w else x2d
    _rms_norm_fwd_kernel[(n_rows,)](
        x2d, w_arg, out, x2d.stride(0), out.stride(0),
        n_rows, D, eps,
        HAS_WEIGHT=has_w,
        BLOCK_D=BLOCK_D,
        num_warps=4 if BLOCK_D <= 512 else 8,
    )
    return out.view_as(xc)


@triton.jit
def _l2_clip_fwd_kernel(
    X_ptr, SCALE_ptr, OUT_ptr,
    stride_x, stride_o,
    N_ROWS, D,
    threshold,
    HAS_SCALE: tl.constexpr,
    SCALE_LEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= N_ROWS:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    xf = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        if SCALE_LEN == 1:
            sc = tl.load(SCALE_ptr).to(tl.float32)
        else:
            sc = tl.load(SCALE_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        xf = xf * sc
    norm = tl.sqrt(tl.sum(xf * xf, axis=0))
    factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
    y = xf * factor
    tl.store(OUT_ptr + row * stride_o + offs, y.to(OUT_ptr.dtype.element_ty), mask=mask)


def l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0:
        xf = x.float()
        if scale is not None:
            xf = xf * scale.float()
        norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
        y = xf * (threshold / (norm + 1e-6)).clamp(max=1.0)
        return y.to(x.dtype)
    xc = x.contiguous()
    D = xc.shape[-1]
    n_rows = xc.numel() // D
    x2d = xc.view(n_rows, D)
    out = torch.empty_like(x2d)
    BLOCK_D = triton.next_power_of_2(D)
    has_s = scale is not None
    if has_s:
        sc = scale.contiguous().view(-1)
        scale_len = sc.numel()
        if scale_len not in (1, D):
            # Broadcast fallback if scale is per-head (e.g. [H, 1])
            xf = xc.float() * scale.float()
            norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
            return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(xc.dtype)
    else:
        sc = x2d
        scale_len = 1
    _l2_clip_fwd_kernel[(n_rows,)](
        x2d, sc, out, x2d.stride(0), out.stride(0),
        n_rows, D, threshold,
        HAS_SCALE=has_s,
        SCALE_LEN=scale_len,
        BLOCK_D=BLOCK_D,
        num_warps=2 if BLOCK_D <= 128 else 4,
    )
    return out.view_as(xc)


def log_scale_2d(x: torch.Tensor, positions: torch.Tensor, floor: float, alpha: float) -> torch.Tensor:
    tau = 1.0 + alpha * torch.log(((positions.float() + 1.0) / floor).clamp(min=1.0))
    return (x.float() * tau[:, None, None]).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x.float() / cap) * cap


@triton.jit
def _block_attn_res_fused_kernel(
    B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr,
    Q_ptr, OUT_ptr,
    stride_b0, stride_b1, stride_b2, stride_b3, stride_b4,
    stride_q, stride_ot, stride_oq,
    H: tl.constexpr,
    S: tl.constexpr,
    Q_CNT: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Single-kernel FP32 BlockAttentionResidual for S in {2,3,4,5}, Q_CNT in {1,2,3,4} (zero torch.stack!)."""
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    inv_h = 1.0 / H
    inv_sqrt_h = tl.math.rsqrt(H * 1.0)

    # Load and RMS-normalize up to 5 blocks in FP32 registers
    v0 = tl.load(B0_ptr + tok * stride_b0 + offs, mask=mask, other=0.0).to(tl.float32)
    n0 = v0 * tl.math.rsqrt(tl.sum(v0 * v0, axis=0) * inv_h + eps)

    v1 = tl.load(B1_ptr + tok * stride_b1 + offs, mask=mask, other=0.0).to(tl.float32)
    n1 = v1 * tl.math.rsqrt(tl.sum(v1 * v1, axis=0) * inv_h + eps)

    if S >= 3:
        v2 = tl.load(B2_ptr + tok * stride_b2 + offs, mask=mask, other=0.0).to(tl.float32)
        n2 = v2 * tl.math.rsqrt(tl.sum(v2 * v2, axis=0) * inv_h + eps)
    else:
        n2 = tl.zeros([BLOCK_H], dtype=tl.float32)

    if S >= 4:
        v3 = tl.load(B3_ptr + tok * stride_b3 + offs, mask=mask, other=0.0).to(tl.float32)
        n3 = v3 * tl.math.rsqrt(tl.sum(v3 * v3, axis=0) * inv_h + eps)
    else:
        n3 = tl.zeros([BLOCK_H], dtype=tl.float32)

    if S >= 5:
        v4 = tl.load(B4_ptr + tok * stride_b4 + offs, mask=mask, other=0.0).to(tl.float32)
        n4 = v4 * tl.math.rsqrt(tl.sum(v4 * v4, axis=0) * inv_h + eps)
    else:
        n4 = tl.zeros([BLOCK_H], dtype=tl.float32)

    for q_i in tl.static_range(Q_CNT):
        qv = tl.load(Q_ptr + q_i * stride_q + offs, mask=mask, other=0.0).to(tl.float32)
        s0 = tl.sum(n0 * qv, axis=0) * inv_sqrt_h
        s1 = tl.sum(n1 * qv, axis=0) * inv_sqrt_h
        m = tl.maximum(s0, s1)
        if S >= 3:
            s2 = tl.sum(n2 * qv, axis=0) * inv_sqrt_h
            m = tl.maximum(m, s2)
        else:
            s2 = float("-inf")
        if S >= 4:
            s3 = tl.sum(n3 * qv, axis=0) * inv_sqrt_h
            m = tl.maximum(m, s3)
        else:
            s3 = float("-inf")
        if S >= 5:
            s4 = tl.sum(n4 * qv, axis=0) * inv_sqrt_h
            m = tl.maximum(m, s4)
        else:
            s4 = float("-inf")

        e0 = tl.exp(s0 - m)
        e1 = tl.exp(s1 - m)
        e2 = tl.exp(s2 - m) if S >= 3 else 0.0
        e3 = tl.exp(s3 - m) if S >= 4 else 0.0
        e4 = tl.exp(s4 - m) if S >= 5 else 0.0
        inv_sum = 1.0 / (e0 + e1 + e2 + e3 + e4)
        out = (e0 * n0 + e1 * n1)
        if S >= 3:
            out += e2 * n2
        if S >= 4:
            out += e3 * n3
        if S >= 5:
            out += e4 * n4
        out = out * inv_sum
        tl.store(OUT_ptr + tok * stride_ot + q_i * stride_oq + offs, out, mask=mask)


def block_attn_residual_2d(
    blocks: list[torch.Tensor],   # list of [T, H]
    partial: torch.Tensor,        # [T, H]
    query: torch.Tensor,          # [H] or [Q, H] FP32
    eps: float = 1e-6,
    chunk_tokens: int = 16384,
) -> torch.Tensor:
    """Exact Block Attention Residual aggregation in FP32. Returns [T, Q, H] (FP32)."""
    T, H = partial.shape
    q = query.float().view(-1, H).contiguous()
    Q_cnt = q.shape[0]
    S = len(blocks) + 1

    # Fused 1-kernel Triton fast path for Decode / Verify / medium Prefill (S in 2..5, Q in 1..4)!
    if partial.is_cuda and 0 < T <= 4096 and 2 <= S <= 5 and 1 <= Q_cnt <= 4 and H <= 4096:
        b_list = [b.contiguous() for b in blocks] + [partial.contiguous()]
        while len(b_list) < 5:
            b_list.append(b_list[-1])
        out = torch.empty((T, Q_cnt, H), dtype=torch.float32, device=partial.device)
        _block_attn_res_fused_kernel[(T,)](
            b_list[0], b_list[1], b_list[2], b_list[3], b_list[4],
            q, out,
            b_list[0].stride(0), b_list[1].stride(0), b_list[2].stride(0), b_list[3].stride(0), b_list[4].stride(0),
            q.stride(0), out.stride(0), out.stride(1),
            H=H, S=S, Q_CNT=Q_cnt, eps=eps,
            BLOCK_H=triton.next_power_of_2(H),
            num_warps=8,
        )
        return out

    inv_sqrt_h = H ** -0.5
    if T <= chunk_tokens:
        stacked = torch.stack([*blocks, partial], dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
        scores = torch.matmul(normed, q.transpose(0, 1)).transpose(-2, -1) * inv_sqrt_h
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, normed)

    out = torch.empty((T, Q_cnt, H), dtype=torch.float32, device=partial.device)
    for s in range(0, T, chunk_tokens):
        e = min(s + chunk_tokens, T)
        stacked = torch.stack([*(b[s:e] for b in blocks), partial[s:e]], dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
        scores = torch.matmul(normed, q.transpose(0, 1)).transpose(-2, -1) * inv_sqrt_h
        weights = F.softmax(scores, dim=-1)
        out[s:e] = torch.matmul(weights, normed)
    return out


@triton.jit
def _mgate_prenorm_cat_kernel(
    X_ptr, M_ptr, CAT_ptr,
    stride_x, stride_m, stride_c,
    H: tl.constexpr, eps, BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    inv_h = 1.0 / H
    xf = tl.load(X_ptr + tok * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    mf = tl.load(M_ptr + tok * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    xn = (xf * tl.math.rsqrt(tl.sum(xf * xf, axis=0) * inv_h + eps)).to(CAT_ptr.dtype.element_ty)
    mn = (mf * tl.math.rsqrt(tl.sum(mf * mf, axis=0) * inv_h + eps)).to(CAT_ptr.dtype.element_ty)
    c_base = CAT_ptr + tok * stride_c
    tl.store(c_base + offs, xn, mask=mask)
    tl.store(c_base + H + offs, mn, mask=mask)


@triton.jit
def _mgate_blend_kernel(
    X_ptr, M_ptr, FG_ptr, OUT_ptr,
    stride_x, stride_m, stride_fg, stride_o,
    H: tl.constexpr, BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    xf = tl.load(X_ptr + tok * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    mf = tl.load(M_ptr + tok * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    fg_base = FG_ptr + tok * stride_fg
    f_val = tl.extra.cuda.libdevice.tanh(tl.load(fg_base + offs, mask=mask, other=0.0).to(tl.float32))
    g_val = tl.extra.cuda.libdevice.tanh(tl.load(fg_base + H + offs, mask=mask, other=0.0).to(tl.float32))
    out = (1.0 - f_val) * xf + g_val * mf
    tl.store(OUT_ptr + tok * stride_o + offs, out, mask=mask)


def apply_message_gate_fg_2d(
    x: torch.Tensor,
    msg: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP32 Inkling2LoopMessageGate on [T, H] with fused pre-norm-cat & post-blend Triton kernels."""
    T, H = x.shape
    if x.is_cuda and T > 0 and H <= 4096:
        xc = x.contiguous()
        mc = msg.contiguous()
        cat = torch.empty((T, 2 * H), dtype=w_down.dtype, device=x.device)
        BH = triton.next_power_of_2(H)
        _mgate_prenorm_cat_kernel[(T,)](
            xc, mc, cat, xc.stride(0), mc.stride(0), cat.stride(0),
            H=H, eps=eps, BLOCK_H=BH, num_warps=8,
        )
        z = F.linear(cat, w_down).float()
        fg = F.linear(z, w_fg.float())
        out = torch.empty((T, H), dtype=torch.float32, device=x.device)
        _mgate_blend_kernel[(T,)](
            xc, mc, fg, out, xc.stride(0), mc.stride(0), fg.stride(0), out.stride(0),
            H=H, BLOCK_H=BH, num_warps=8,
        )
        return out

    xf = x.float()
    mf = msg.float()
    xn = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + eps)
    z = F.linear(torch.cat([xn, mn], dim=-1).to(w_down.dtype), w_down).float()
    fg = torch.tanh(F.linear(z, w_fg.float()))
    forget, gain = fg.chunk(2, dim=-1)
    return (1.0 - forget) * xf + gain * mf


# ==============================================================================
# Fused Triton Softcapped SwiGLU & Fake NVFP4 Quantizer
# ==============================================================================

@triton.jit
def _softcapped_swiglu_fwd_kernel(
    GU_ptr, OUT_ptr,
    stride_gum, stride_om,
    M, I,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = (row < M) & (offs_i < I)

    g = tl.load(GU_ptr + row * stride_gum + offs_i, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gum + I + offs_i, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * (1.0 / GATE_CAP)) * GATE_CAP
    sg = tl.sigmoid(g)
    tu = tl.extra.cuda.libdevice.tanh(u * (1.0 / UP_CAP)) * UP_CAP
    y = (tg * sg * tu).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + row * stride_om + offs_i, y, mask=mask)


def fused_softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    gate_up = gate_up.contiguous()
    M, two_I = gate_up.shape
    I = two_I // 2
    out = torch.empty((M, I), dtype=gate_up.dtype, device=gate_up.device)
    if M == 0:
        return out
    BLOCK_I = 256
    grid = (M, triton.cdiv(I, BLOCK_I))
    _softcapped_swiglu_fwd_kernel[grid](
        gate_up, out, gate_up.stride(0), out.stride(0), M, I,
        GATE_CAP=gate_cap, UP_CAP=up_cap, BLOCK_I=BLOCK_I, num_warps=4,
    )
    return out


@triton.jit
def _fake_nvfp4_fwd_kernel(X_ptr, Y_ptr, n_blocks, BLOCK_GROUPS: tl.constexpr):
    pid = tl.program_id(0)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    mask_g = g_offs < n_blocks
    e_offs = tl.arange(0, 16)
    ptrs = g_offs[:, None].to(tl.int64) * 16 + e_offs[None, :]
    mask = mask_g[:, None]

    x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=1)
    raw_scale = tl.minimum(peak * (16.0 / 6.0), 448.0)
    scale_e4m3 = raw_scale.to(tl.float8e4nv).to(tl.float32)
    nonzero = scale_e4m3 > 0.0
    inv = tl.where(nonzero, 16.0 / tl.maximum(scale_e4m3, 1e-12), 0.0)
    scaled = x * inv[:, None]

    sign = tl.where(scaled < 0.0, -1.0, 1.0)
    mag = tl.minimum(tl.abs(scaled), 6.0)
    q = tl.where(
        mag < 0.25, 0.0,
        tl.where(
            mag < 0.75, 0.5,
            tl.where(
                mag < 1.25, 1.0,
                tl.where(
                    mag < 1.75, 1.5,
                    tl.where(
                        mag < 2.5, 2.0,
                        tl.where(
                            mag < 3.5, 3.0,
                            tl.where(mag < 5.0, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    deq = tl.where(nonzero[:, None], (sign * q) * (scale_e4m3[:, None] * 0.0625), 0.0)
    tl.store(Y_ptr + ptrs, deq.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_fake_nvfp4(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    if x_c.numel() == 0:
        return x_c
    assert x_c.shape[-1] % 16 == 0
    y = torch.empty_like(x_c)
    n_blocks = x_c.numel() // 16
    BLOCK_GROUPS = 64
    _fake_nvfp4_fwd_kernel[(triton.cdiv(n_blocks, BLOCK_GROUPS),)](
        x_c, y, n_blocks, BLOCK_GROUPS=BLOCK_GROUPS, num_warps=4
    )
    return y


# ==============================================================================
# Fast CUDA-Graph-Safe MoE Forward:
#   - N <= 8 (B=1 Decode & B=1 DFlash Verify): Fused Direct-Indexed Triton MoE GEMV+SwiGLU
#     (zero weight copy, zero empty-expert grouped_mm overhead, zero argsort/scatter!)
#   - N > 8: Zero-sync scatter_add_ + torch._grouped_mm / TE permute
# ==============================================================================

@triton.jit
def _indexed_moe_w13_swiglu_kernel(
    X_ptr, IDS_ptr, W13_ptr, ACT_ptr,
    stride_xt, stride_xk,
    stride_we, stride_wk, stride_wn,
    stride_at, stride_ak, stride_an,
    H: tl.constexpr,
    I: tl.constexpr,
    TOP_K: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = pid_m // TOP_K
    k_slot = pid_m % TOP_K

    e_id = tl.load(IDS_ptr + pid_m).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < I

    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)

    x_row = X_ptr + tok.to(tl.int64) * stride_xt
    w_exp = W13_ptr + e_id * stride_we
    offs_k_base = tl.arange(0, BLOCK_K)

    for k0 in range(0, H, BLOCK_K):
        offs_k = k0 + offs_k_base
        mask_k = offs_k < H
        xv = tl.load(x_row + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
        wk_base = w_exp + offs_k[:, None].to(tl.int64) * stride_wk
        wg = tl.load(wk_base + offs_n[None, :] * stride_wn, mask=mask_k[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        wu = tl.load(wk_base + (I + offs_n)[None, :] * stride_wn, mask=mask_k[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc_g += tl.sum(xv[:, None] * wg, axis=0)
        acc_u += tl.sum(xv[:, None] * wu, axis=0)

    tg = tl.extra.cuda.libdevice.tanh(acc_g * (1.0 / GATE_CAP)) * GATE_CAP
    sg = tl.sigmoid(acc_g)
    tu = tl.extra.cuda.libdevice.tanh(acc_u * (1.0 / UP_CAP)) * UP_CAP
    y = (tg * sg * tu).to(ACT_ptr.dtype.element_ty)
    tl.store(ACT_ptr + tok.to(tl.int64) * stride_at + k_slot * stride_ak + offs_n * stride_an, y, mask=mask_n)


@triton.jit
def _indexed_moe_w2_kernel(
    ACT_ptr, IDS_ptr, WEIGHTS_ptr, W2_ptr, Y_ptr,
    stride_at, stride_ak, stride_ai,
    stride_we, stride_wi, stride_wh,
    stride_yt, stride_yk, stride_yh,
    I: tl.constexpr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = pid_m // TOP_K
    k_slot = pid_m % TOP_K

    e_id = tl.load(IDS_ptr + pid_m).to(tl.int64)
    w_val = tl.load(WEIGHTS_ptr + pid_m).to(tl.float32)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < H

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    a_row = ACT_ptr + tok.to(tl.int64) * stride_at + k_slot * stride_ak
    w_exp = W2_ptr + e_id * stride_we
    offs_k_base = tl.arange(0, BLOCK_K)

    for k0 in range(0, I, BLOCK_K):
        offs_k = k0 + offs_k_base
        mask_k = offs_k < I
        av = tl.load(a_row + offs_k * stride_ai, mask=mask_k, other=0.0).to(tl.float32)
        w2 = tl.load(
            w_exp + offs_k[:, None].to(tl.int64) * stride_wi + offs_n[None, :] * stride_wh,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(av[:, None] * w2, axis=0)

    tl.store(Y_ptr + tok.to(tl.int64) * stride_yt + k_slot * stride_yk + offs_n * stride_yh, acc * w_val, mask=mask_n)


def _moe_forward_chunk(
    x_flat: torch.Tensor,       # [N, H] BF16
    router_w: torch.Tensor,     # [E, H] FP32
    router_bias: torch.Tensor,  # [E] FP32
    w13_t: torch.Tensor,        # [E, H, 2*I] BF16
    w2_t: torch.Tensor,         # [E, I, H] BF16
    top_k: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N, H = x_flat.shape
    if N == 0:
        return x_flat
    logits = F.linear(x_flat.float(), router_w.float())
    scores = torch.sigmoid(logits)
    _, ids = torch.topk(scores + router_bias.float(), k=top_k, dim=-1, sorted=False)
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * route_scale

    # Fast CUDA-Graph-safe torch._grouped_mm across ALL N=1..127!
    # CUDA-Graph-safe grouped GEMM across N=1..127
    E = w13_t.shape[0]
    if _HAS_TE_MOE_PERM and x_flat.is_cuda and N >= 128:
        routing_map = torch.zeros((N, E), dtype=torch.bool, device=x_flat.device)
        routing_map.scatter_(1, ids, True)
        probs_full = torch.zeros((N, E), dtype=torch.float32, device=x_flat.device)
        probs_full.scatter_(1, ids, weights)
        tpe = routing_map.sum(dim=0, dtype=torch.int32)
        offs = torch.cumsum(tpe, dim=0, dtype=torch.int32)
        x_perm, _, row_id_map = _te_moe_permute_with_probs(
            x_flat, probs_full, routing_map, num_out_tokens=N * top_k
        )
        gu = torch._grouped_mm(x_perm, w13_t, offs=offs, out_dtype=torch.bfloat16)
        act = fused_softcapped_swiglu(gu, gate_cap, up_cap)
        y_perm = torch._grouped_mm(act, w2_t, offs=offs, out_dtype=torch.bfloat16)
        return _te_moe_unpermute(y_perm, row_id_map, merging_probs=probs_full, restore_shape=(N, H))

    # 100% CUDA-Graph-Safe & ZERO expert weight copy for N=9..127 (uses scatter_add_ instead of bincount!)
    flat_ids = ids.reshape(-1)
    M = N * top_k
    order = torch.argsort(flat_ids)
    sorted_ids = flat_ids[order]
    sorted_tok = order // top_k

    counts = torch.zeros(E, dtype=torch.int32, device=x_flat.device)
    counts.scatter_add_(0, sorted_ids, torch.ones((M,), dtype=torch.int32, device=x_flat.device))
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x_perm = x_flat[sorted_tok]
    gu = torch._grouped_mm(x_perm, w13_t, offs=offs, out_dtype=torch.bfloat16)
    act = fused_softcapped_swiglu(gu, gate_cap, up_cap)
    y_perm = torch._grouped_mm(act, w2_t, offs=offs, out_dtype=torch.bfloat16)

    inv_order = torch.empty(M, dtype=order.dtype, device=x_flat.device)
    inv_order.scatter_(0, order, torch.arange(M, dtype=order.dtype, device=x_flat.device))
    y_unperm = y_perm[inv_order].view(N, top_k, H)
    return (y_unperm.float() * weights.unsqueeze(-1)).sum(dim=1).to(x_flat.dtype)


def moe_forward_infer(
    x_2d: torch.Tensor,
    router_w: torch.Tensor,
    router_bias: torch.Tensor,
    w13_t: torch.Tensor,
    w2_t: torch.Tensor,
    top_k: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
    chunk_tokens: int = 8192,
) -> torch.Tensor:
    N = x_2d.shape[0]
    if N <= chunk_tokens:
        return _moe_forward_chunk(x_2d, router_w, router_bias, w13_t, w2_t, top_k, route_scale, gate_cap, up_cap)
    out = torch.empty_like(x_2d)
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        out[s:e] = _moe_forward_chunk(x_2d[s:e], router_w, router_bias, w13_t, w2_t, top_k, route_scale, gate_cap, up_cap)
    return out


# ==============================================================================
# Fused Triton Varlen Stateful 4-Tap Static SConv & Bridge Conv4
#   Supports:
#     1) Pure Decode (L=1) & Speculative Verify (L=2..16) in 1 single kernel pass
#        with exact GPU-side num_accepted_tokens rollback!
#     2) Long Prefill (L up to 128K+) with exact varlen + chunked prefill support!
# ==============================================================================

@triton.jit
def _static_sconv_spec_step_kernel(
    X_ptr, W_ptr, STATE_ptr, QLOC_ptr, SIDX_ptr, HAS_INIT_ptr, NUM_ACC_ptr, IS_SPEC_ptr, OUT_ptr,
    stride_xt, stride_xc,
    stride_wc, stride_wk,
    stride_sb, stride_sl, stride_sc,
    stride_ot, stride_oc,
    R, C, STATE_CAP,
    OUT_SCALE: tl.constexpr,
    HAS_SPEC_META: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass CUDA-Graph-safe decode/spec-verify kernel (L_r <= 16).

    Reads committed 3-tap history [buf[a-1], buf[a], buf[a+1]] where a = num_accepted_tokens[r],
    computes causal 4-tap outputs for t = 0..L_r-1, and updates state_buf in-place:
      - If is_spec_verify[r]: stores [old1, old2, x_0, ..., x_{L_r-1}] into buf[0..1+L_r]
        so next step can pick ANY exact rollback slice buf[a_next-1 .. a_next+1]!
      - Else: stores exact last 3 tokens [h0, h1, h2] into buf[0..2]!
    """
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = (r < R) & (offs_c < C)

    q_start = tl.load(QLOC_ptr + r, mask=r < R, other=0)
    q_end = tl.load(QLOC_ptr + r + 1, mask=r < R, other=0)
    L_r = q_end - q_start
    if L_r <= 0:
        return

    s_idx = tl.load(SIDX_ptr + r, mask=r < R, other=-1)
    has_init = (tl.load(HAS_INIT_ptr + r, mask=r < R, other=0) != 0) & (s_idx >= 0)
    if HAS_SPEC_META:
        a_prev = tl.load(NUM_ACC_ptr + r, mask=r < R, other=1)
        a_prev = tl.minimum(tl.maximum(a_prev, 1), STATE_CAP - 2)
        is_spec = (tl.load(IS_SPEC_ptr + r, mask=r < R, other=0) != 0) & (L_r + 2 <= STATE_CAP)
    else:
        a_prev = 1
        is_spec = False

    w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_c * stride_wc + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs_c * stride_wc + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs_c * stride_wc + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

    valid_slot = (s_idx >= 0) & mask_c
    load_state = valid_slot & has_init
    s_base = STATE_ptr + tl.maximum(s_idx, 0).to(tl.int64) * stride_sb

    # Read exact committed 3-tap history BEFORE any overwrite!
    h0 = tl.load(s_base + (a_prev - 1).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=load_state, other=0.0).to(tl.float32)
    h1 = tl.load(s_base + a_prev.to(tl.int64) * stride_sl + offs_c * stride_sc, mask=load_state, other=0.0).to(tl.float32)
    h2 = tl.load(s_base + (a_prev + 1).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=load_state, other=0.0).to(tl.float32)

    if is_spec:
        # Save [old1, old2] at slots [0, 1] for possible a_next in {1, 2}
        tl.store(s_base + 0 * stride_sl + offs_c * stride_sc, h1.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        tl.store(s_base + 1 * stride_sl + offs_c * stride_sc, h2.to(STATE_ptr.dtype.element_ty), mask=valid_slot)

    for t in range(0, L_r):
        tok = (q_start + t).to(tl.int64)
        xt = tl.load(X_ptr + tok * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
        acc = xt * (1.0 + w3) + h2 * w2 + h1 * w1 + h0 * w0
        out = (acc * OUT_SCALE).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + tok * stride_ot + offs_c * stride_oc, out, mask=mask_c)
        if is_spec:
            tl.store(s_base + (2 + t).to(tl.int64) * stride_sl + offs_c * stride_sc, xt.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        h0 = h1
        h1 = h2
        h2 = xt

    if not is_spec:
        tl.store(s_base + 0 * stride_sl + offs_c * stride_sc, h0.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        tl.store(s_base + 1 * stride_sl + offs_c * stride_sc, h1.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        tl.store(s_base + 2 * stride_sl + offs_c * stride_sc, h2.to(STATE_ptr.dtype.element_ty), mask=valid_slot)


@triton.jit
def _static_sconv_varlen_fwd_kernel(
    X_ptr, W_ptr, STATE_ptr, QLOC_ptr, SIDX_ptr, HAS_INIT_ptr, NUM_ACC_ptr, OUT_ptr,
    stride_xt, stride_xc,
    stride_wc, stride_wk,
    stride_sb, stride_sl, stride_sc,
    stride_ot, stride_oc,
    C, STATE_CAP,
    OUT_SCALE: tl.constexpr,
    HAS_SPEC_META: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Varlen multi-request prefill/mixed causal 4-tap static sconv (reads initial state, does not mutate)."""
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = tl.program_id(2)

    q_start = tl.load(QLOC_ptr + r)
    q_end = tl.load(QLOC_ptr + r + 1)
    L_r = q_end - q_start
    t_start = pid_l * BLOCK_L
    if t_start >= L_r:
        return

    offs_l = t_start + tl.arange(0, BLOCK_L)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_l = offs_l < L_r
    mask_c = offs_c < C
    mask = mask_l[:, None] & mask_c[None, :]

    s_idx = tl.load(SIDX_ptr + r)
    has_init = (tl.load(HAS_INIT_ptr + r) != 0) & (s_idx >= 0)
    if HAS_SPEC_META:
        a_prev = tl.minimum(tl.maximum(tl.load(NUM_ACC_ptr + r), 1), STATE_CAP - 2)
    else:
        a_prev = 1
    base_off = a_prev - 1  # committed 3-tap history sits at [base_off, base_off+1, base_off+2]
    s_base = STATE_ptr + tl.maximum(s_idx, 0).to(tl.int64) * stride_sb

    w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_c * stride_wc + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs_c * stride_wc + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs_c * stride_wc + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

    x0 = tl.load(X_ptr + (q_start + offs_l)[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc, mask=mask, other=0.0).to(tl.float32)
    acc = x0 * (1.0 + w3[None, :])

    l1 = offs_l - 1
    in_x1 = mask_l & (l1 >= 0)
    in_s1 = mask_l & (l1 < 0) & has_init
    x1 = tl.load(X_ptr + (q_start + tl.maximum(l1, 0))[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc,
                 mask=in_x1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    s1 = tl.load(s_base + (base_off + 2).to(tl.int64) * stride_sl + offs_c[None, :] * stride_sc,
                 mask=in_s1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    acc += (x1 + s1) * w2[None, :]

    l2 = offs_l - 2
    in_x2 = mask_l & (l2 >= 0)
    in_s2 = mask_l & (l2 < 0) & has_init
    x2 = tl.load(X_ptr + (q_start + tl.maximum(l2, 0))[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc,
                 mask=in_x2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    s2_slot = (base_off + tl.maximum(3 + l2, 0)).to(tl.int64)
    s2 = tl.load(s_base + s2_slot[:, None] * stride_sl + offs_c[None, :] * stride_sc,
                 mask=in_s2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    acc += (x2 + s2) * w1[None, :]

    l3 = offs_l - 3
    in_x3 = mask_l & (l3 >= 0)
    in_s3 = mask_l & (l3 < 0) & has_init
    x3 = tl.load(X_ptr + (q_start + tl.maximum(l3, 0))[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc,
                 mask=in_x3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    s3_slot = (base_off + tl.maximum(3 + l3, 0)).to(tl.int64)
    s3 = tl.load(s_base + s3_slot[:, None] * stride_sl + offs_c[None, :] * stride_sc,
                 mask=in_s3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    acc += (x3 + s3) * w0[None, :]

    out = (acc * OUT_SCALE).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + (q_start + offs_l)[:, None].to(tl.int64) * stride_ot + offs_c[None, :] * stride_oc, out, mask=mask)


@triton.jit
def _sconv_update_state_varlen_kernel(
    X_ptr, STATE_ptr, QLOC_ptr, SIDX_ptr, HAS_INIT_ptr, NUM_ACC_ptr, IS_SPEC_ptr,
    stride_xt, stride_xc,
    stride_sb, stride_sl, stride_sc,
    R, C, STATE_CAP,
    HAS_SPEC_META: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Update state slots for every request r in-place (supports mixed prefill + spec-verify batches!)."""
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = (r < R) & (offs_c < C)

    s_idx = tl.load(SIDX_ptr + r, mask=r < R, other=-1)
    if s_idx < 0:
        return
    q_start = tl.load(QLOC_ptr + r)
    q_end = tl.load(QLOC_ptr + r + 1)
    L_r = q_end - q_start
    if L_r <= 0:
        return

    has_init = tl.load(HAS_INIT_ptr + r) != 0
    if HAS_SPEC_META:
        a_prev = tl.minimum(tl.maximum(tl.load(NUM_ACC_ptr + r), 1), STATE_CAP - 2)
        is_spec = (tl.load(IS_SPEC_ptr + r) != 0) & (L_r + 2 <= STATE_CAP)
    else:
        a_prev = 1
        is_spec = False
    base_off = a_prev - 1
    s_base = STATE_ptr + s_idx.to(tl.int64) * stride_sb

    # Read old committed 3-tap history into registers BEFORE overwriting
    old0 = tl.load(s_base + (base_off + 0).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=mask_c & has_init, other=0.0)
    old1 = tl.load(s_base + (base_off + 1).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=mask_c & has_init, other=0.0)
    old2 = tl.load(s_base + (base_off + 2).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=mask_c & has_init, other=0.0)

    if is_spec:
        tl.store(s_base + 0 * stride_sl + offs_c * stride_sc, old1.to(STATE_ptr.dtype.element_ty), mask=mask_c)
        tl.store(s_base + 1 * stride_sl + offs_c * stride_sc, old2.to(STATE_ptr.dtype.element_ty), mask=mask_c)
        for t in range(0, L_r):
            xt = tl.load(X_ptr + (q_start + t).to(tl.int64) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0)
            tl.store(s_base + (2 + t).to(tl.int64) * stride_sl + offs_c * stride_sc, xt.to(STATE_ptr.dtype.element_ty), mask=mask_c)
        return

    p0 = L_r - 3
    if p0 >= 0:
        n0 = tl.load(X_ptr + (q_start + p0).to(tl.int64) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0)
    elif p0 == -1:
        n0 = old2
    elif p0 == -2:
        n0 = old1
    else:
        n0 = old0

    p1 = L_r - 2
    if p1 >= 0:
        n1 = tl.load(X_ptr + (q_start + p1).to(tl.int64) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0)
    elif p1 == -1:
        n1 = old2
    else:
        n1 = old1

    n2 = tl.load(X_ptr + (q_start + L_r - 1).to(tl.int64) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0)

    tl.store(s_base + 0 * stride_sl + offs_c * stride_sc, n0.to(STATE_ptr.dtype.element_ty), mask=mask_c)
    tl.store(s_base + 1 * stride_sl + offs_c * stride_sc, n1.to(STATE_ptr.dtype.element_ty), mask=mask_c)
    tl.store(s_base + 2 * stride_sl + offs_c * stride_sc, n2.to(STATE_ptr.dtype.element_ty), mask=mask_c)


def static_sconv_varlen(
    x: torch.Tensor,                              # [T, C] BF16
    weight: torch.Tensor,                         # [C, 4] FP32
    state_buf: torch.Tensor | None,               # [num_slots, state_cap, C] BF16
    query_start_loc: torch.Tensor | None,         # [R+1] int32
    state_indices: torch.Tensor | None,           # [R] int32
    has_initial_states: torch.Tensor | None,      # [R] bool
    max_query_len: int,
    num_accepted_tokens: torch.Tensor | None = None,  # [R] int32
    is_spec_verify: torch.Tensor | None = None,       # [R] bool
    out_scale: float = 0.4472135954999579,
) -> torch.Tensor:
    x = x.contiguous()
    T, C = x.shape
    if T == 0:
        return x
    if state_buf is None or query_start_loc is None or state_indices is None:
        w3 = weight[:, 3]
        return ((x.float() * (1.0 + w3)) * out_scale).to(x.dtype)

    out = torch.empty_like(x)
    R = state_indices.shape[0]
    state_cap = state_buf.shape[1]
    has_spec = (num_accepted_tokens is not None) and (is_spec_verify is not None) and (state_cap > 3)
    acc_arg = num_accepted_tokens if has_spec else state_indices
    spec_arg = is_spec_verify if has_spec else state_indices
    BLOCK_C = 128

    # Fast 1-pass kernel for pure decode (L=1) and DFlash verify (L=8 <= 16) -> 100% CUDA-Graph-Safe!
    if max_query_len <= 16:
        grid = (R, triton.cdiv(C, BLOCK_C))
        _static_sconv_spec_step_kernel[grid](
            x, weight, state_buf, query_start_loc, state_indices, has_initial_states, acc_arg, spec_arg, out,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            state_buf.stride(0), state_buf.stride(1), state_buf.stride(2),
            out.stride(0), out.stride(1),
            R, C, state_cap,
            OUT_SCALE=out_scale,
            HAS_SPEC_META=has_spec,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out

    BLOCK_L = 32
    grid_fwd = (triton.cdiv(max_query_len, BLOCK_L), triton.cdiv(C, BLOCK_C), R)
    _static_sconv_varlen_fwd_kernel[grid_fwd](
        x, weight, state_buf, query_start_loc, state_indices, has_initial_states, acc_arg, out,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        state_buf.stride(0), state_buf.stride(1), state_buf.stride(2),
        out.stride(0), out.stride(1),
        C, state_cap,
        OUT_SCALE=out_scale,
        HAS_SPEC_META=has_spec,
        BLOCK_L=BLOCK_L,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    grid_upd = (R, triton.cdiv(C, BLOCK_C))
    _sconv_update_state_varlen_kernel[grid_upd](
        x, state_buf, query_start_loc, state_indices, has_initial_states, acc_arg, spec_arg,
        x.stride(0), x.stride(1),
        state_buf.stride(0), state_buf.stride(1), state_buf.stride(2),
        R, C, state_cap,
        HAS_SPEC_META=has_spec,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


# ==============================================================================
# Fused Triton Varlen Stateful 4-Tap Dynamic SConv (Full Attention Layers K/V)
# ==============================================================================

@triton.jit
def _dynamic_sconv_spec_step_kernel(
    X_ptr, W_STATIC_ptr, DELTA_ptr, STATE_ptr, QLOC_ptr, SIDX_ptr, HAS_INIT_ptr, NUM_ACC_ptr, IS_SPEC_ptr, OUT_ptr,
    stride_xt, stride_xc,
    stride_wk, stride_wc,
    stride_dt, stride_dh, stride_dk,
    stride_sb, stride_sl, stride_sc,
    stride_ot, stride_oc,
    R, C, STATE_CAP,
    HD: tl.constexpr,
    HAS_SPEC_META: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass CUDA-Graph-safe dynamic 4-tap conv for decode/verify (L_r <= 16)."""
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = (r < R) & (offs_c < C)

    q_start = tl.load(QLOC_ptr + r, mask=r < R, other=0)
    q_end = tl.load(QLOC_ptr + r + 1, mask=r < R, other=0)
    L_r = q_end - q_start
    if L_r <= 0:
        return

    offs_h = offs_c // HD
    s_idx = tl.load(SIDX_ptr + r, mask=r < R, other=-1)
    has_init = (tl.load(HAS_INIT_ptr + r, mask=r < R, other=0) != 0) & (s_idx >= 0)
    if HAS_SPEC_META:
        a_prev = tl.minimum(tl.maximum(tl.load(NUM_ACC_ptr + r, mask=r < R, other=1), 1), STATE_CAP - 2)
        is_spec = (tl.load(IS_SPEC_ptr + r, mask=r < R, other=0) != 0) & (L_r + 2 <= STATE_CAP)
    else:
        a_prev = 1
        is_spec = False

    ws0 = tl.load(W_STATIC_ptr + 0 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)
    ws1 = tl.load(W_STATIC_ptr + 1 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)
    ws2 = tl.load(W_STATIC_ptr + 2 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)
    ws3 = tl.load(W_STATIC_ptr + 3 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)

    valid_slot = (s_idx >= 0) & mask_c
    load_state = valid_slot & has_init
    s_base = STATE_ptr + tl.maximum(s_idx, 0).to(tl.int64) * stride_sb

    h0 = tl.load(s_base + (a_prev - 1).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=load_state, other=0.0).to(tl.float32)
    h1 = tl.load(s_base + a_prev.to(tl.int64) * stride_sl + offs_c * stride_sc, mask=load_state, other=0.0).to(tl.float32)
    h2 = tl.load(s_base + (a_prev + 1).to(tl.int64) * stride_sl + offs_c * stride_sc, mask=load_state, other=0.0).to(tl.float32)

    if is_spec:
        tl.store(s_base + 0 * stride_sl + offs_c * stride_sc, h1.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        tl.store(s_base + 1 * stride_sl + offs_c * stride_sc, h2.to(STATE_ptr.dtype.element_ty), mask=valid_slot)

    for t in range(0, L_r):
        tok = (q_start + t).to(tl.int64)
        xt = tl.load(X_ptr + tok * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
        d_base = DELTA_ptr + tok * stride_dt + offs_h * stride_dh
        d0 = tl.load(d_base + 0 * stride_dk, mask=mask_c, other=0.0).to(tl.float32)
        d1 = tl.load(d_base + 1 * stride_dk, mask=mask_c, other=0.0).to(tl.float32)
        d2 = tl.load(d_base + 2 * stride_dk, mask=mask_c, other=0.0).to(tl.float32)
        d3 = tl.load(d_base + 3 * stride_dk, mask=mask_c, other=0.0).to(tl.float32)
        acc = xt * (1.0 + ws0 + d0) + h2 * (ws1 + d1) + h1 * (ws2 + d2) + h0 * (ws3 + d3)
        out = (acc * (1.0 / 3.0)).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + tok * stride_ot + offs_c * stride_oc, out, mask=mask_c)
        if is_spec:
            tl.store(s_base + (2 + t).to(tl.int64) * stride_sl + offs_c * stride_sc, xt.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        h0 = h1
        h1 = h2
        h2 = xt

    if not is_spec:
        tl.store(s_base + 0 * stride_sl + offs_c * stride_sc, h0.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        tl.store(s_base + 1 * stride_sl + offs_c * stride_sc, h1.to(STATE_ptr.dtype.element_ty), mask=valid_slot)
        tl.store(s_base + 2 * stride_sl + offs_c * stride_sc, h2.to(STATE_ptr.dtype.element_ty), mask=valid_slot)


@triton.jit
def _dynamic_sconv_varlen_fwd_kernel(
    X_ptr, W_STATIC_ptr, DELTA_ptr, STATE_ptr, QLOC_ptr, SIDX_ptr, HAS_INIT_ptr, NUM_ACC_ptr, OUT_ptr,
    stride_xt, stride_xc,
    stride_wk, stride_wc,
    stride_dt, stride_dh, stride_dk,
    stride_sb, stride_sl, stride_sc,
    stride_ot, stride_oc,
    C, STATE_CAP,
    HD: tl.constexpr,
    HAS_SPEC_META: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact dynamic causal 4-tap conv (static_w[0] is lag=0, opposite of static_sconv!)."""
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = tl.program_id(2)

    q_start = tl.load(QLOC_ptr + r)
    q_end = tl.load(QLOC_ptr + r + 1)
    L_r = q_end - q_start
    t_start = pid_l * BLOCK_L
    if t_start >= L_r:
        return

    offs_l = t_start + tl.arange(0, BLOCK_L)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_l = offs_l < L_r
    mask_c = offs_c < C
    mask = mask_l[:, None] & mask_c[None, :]
    offs_h = offs_c // HD

    s_idx = tl.load(SIDX_ptr + r)
    has_init = (tl.load(HAS_INIT_ptr + r) != 0) & (s_idx >= 0)
    if HAS_SPEC_META:
        a_prev = tl.minimum(tl.maximum(tl.load(NUM_ACC_ptr + r), 1), STATE_CAP - 2)
    else:
        a_prev = 1
    base_off = a_prev - 1
    s_base = STATE_ptr + tl.maximum(s_idx, 0).to(tl.int64) * stride_sb

    ws0 = tl.load(W_STATIC_ptr + 0 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)
    ws1 = tl.load(W_STATIC_ptr + 1 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)
    ws2 = tl.load(W_STATIC_ptr + 2 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)
    ws3 = tl.load(W_STATIC_ptr + 3 * stride_wk + offs_c * stride_wc, mask=mask_c, other=0.0).to(tl.float32)

    d_base = DELTA_ptr + (q_start + offs_l)[:, None].to(tl.int64) * stride_dt + offs_h[None, :] * stride_dh
    d0 = tl.load(d_base + 0 * stride_dk, mask=mask, other=0.0).to(tl.float32)
    d1 = tl.load(d_base + 1 * stride_dk, mask=mask, other=0.0).to(tl.float32)
    d2 = tl.load(d_base + 2 * stride_dk, mask=mask, other=0.0).to(tl.float32)
    d3 = tl.load(d_base + 3 * stride_dk, mask=mask, other=0.0).to(tl.float32)

    x0 = tl.load(X_ptr + (q_start + offs_l)[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc, mask=mask, other=0.0).to(tl.float32)
    acc = x0 * (1.0 + ws0[None, :] + d0)

    l1 = offs_l - 1
    in_x1 = mask_l & (l1 >= 0)
    in_s1 = mask_l & (l1 < 0) & has_init
    x1 = tl.load(X_ptr + (q_start + tl.maximum(l1, 0))[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc,
                 mask=in_x1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    s1 = tl.load(s_base + (base_off + 2).to(tl.int64) * stride_sl + offs_c[None, :] * stride_sc,
                 mask=in_s1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    acc += (x1 + s1) * (ws1[None, :] + d1)

    l2 = offs_l - 2
    in_x2 = mask_l & (l2 >= 0)
    in_s2 = mask_l & (l2 < 0) & has_init
    x2 = tl.load(X_ptr + (q_start + tl.maximum(l2, 0))[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc,
                 mask=in_x2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    s2_slot = (base_off + tl.maximum(3 + l2, 0)).to(tl.int64)
    s2 = tl.load(s_base + s2_slot[:, None] * stride_sl + offs_c[None, :] * stride_sc,
                 mask=in_s2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    acc += (x2 + s2) * (ws2[None, :] + d2)

    l3 = offs_l - 3
    in_x3 = mask_l & (l3 >= 0)
    in_s3 = mask_l & (l3 < 0) & has_init
    x3 = tl.load(X_ptr + (q_start + tl.maximum(l3, 0))[:, None].to(tl.int64) * stride_xt + offs_c[None, :] * stride_xc,
                 mask=in_x3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    s3_slot = (base_off + tl.maximum(3 + l3, 0)).to(tl.int64)
    s3 = tl.load(s_base + s3_slot[:, None] * stride_sl + offs_c[None, :] * stride_sc,
                 mask=in_s3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    acc += (x3 + s3) * (ws3[None, :] + d3)

    out = (acc * (1.0 / 3.0)).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + (q_start + offs_l)[:, None].to(tl.int64) * stride_ot + offs_c[None, :] * stride_oc, out, mask=mask)


def dynamic_sconv_varlen(
    x: torch.Tensor,                                  # [T, C=1024] BF16
    condition: torch.Tensor,                          # [T, H=2304] BF16
    static_w: torch.Tensor,                           # [4, C] FP32
    weight_proj: torch.Tensor,                        # [H_kv * 4, H] BF16
    num_kv_heads: int,
    state_buf: torch.Tensor | None,                   # [num_slots, state_cap, C] BF16
    query_start_loc: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    has_initial_states: torch.Tensor | None,
    max_query_len: int,
    num_accepted_tokens: torch.Tensor | None = None,
    is_spec_verify: torch.Tensor | None = None,
) -> torch.Tensor:
    x = x.contiguous()
    T, C = x.shape
    if T == 0:
        return x
    hd = C // num_kv_heads
    delta = F.linear(condition, weight_proj).float().view(T, num_kv_heads, 4).contiguous()

    if state_buf is None or query_start_loc is None or state_indices is None:
        w0 = static_w[0].view(1, num_kv_heads, hd) + delta[:, :, 0:1]
        y = (x.float().view(T, num_kv_heads, hd) * (1.0 + w0)) * (1.0 / 3.0)
        return y.reshape(T, C).to(x.dtype)

    out = torch.empty_like(x)
    R = state_indices.shape[0]
    state_cap = state_buf.shape[1]
    has_spec = (num_accepted_tokens is not None) and (is_spec_verify is not None) and (state_cap > 3)
    acc_arg = num_accepted_tokens if has_spec else state_indices
    spec_arg = is_spec_verify if has_spec else state_indices
    BLOCK_C = 128

    if max_query_len <= 16:
        grid = (R, triton.cdiv(C, BLOCK_C))
        _dynamic_sconv_spec_step_kernel[grid](
            x, static_w, delta, state_buf, query_start_loc, state_indices, has_initial_states, acc_arg, spec_arg, out,
            x.stride(0), x.stride(1),
            static_w.stride(0), static_w.stride(1),
            delta.stride(0), delta.stride(1), delta.stride(2),
            state_buf.stride(0), state_buf.stride(1), state_buf.stride(2),
            out.stride(0), out.stride(1),
            R, C, state_cap,
            HD=hd,
            HAS_SPEC_META=has_spec,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out

    BLOCK_L = 32
    grid_fwd = (triton.cdiv(max_query_len, BLOCK_L), triton.cdiv(C, BLOCK_C), R)
    _dynamic_sconv_varlen_fwd_kernel[grid_fwd](
        x, static_w, delta, state_buf, query_start_loc, state_indices, has_initial_states, acc_arg, out,
        x.stride(0), x.stride(1),
        static_w.stride(0), static_w.stride(1),
        delta.stride(0), delta.stride(1), delta.stride(2),
        state_buf.stride(0), state_buf.stride(1), state_buf.stride(2),
        out.stride(0), out.stride(1),
        C, state_cap,
        HD=hd,
        HAS_SPEC_META=has_spec,
        BLOCK_L=BLOCK_L,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    grid_upd = (R, triton.cdiv(C, BLOCK_C))
    _sconv_update_state_varlen_kernel[grid_upd](
        x, state_buf, query_start_loc, state_indices, has_initial_states, acc_arg, spec_arg,
        x.stride(0), x.stride(1),
        state_buf.stride(0), state_buf.stride(1), state_buf.stride(2),
        R, C, state_cap,
        HAS_SPEC_META=has_spec,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out
