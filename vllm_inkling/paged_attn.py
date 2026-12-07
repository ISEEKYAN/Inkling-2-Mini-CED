"""Paged Batched Triton Attention + FULL CUDA Graph vLLM V1/V2 Backend & Spec-Rollback SConv State for Inkling-2-Mini."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn as nn
import triton
import triton.language as tl

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    ShortConvAttentionBackend,
    ShortConvAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
)


# ==============================================================================
# 1. Fused Triton Paged KV Write Kernel (64-bit pointer safe, skips PAD_SLOT_ID < 0)
# ==============================================================================

@triton.jit
def _write_paged_kv_kernel(
    K_ptr, V_ptr, KC_ptr, VC_ptr, SLOT_ptr,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_kcb, stride_kcn, stride_kch, stride_kcd,
    stride_vcb, stride_vcn, stride_vch, stride_vcd,
    T,
    H_kv: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    if t >= T:
        return
    t64 = t.to(tl.int64)
    slot = tl.load(SLOT_ptr + t64).to(tl.int64)
    if slot < 0:
        return
    blk_id = slot // BLOCK_SIZE
    blk_off = slot % BLOCK_SIZE
    offs_d = tl.arange(0, HEAD_DIM)

    k = tl.load(K_ptr + t64 * stride_kt + h * stride_kh + offs_d * stride_kd)
    v = tl.load(V_ptr + t64 * stride_vt + h * stride_vh + offs_d * stride_vd)

    tl.store(KC_ptr + blk_id * stride_kcb + blk_off * stride_kcn + h * stride_kch + offs_d * stride_kcd, k)
    tl.store(VC_ptr + blk_id * stride_vcb + blk_off * stride_vcn + h * stride_vch + offs_d * stride_vcd, v)


def write_paged_kv(
    k: torch.Tensor,            # [T, H_kv, D] BF16
    v: torch.Tensor,            # [T, H_kv, D] BF16
    key_cache: torch.Tensor,    # [num_blocks, block_size, H_kv, D] BF16 (strided view)
    value_cache: torch.Tensor,  # [num_blocks, block_size, H_kv, D] BF16 (strided view)
    slot_mapping: torch.Tensor, # [T] int64
) -> None:
    T, H_kv, D = k.shape
    if T == 0:
        return
    k = k.contiguous()
    v = v.contiguous()
    block_size = key_cache.shape[1]
    _write_paged_kv_kernel[(T, H_kv)](
        k, v, key_cache, value_cache, slot_mapping,
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3),
        T,
        H_kv=H_kv,
        HEAD_DIM=D,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


# ==============================================================================
# 2. Paged Varlen Prefill / Verify Attention Kernel (CUDA-Graph-Safe, 64-bit ptrs)
# ==============================================================================

@triton.jit
def _paged_inkling_prefill_kernel(
    Q_ptr, KC_ptr, VC_ptr, RL_ptr, SINK_ptr, OUT_ptr,
    QLOC_ptr, SEQLENS_ptr, BT_ptr, KV_START_ptr,
    stride_qt, stride_qh, stride_qd,
    stride_kcb, stride_kcn, stride_kch, stride_kcd,
    stride_vcb, stride_vcn, stride_vch, stride_vcd,
    stride_rlt, stride_rlh, stride_rle,
    stride_st, stride_sh,
    stride_ot, stride_oh, stride_od,
    stride_bt_r, stride_bt_c,
    max_num_blocks_per_seq,
    scale,
    q_slice_offset,
    H_q: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    IS_SWA: tl.constexpr,
    HAS_KV_START: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_rh = tl.program_id(1)
    r = pid_rh // H_q
    h_q = pid_rh % H_q
    h_kv = h_q // G

    q_start = tl.load(QLOC_ptr + r)
    q_end = tl.load(QLOC_ptr + r + 1)
    L_q = q_end - q_start
    m_start = pid_m * BLOCK_M
    if m_start >= L_q:
        return

    seq_len = tl.load(SEQLENS_ptr + r)
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < L_q
    q_tok = (q_start + offs_m).to(tl.int64)

    if seq_len <= 0:
        zeros = tl.zeros([BLOCK_M, HEAD_DIM], dtype=OUT_ptr.dtype.element_ty)
        tl.store(
            OUT_ptr + q_tok[:, None] * stride_ot + h_q * stride_oh + offs_d[None, :] * stride_od,
            zeros,
            mask=mask_m[:, None],
        )
        return

    q_pos_base = seq_len - L_q + q_slice_offset
    kv_min_pos = tl.load(KV_START_ptr + r) if HAS_KV_START else 0
    q_global = q_pos_base + offs_m

    q = tl.load(
        Q_ptr + q_tok[:, None] * stride_qt + h_q * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )

    LOG2E: tl.constexpr = 1.4426950408889634
    scale_log2 = scale * LOG2E

    sink_val = tl.load(SINK_ptr + q_tok * stride_st + h_q * stride_sh, mask=mask_m, other=0.0).to(tl.float32)
    m_i = sink_val * LOG2E
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_block_min = q_pos_base + m_start
    q_block_max = q_pos_base + tl.minimum(m_start + BLOCK_M - 1, L_q - 1)
    kv_end = tl.minimum(seq_len, q_block_max + 1)

    if IS_SWA:
        kv_start = tl.maximum(kv_min_pos, q_block_min - (WINDOW - 1))
        near_start = kv_start
    else:
        kv_start = kv_min_pos
        near_start = tl.maximum(kv_min_pos, q_block_min - (REL_EXTENT - 1))

    kv_start_blk = (kv_start // BLOCK_N) * BLOCK_N
    near_start_blk = tl.minimum((near_start // BLOCK_N) * BLOCK_N, kv_end)

    offs_n_base = tl.arange(0, BLOCK_N)
    bt_row = BT_ptr + r.to(tl.int64) * stride_bt_r
    max_col = tl.maximum(max_num_blocks_per_seq - 1, 0)

    # ---- Phase 1: Far-field blocks (Full Attention only, zero rel_bias) ----
    if not IS_SWA:
        for start_n in range(kv_start_blk, near_start_blk, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = (offs_n < kv_end) & (offs_n >= kv_min_pos)
            blk_col = tl.minimum(tl.maximum(start_n // BLOCK_SIZE, 0), max_col)
            blk_id = tl.maximum(tl.load(bt_row + blk_col * stride_bt_c).to(tl.int64), 0)
            in_blk = (start_n % BLOCK_SIZE) + offs_n_base
            k = tl.load(
                KC_ptr + blk_id * stride_kcb + in_blk[:, None] * stride_kcn + h_kv * stride_kch + offs_d[None, :] * stride_kcd,
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)) * scale_log2
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(
                VC_ptr + blk_id * stride_vcb + in_blk[:, None] * stride_vcn + h_kv * stride_vch + offs_d[None, :] * stride_vcd,
                mask=mask_n[:, None],
                other=0.0,
            )
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

    # ---- Phase 2: Near-field blocks (coalesced rel_logits + causal + SWA mask) ----
    rl_row_base = RL_ptr + q_tok[:, None] * stride_rlt + h_q.to(tl.int64) * stride_rlh
    for start_n in range(near_start_blk, kv_end, BLOCK_N):
        offs_n = start_n + offs_n_base
        mask_n = (offs_n < kv_end) & (offs_n >= kv_min_pos)
        dist = q_global[:, None] - offs_n[None, :]
        valid = mask_n[None, :] & (dist >= 0)
        if IS_SWA:
            valid = valid & (dist < WINDOW)

        blk_col = tl.minimum(tl.maximum(start_n // BLOCK_SIZE, 0), max_col)
        blk_id = tl.maximum(tl.load(bt_row + blk_col * stride_bt_c).to(tl.int64), 0)
        in_blk = (start_n % BLOCK_SIZE) + offs_n_base
        k = tl.load(
            KC_ptr + blk_id * stride_kcb + in_blk[:, None] * stride_kcn + h_kv * stride_kch + offs_d[None, :] * stride_kcd,
            mask=mask_n[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * scale

        in_rel = mask_m[:, None] & valid & (dist < REL_EXTENT)
        safe_dist = tl.where(in_rel, dist, 0).to(tl.int64)
        bias = tl.load(rl_row_base + safe_dist * stride_rle, mask=in_rel, other=0.0).to(tl.float32)

        qk_log2 = tl.where(valid, (qk + bias) * LOG2E, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk_log2, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk_log2 - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(
            VC_ptr + blk_id * stride_vcb + in_blk[:, None] * stride_vcn + h_kv * stride_vch + offs_d[None, :] * stride_vcd,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    out = (acc / l_i[:, None]).to(OUT_ptr.dtype.element_ty)
    tl.store(
        OUT_ptr + q_tok[:, None] * stride_ot + h_q * stride_oh + offs_d[None, :] * stride_od,
        out,
        mask=mask_m[:, None],
    )


# ==============================================================================
# 3. Split-K Paged FlashDecoding Kernel for Batched Decode (G=3 shared KV load!)
# ==============================================================================

@triton.jit
def _paged_inkling_decode_splitk_kernel(
    Q_ptr, KC_ptr, VC_ptr, RL_ptr, SEQLENS_ptr, BT_ptr,
    PART_OUT_ptr, PART_M_ptr, PART_L_ptr,
    stride_qt, stride_qh, stride_qd,
    stride_kcb, stride_kcn, stride_kch, stride_kcd,
    stride_vcb, stride_vcn, stride_vch, stride_vcd,
    stride_rlt, stride_rlh, stride_rle,
    stride_bt_r, stride_bt_c,
    stride_por, stride_poh, stride_pos, stride_pod,
    stride_pmr, stride_pmh, stride_pms,
    max_num_blocks_per_seq,
    scale,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    IS_SWA: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Each CTA processes 1 request x 1 KV head (all G=3 query heads!) x 1 KV split."""
    r = tl.program_id(0)
    r64 = r.to(tl.int64)
    h_kv = tl.program_id(1)
    split_id = tl.program_id(2)

    h0 = h_kv * 3
    h1 = h0 + 1
    h2 = h0 + 2

    seq_len = tl.load(SEQLENS_ptr + r)
    if seq_len <= 0:
        tl.store(PART_M_ptr + r64 * stride_pmr + h0 * stride_pmh + split_id * stride_pms, float("-inf"))
        tl.store(PART_M_ptr + r64 * stride_pmr + h1 * stride_pmh + split_id * stride_pms, float("-inf"))
        tl.store(PART_M_ptr + r64 * stride_pmr + h2 * stride_pmh + split_id * stride_pms, float("-inf"))
        tl.store(PART_L_ptr + r64 * stride_pmr + h0 * stride_pmh + split_id * stride_pms, 0.0)
        tl.store(PART_L_ptr + r64 * stride_pmr + h1 * stride_pmh + split_id * stride_pms, 0.0)
        tl.store(PART_L_ptr + r64 * stride_pmr + h2 * stride_pmh + split_id * stride_pms, 0.0)
        return

    q_pos = seq_len - 1
    kv_start_all = tl.maximum(0, seq_len - WINDOW) if IS_SWA else 0
    total_kv = seq_len - kv_start_all

    kv_per_split = tl.cdiv(total_kv, NUM_SPLITS)
    kv_per_split = tl.cdiv(kv_per_split, BLOCK_N) * BLOCK_N
    s_start = kv_start_all + split_id * kv_per_split
    s_end = tl.minimum(seq_len, s_start + kv_per_split)

    if s_start >= s_end:
        tl.store(PART_M_ptr + r64 * stride_pmr + h0 * stride_pmh + split_id * stride_pms, float("-inf"))
        tl.store(PART_M_ptr + r64 * stride_pmr + h1 * stride_pmh + split_id * stride_pms, float("-inf"))
        tl.store(PART_M_ptr + r64 * stride_pmr + h2 * stride_pmh + split_id * stride_pms, float("-inf"))
        tl.store(PART_L_ptr + r64 * stride_pmr + h0 * stride_pmh + split_id * stride_pms, 0.0)
        tl.store(PART_L_ptr + r64 * stride_pmr + h1 * stride_pmh + split_id * stride_pms, 0.0)
        tl.store(PART_L_ptr + r64 * stride_pmr + h2 * stride_pmh + split_id * stride_pms, 0.0)
        return

    offs_d = tl.arange(0, HEAD_DIM)
    q0 = tl.load(Q_ptr + r64 * stride_qt + h0 * stride_qh + offs_d * stride_qd).to(tl.float32)
    q1 = tl.load(Q_ptr + r64 * stride_qt + h1 * stride_qh + offs_d * stride_qd).to(tl.float32)
    q2 = tl.load(Q_ptr + r64 * stride_qt + h2 * stride_qh + offs_d * stride_qd).to(tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634

    m0 = tl.full([], float("-inf"), dtype=tl.float32)
    m1 = tl.full([], float("-inf"), dtype=tl.float32)
    m2 = tl.full([], float("-inf"), dtype=tl.float32)
    l0 = tl.full([], 0.0, dtype=tl.float32)
    l1 = tl.full([], 0.0, dtype=tl.float32)
    l2 = tl.full([], 0.0, dtype=tl.float32)
    acc0 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    acc1 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    acc2 = tl.zeros([HEAD_DIM], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    bt_row = BT_ptr + r64 * stride_bt_r
    max_col = tl.maximum(max_num_blocks_per_seq - 1, 0)
    rl0_base = RL_ptr + r64 * stride_rlt + h0 * stride_rlh
    rl1_base = RL_ptr + r64 * stride_rlt + h1 * stride_rlh
    rl2_base = RL_ptr + r64 * stride_rlt + h2 * stride_rlh

    loop_start = (s_start // BLOCK_N) * BLOCK_N
    for start_n in range(loop_start, s_end, BLOCK_N):
        offs_n = start_n + offs_n_base
        valid = (offs_n >= s_start) & (offs_n < s_end)
        blk_col = tl.minimum(tl.maximum(start_n // BLOCK_SIZE, 0), max_col)
        blk_id = tl.maximum(tl.load(bt_row + blk_col * stride_bt_c).to(tl.int64), 0)
        in_blk = (start_n % BLOCK_SIZE) + offs_n_base

        k = tl.load(
            KC_ptr + blk_id * stride_kcb + in_blk[:, None] * stride_kcn + h_kv * stride_kch + offs_d[None, :] * stride_kcd,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            VC_ptr + blk_id * stride_vcb + in_blk[:, None] * stride_vcn + h_kv * stride_vch + offs_d[None, :] * stride_vcd,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        dist = q_pos - offs_n
        in_rel = valid & (dist >= 0) & (dist < REL_EXTENT)
        safe_dist = tl.where(in_rel, dist, 0).to(tl.int64)

        s0 = tl.sum(k * q0[None, :], axis=1) * scale
        b0 = tl.load(rl0_base + safe_dist * stride_rle, mask=in_rel, other=0.0).to(tl.float32)
        s0 = tl.where(valid, (s0 + b0) * LOG2E, float("-inf"))
        m0_new = tl.maximum(m0, tl.max(s0, axis=0))
        a0 = tl.math.exp2(m0 - m0_new)
        p0 = tl.math.exp2(s0 - m0_new)
        l0 = l0 * a0 + tl.sum(p0, axis=0)
        acc0 = acc0 * a0 + tl.sum(p0[:, None] * v, axis=0)
        m0 = m0_new

        s1 = tl.sum(k * q1[None, :], axis=1) * scale
        b1 = tl.load(rl1_base + safe_dist * stride_rle, mask=in_rel, other=0.0).to(tl.float32)
        s1 = tl.where(valid, (s1 + b1) * LOG2E, float("-inf"))
        m1_new = tl.maximum(m1, tl.max(s1, axis=0))
        a1 = tl.math.exp2(m1 - m1_new)
        p1 = tl.math.exp2(s1 - m1_new)
        l1 = l1 * a1 + tl.sum(p1, axis=0)
        acc1 = acc1 * a1 + tl.sum(p1[:, None] * v, axis=0)
        m1 = m1_new

        s2 = tl.sum(k * q2[None, :], axis=1) * scale
        b2 = tl.load(rl2_base + safe_dist * stride_rle, mask=in_rel, other=0.0).to(tl.float32)
        s2 = tl.where(valid, (s2 + b2) * LOG2E, float("-inf"))
        m2_new = tl.maximum(m2, tl.max(s2, axis=0))
        a2 = tl.math.exp2(m2 - m2_new)
        p2 = tl.math.exp2(s2 - m2_new)
        l2 = l2 * a2 + tl.sum(p2, axis=0)
        acc2 = acc2 * a2 + tl.sum(p2[:, None] * v, axis=0)
        m2 = m2_new

    tl.store(PART_OUT_ptr + r64 * stride_por + h0 * stride_poh + split_id * stride_pos + offs_d * stride_pod, acc0)
    tl.store(PART_OUT_ptr + r64 * stride_por + h1 * stride_poh + split_id * stride_pos + offs_d * stride_pod, acc1)
    tl.store(PART_OUT_ptr + r64 * stride_por + h2 * stride_poh + split_id * stride_pos + offs_d * stride_pod, acc2)
    tl.store(PART_M_ptr + r64 * stride_pmr + h0 * stride_pmh + split_id * stride_pms, m0)
    tl.store(PART_M_ptr + r64 * stride_pmr + h1 * stride_pmh + split_id * stride_pms, m1)
    tl.store(PART_M_ptr + r64 * stride_pmr + h2 * stride_pmh + split_id * stride_pms, m2)
    tl.store(PART_L_ptr + r64 * stride_pmr + h0 * stride_pmh + split_id * stride_pms, l0)
    tl.store(PART_L_ptr + r64 * stride_pmr + h1 * stride_pmh + split_id * stride_pms, l1)
    tl.store(PART_L_ptr + r64 * stride_pmr + h2 * stride_pmh + split_id * stride_pms, l2)


@triton.jit
def _paged_inkling_decode_reduce_kernel(
    PART_OUT_ptr, PART_M_ptr, PART_L_ptr, SINK_ptr, OUT_ptr,
    stride_por, stride_poh, stride_pos, stride_pod,
    stride_pmr, stride_pmh, stride_pms,
    stride_st, stride_sh,
    stride_ot, stride_oh, stride_od,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    r64 = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    LOG2E: tl.constexpr = 1.4426950408889634

    sink_val = tl.load(SINK_ptr + r64 * stride_st + h * stride_sh).to(tl.float32)
    m_tot = sink_val * LOG2E
    l_tot = tl.full([], 1.0, dtype=tl.float32)
    acc_tot = tl.zeros([HEAD_DIM], dtype=tl.float32)

    pm_base = PART_M_ptr + r64 * stride_pmr + h * stride_pmh
    pl_base = PART_L_ptr + r64 * stride_pmr + h * stride_pmh
    po_base = PART_OUT_ptr + r64 * stride_por + h * stride_poh

    for s in range(0, NUM_SPLITS):
        m_s = tl.load(pm_base + s * stride_pms)
        l_s = tl.load(pl_base + s * stride_pms)
        if l_s > 0.0:
            m_new = tl.maximum(m_tot, m_s)
            a_old = tl.math.exp2(m_tot - m_new)
            a_new = tl.math.exp2(m_s - m_new)
            po = tl.load(po_base + s * stride_pos + offs_d * stride_pod)
            acc_tot = acc_tot * a_old + po * a_new
            l_tot = l_tot * a_old + l_s * a_new
            m_tot = m_new

    out = (acc_tot / l_tot).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + r64 * stride_ot + h * stride_oh + offs_d * stride_od, out)


def paged_inkling_attention(
    q: torch.Tensor,              # [T, H_q, D] BF16
    rel_state: torch.Tensor,      # [T, H_q, 16] BF16
    rel_proj: torch.Tensor,       # [16, 1024] BF16
    sinks: torch.Tensor,          # [T, H_q] BF16/FP32
    key_cache: torch.Tensor,      # [num_blocks, block_size, H_kv, D] BF16
    value_cache: torch.Tensor,    # [num_blocks, block_size, H_kv, D] BF16
    query_start_loc: torch.Tensor,# [R+1] int32
    seq_lens: torch.Tensor,       # [R] int32
    block_table: torch.Tensor,    # [R, max_blocks] int32
    max_query_len: int,
    max_seq_len: int,
    scale: float,
    sliding_window: int | None = None,
    kv_start_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified high-speed CUDA-Graph-Safe Paged Triton Attention (Decode Split-K + Verify + Varlen Prefill)."""
    q = q.contiguous()
    sinks = sinks.contiguous()
    T, H_q, D = q.shape
    if T == 0:
        return q
    R = seq_lens.shape[0]
    block_size = key_cache.shape[1]
    H_kv = key_cache.shape[2]
    G = H_q // H_kv
    out = torch.empty_like(q)

    # ---- Fast Path 1: Pure Batched Decode (max_query_len == 1, G == 3, 100% CUDA-Graph-Safe!) ----
    if max_query_len == 1 and R == T and G == 3 and kv_start_pos is None:
        rel_logits = torch.matmul(rel_state, rel_proj).contiguous()
        # Fixed split count independent of max_seq_len -> 100% bit-identical Eager vs CUDA Graph!
        if sliding_window is not None:
            num_splits = 1
        else:
            num_splits = 16 if R <= 8 else (8 if R <= 32 else 4)

        part_out = torch.empty((R, H_q, num_splits, D), dtype=torch.float32, device=q.device)
        part_m = torch.empty((R, H_q, num_splits), dtype=torch.float32, device=q.device)
        part_l = torch.empty((R, H_q, num_splits), dtype=torch.float32, device=q.device)

        BLOCK_N = min(block_size, 32)
        _paged_inkling_decode_splitk_kernel[(R, H_kv, num_splits)](
            q, key_cache, value_cache, rel_logits, seq_lens, block_table,
            part_out, part_m, part_l,
            q.stride(0), q.stride(1), q.stride(2),
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3),
            rel_logits.stride(0), rel_logits.stride(1), rel_logits.stride(2),
            block_table.stride(0), block_table.stride(1),
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            block_table.shape[1],
            scale,
            NUM_SPLITS=num_splits,
            HEAD_DIM=D,
            REL_EXTENT=1024,
            BLOCK_SIZE=block_size,
            WINDOW=sliding_window if sliding_window is not None else 0,
            IS_SWA=sliding_window is not None,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        _paged_inkling_decode_reduce_kernel[(R, H_q)](
            part_out, part_m, part_l, sinks, out,
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            sinks.stride(0), sinks.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            NUM_SPLITS=num_splits,
            HEAD_DIM=D,
            num_warps=4,
        )
        return out

    # ---- Fast Path 2: DFlash Verify (max_query_len <= 16 -> BLOCK_M=16!) & Varlen Prefill (BLOCK_M=64) ----
    BLOCK_M = 16 if max_query_len <= 16 else 64
    BLOCK_N = min(block_size, 64)
    has_kv_start = kv_start_pos is not None
    kv_start_arg = kv_start_pos if has_kv_start else seq_lens
    max_num_blocks_per_seq = block_table.shape[1]

    def _launch_prefill(
        q_sub, rl_sub, s_sub, o_sub, qloc_sub, seqs_sub, bt_sub, kv_st_sub,
        r_count, max_ql, q_slice_off,
    ):
        grid = (triton.cdiv(max_ql, BLOCK_M), r_count * H_q)
        _paged_inkling_prefill_kernel[grid](
            q_sub, key_cache, value_cache, rl_sub, s_sub, o_sub,
            qloc_sub, seqs_sub, bt_sub, kv_st_sub,
            q_sub.stride(0), q_sub.stride(1), q_sub.stride(2),
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3),
            rl_sub.stride(0), rl_sub.stride(1), rl_sub.stride(2),
            s_sub.stride(0), s_sub.stride(1),
            o_sub.stride(0), o_sub.stride(1), o_sub.stride(2),
            bt_sub.stride(0), bt_sub.stride(1),
            max_num_blocks_per_seq,
            scale,
            q_slice_off,
            H_q=H_q,
            G=G,
            HEAD_DIM=D,
            REL_EXTENT=1024,
            BLOCK_SIZE=block_size,
            WINDOW=sliding_window if sliding_window is not None else 0,
            IS_SWA=sliding_window is not None,
            HAS_KV_START=has_kv_start,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=3,
        )

    chunk_cap = 16384
    if T <= chunk_cap:
        # 100% CUDA-Graph-Safe path (ZERO .tolist(), ZERO host sync!)
        rel_logits = torch.matmul(rel_state, rel_proj).contiguous()
        _launch_prefill(q, rel_logits, sinks, out, query_start_loc, seq_lens, block_table, kv_start_arg, R, max_query_len, 0)
        return out

    # Prefill-only chunked rel_logits path for >16K tokens (never runs inside CUDA Graph!)
    qloc_list = query_start_loc.tolist()
    r_i = 0
    while r_i < R:
        qs = qloc_list[r_i]
        qe = qloc_list[r_i + 1]
        L_r = qe - qs
        if L_r > chunk_cap:
            for s in range(0, L_r, chunk_cap):
                e = min(s + chunk_cap, L_r)
                L_c = e - s
                rl_c = torch.matmul(rel_state[qs + s : qs + e], rel_proj).contiguous()
                qloc_c = torch.tensor([0, L_c], dtype=torch.int32, device=q.device)
                q_slice_off = L_c - L_r + s
                _launch_prefill(
                    q[qs + s : qs + e], rl_c, sinks[qs + s : qs + e], out[qs + s : qs + e],
                    qloc_c, seq_lens[r_i : r_i + 1], block_table[r_i : r_i + 1],
                    kv_start_arg[r_i : r_i + 1], 1, L_c, q_slice_off,
                )
            r_i += 1
        else:
            r_j = r_i + 1
            while r_j < R and (qloc_list[r_j + 1] - qs) <= chunk_cap:
                r_j += 1
            t0, t1 = qs, qloc_list[r_j]
            rl_grp = torch.matmul(rel_state[t0:t1], rel_proj).contiguous()
            qloc_grp = query_start_loc[r_i : r_j + 1] - t0
            max_ql_grp = max(qloc_list[k + 1] - qloc_list[k] for k in range(r_i, r_j))
            _launch_prefill(
                q[t0:t1], rl_grp, sinks[t0:t1], out[t0:t1],
                qloc_grp, seq_lens[r_i:r_j], block_table[r_i:r_j],
                kv_start_arg[r_i:r_j], r_j - r_i, max_ql_grp, 0,
            )
            r_i = r_j
    return out


# ==============================================================================
# 4. vLLM V1/V2 Custom AttentionBackend (UNIFORM_BATCH FULL CUDA Graph!)
# ==============================================================================

@dataclass
class InklingAttentionMetadata:
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor | None
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    is_prefilling: torch.Tensor | None = None


class InklingAttentionMetadataBuilder(AttentionMetadataBuilder[InklingAttentionMetadata]):
    # UNIFORM_BATCH enables FULL_DECODE_ONLY CUDA Graphs for BOTH q_len=1 Decode AND q_len=8 DFlash Verify!
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int | None = 1
    supports_update_block_table: bool = False

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingAttentionMetadata:
        del common_prefix_len, fast_build
        cm = common_attn_metadata
        return InklingAttentionMetadata(
            num_reqs=cm.num_reqs,
            num_actual_tokens=cm.num_actual_tokens,
            max_query_len=cm.max_query_len,
            max_seq_len=cm.max_seq_len,
            query_start_loc=cm.query_start_loc,
            query_start_loc_cpu=cm.query_start_loc_cpu,
            seq_lens=cm.seq_lens,
            seq_lens_cpu=cm.seq_lens_cpu_upper_bound,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            is_prefilling=cm.is_prefilling,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> InklingAttentionMetadata:
        return self.build(0, common_attn_metadata)


class InklingAttentionImpl(AttentionImpl):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError("InklingAttentionLayer invokes paged_inkling_attention directly.")


class InklingAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16, torch.float32]
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_name() -> str:
        return "INKLING_TRITON"

    @staticmethod
    def get_impl_cls() -> type[InklingAttentionImpl]:
        return InklingAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[InklingAttentionMetadataBuilder]:
        return InklingAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        return block_size is None or (block_size % 16 == 0)

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == 128

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


# ==============================================================================
# 5. CUDA-Graph-Safe & Spec-Rollback-Aware SConv Backend & Metadata Builder
# ==============================================================================

@dataclass
class InklingSConvMetadata:
    num_reqs: int
    state_indices: torch.Tensor         # [num_reqs] int32 (persistent GPU buffer)
    num_accepted_tokens: torch.Tensor   # [num_reqs] int32 (persistent GPU buffer)
    is_spec_verify: torch.Tensor        # [num_reqs] bool  (persistent GPU buffer)


class InklingSConvMetadataBuilder(ShortConvAttentionMetadataBuilder):
    """Lightweight persistent-buffer SConv metadata builder supporting FULL CUDA Graphs & DFlash 2 rollback.

    Inherits from ShortConvAttentionMetadataBuilder so MambaHybridModelState automatically supplies
    `num_accepted_tokens` (GPU tensor) and `num_decode_draft_tokens_cpu` (CPU tensor) on every step.
    """

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int = 1
    supports_update_block_table: bool = False
    needs_causal_conv1d_metadata: bool = False

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        max_reqs = max(
            int(vllm_config.scheduler_config.max_num_seqs),
            int(vllm_config.compilation_config.max_cudagraph_capture_size or 0),
            64,
        )
        self._max_reqs = max_reqs
        self._state_indices_buf = torch.full(
            (max_reqs,), NULL_BLOCK_ID, dtype=torch.int32, device=device
        )
        self._num_accepted_buf = torch.ones(
            (max_reqs,), dtype=torch.int32, device=device
        )
        self._is_spec_buf = torch.zeros(
            (max_reqs,), dtype=torch.bool, device=device
        )

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> InklingSConvMetadata:
        del common_prefix_len, fast_build, kwargs
        cm = common_attn_metadata
        R = cm.num_reqs
        bt = cm.block_table_tensor
        sidx = bt[:R, 0] if bt.ndim > 1 else bt[:R]
        self._state_indices_buf[:R].copy_(sidx, non_blocking=True)

        if self.use_spec_decode and num_accepted_tokens is not None:
            n_acc = min(R, num_accepted_tokens.shape[0])
            self._num_accepted_buf[:n_acc].copy_(num_accepted_tokens[:n_acc], non_blocking=True)
            if n_acc < R:
                self._num_accepted_buf[n_acc:R].fill_(1)
        else:
            self._num_accepted_buf[:R].fill_(1)

        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:
            # Rows with draft tokens (> 0) are speculative verify rows; store full history for rollback.
            n_d = min(R, num_decode_draft_tokens_cpu.shape[0])
            is_spec_cpu = num_decode_draft_tokens_cpu[:n_d] > 0
            self._is_spec_buf[:n_d].copy_(is_spec_cpu, non_blocking=True)
            if n_d < R:
                self._is_spec_buf[n_d:R].fill_(False)
        else:
            self._is_spec_buf[:R].fill_(False)

        return InklingSConvMetadata(
            num_reqs=R,
            state_indices=self._state_indices_buf[:R],
            num_accepted_tokens=self._num_accepted_buf[:R],
            is_spec_verify=self._is_spec_buf[:R],
        )

    def build_for_cudagraph_capture(  # type: ignore[override]
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> InklingSConvMetadata:
        cm = common_attn_metadata
        R = cm.num_reqs
        bt = cm.block_table_tensor
        sidx = bt[:R, 0] if bt.ndim > 1 else bt[:R]
        self._state_indices_buf[:R].copy_(sidx, non_blocking=True)
        self._num_accepted_buf[:R].fill_(1)
        # During capture, uniform decode with q_len > 1 corresponds to speculative verify
        is_spec = self.use_spec_decode and (cm.max_query_len > 1)
        self._is_spec_buf[:R].fill_(is_spec)
        return InklingSConvMetadata(
            num_reqs=R,
            state_indices=self._state_indices_buf[:R],
            num_accepted_tokens=self._num_accepted_buf[:R],
            is_spec_verify=self._is_spec_buf[:R],
        )


class InklingSConvBackend(ShortConvAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "INKLING_SCONV_ATTN"

    @staticmethod
    def get_builder_cls() -> type[InklingSConvMetadataBuilder]:
        return InklingSConvMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class InklingAttentionLayer(nn.Module, AttentionLayerBase):
    """Lightweight AttentionLayerBase registering a single Inkling KV cache (SWA or Full) with vLLM V1/V2."""

    supports_dcp: bool = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        sliding_window: int | None = None,
    ):
        super().__init__()
        self.prefix = prefix
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.sliding_window = sliding_window
        self.attn_type = AttentionType.DECODER
        self.kv_cache: torch.Tensor = torch.tensor([])
        self.key_cache: torch.Tensor | None = None
        self.value_cache: torch.Tensor | None = None
        self.impl = InklingAttentionImpl()

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate Inkling layer prefix: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = kv_cache
        if kv_cache.ndim == 4 and kv_cache.shape[-1] == 2 * self.head_size:
            kv_nhd = kv_cache.transpose(1, 2)
            self.key_cache, self.value_cache = kv_nhd.split(self.head_size, dim=-1)
        elif kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        else:
            raise RuntimeError(f"Unexpected kv_cache shape for {self.prefix}: {tuple(kv_cache.shape)}")

    def get_attn_backend(self) -> type[AttentionBackend]:
        return InklingAttentionBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        block_size = vllm_config.cache_config.block_size
        if self.sliding_window is not None:
            return SlidingWindowSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                dtype=torch.bfloat16,
                sliding_window=self.sliding_window,
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            dtype=torch.bfloat16,
        )


class InklingVisitSConvState(nn.Module, MambaBase):
    """Managed BF16 SConv state container inside vLLM's unified block pool.

    Non-spec mode (num_spec=0): 1 container per visit holding
      ((3, 2304), (3, 2304), (3, 1024), (3, 1024)) = 39,936 B (<= 64 KiB page!).
    Spec mode (num_spec=K, e.g. K=7 for DFlash 2): uniform single-tensor slots of shape
      ((3 + K, 2304),) = 46,080 B (<= 64 KiB page, ZERO block-size inflation, ZERO extra spec blocks!):
      - slot 'attn': [10, 2304]
      - slot 'mlp':  [10, 2304]
      - slot 'kv':   [10, 2304] (k in [:, :, :1024], v in [:, :, 1024:2048])
    """

    supports_dcp: bool = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        hidden_size: int = 2304,
        kv_dim: int = 1024,
        single_slot_spec: bool = False,
        state_len: int = 3,
    ):
        super().__init__()
        self.prefix = prefix
        self.hidden_size = hidden_size
        self.kv_dim = kv_dim
        self.single_slot_spec = single_slot_spec
        self.state_len = state_len
        self.kv_cache: tuple[torch.Tensor, ...] = ()

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate Inkling SConv prefix: {prefix}")
        static_ctx[prefix] = self

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        if self.single_slot_spec:
            return ((self.state_len, self.hidden_size),)
        return (
            (self.state_len, self.hidden_size),
            (self.state_len, self.hidden_size),
            (self.state_len, self.kv_dim),
            (self.state_len, self.kv_dim),
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        if self.single_slot_spec:
            return (torch.bfloat16,)
        return (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[AttentionBackend]:
        return InklingSConvBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        mamba_block_size = (
            vllm_config.cache_config.mamba_block_size
            or vllm_config.model_config.max_model_len
        )
        page_size_padded = vllm_config.cache_config.mamba_page_size_padded
        return MambaSpec(
            shapes=self.get_state_shape(),
            dtypes=self.get_state_dtype(),
            block_size=mamba_block_size,
            page_size_padded=page_size_padded,
            mamba_type=self.mamba_type,
            tp_replicated=self.is_kv_cache_tp_replicated,
            mamba_cache_mode="none",
            # All 3+K rollback slots live inside our single 46 KiB page -> 0 extra speculative blocks needed!
            num_speculative_blocks=0,
        )
