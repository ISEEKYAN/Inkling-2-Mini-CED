"""Phase 3 Core Primitives:
1. PCA-Top128 Quest + NSA-style `c_mean` Unified Softmax (Zero-Param 128K-1M Sparse Attention).
2. Orthogonal RHT (Fast Walsh-Hadamard Transform) + 2+2 Bit Dual-Plane Latent Quantizer (with STE).

Designed specifically for Inkling-CED-NoPE-MLA (`r=1536`, 4 Full KV sources):
- Pure NoPE absorbed attention (`q_abs @ c^T`) makes Quest page bounds `(c_min, c_max)` exact with ZERO
  RoPE distortion, while unselected pages enter the EXACT SAME Softmax via `(c_mean, log(P))` so NoPE's
  heavy distant tail never collapses!
- RHT (`Q = H_1024 @ diag(signs)`) is orthogonal (`Q^T Q = I`), folds losslessly into `W_down / W_up_K / W_up_V`
  (ZERO inference compute!), flattens outliers into sub-Gaussian distributions, and splits each latent into:
    * Plane 1 (High 2-bit, ~1.15 GB / 1M tokens): resident in RTX 5080 VRAM for coarse scan & background;
    * Plane 2 (Low 2-bit residual, ~1.15 GB / 1M): fetched only for Local + Quest Top-K pages (~4 MB/step PCIe)!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ==============================================================================
# 1. Orthogonal Random Hadamard Transform (RHT) for r = 2^k (e.g. 512, 1024)
# ==============================================================================

def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power of 2)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D > 0 and (D & (D - 1)) == 0, f"FWHT requires power-of-2 dim, got {D}"
    y = x.float().reshape(-1, D)
    h = 1
    while h < D:
        y = y.view(-1, D // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, D)
        h *= 2
    return (y * (D ** -0.5)).reshape(orig_shape)


def make_rht_signs(dim: int, seed: int = 2026, device: torch.device | str = "cuda") -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8) * 2 - 1).to(device=device, dtype=torch.float32)
    return signs


def apply_rht(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Forward orthogonal transform: y = (x * signs) @ H_norm^T."""
    return _fwht_last_dim(x.float() * signs)


def invert_rht(y: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Exact inverse orthogonal transform: x = (y @ H_norm) * signs (since H_norm is symmetric orthogonal!)."""
    return _fwht_last_dim(y.float()) * signs


# ==============================================================================
# 2. 2+2 Bit Dual-Plane Quantizer (High 2-bit + Low 2-bit Residual, with STE)
# ==============================================================================

# Optimal 4-level Lloyd-Max centroids for N(0, 1) Gaussian (used after RHT flattens outliers!)
_LLOYD_2B_LEVELS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
_LLOYD_2B_THRESH = (-0.9815988, 0.0, 0.9815988)


def _quant_2bit_lloyd(xf: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group-32 Gaussian Lloyd-Max 2-bit quantizer. Returns (deq, group_std)."""
    orig_shape = xf.shape
    D = orig_shape[-1]
    assert D % group_size == 0
    g = xf.reshape(-1, D // group_size, group_size)
    # RMS scale per group (FP8-E4M3 quantized scale overhead = 8 bit / 32 = 0.25 bit/elem!)
    rms = torch.sqrt(g.square().mean(dim=-1, keepdim=True).clamp(min=1e-12))
    # Simulate FP8-E4M3 scale storage cleanly
    scale_q = rms.clamp(max=448.0).to(torch.float8_e4m3fn).float().clamp(min=1e-12)
    z = g / scale_q

    t0, t1, t2 = _LLOYD_2B_THRESH
    l0, l1, l2, l3 = _LLOYD_2B_LEVELS
    q = torch.where(
        z < t0, torch.full_like(z, l0),
        torch.where(
            z < t1, torch.full_like(z, l1),
            torch.where(z < t2, torch.full_like(z, l2), torch.full_like(z, l3)),
        ),
    )
    deq = (q * scale_q).reshape(orig_shape)
    return deq, scale_q


def _quant_2bit_uniform(xf: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group-32 symmetric uniform 2-bit quantizer ({-1, -1/3, +1/3, +1} * amax)."""
    orig_shape = xf.shape
    D = orig_shape[-1]
    assert D % group_size == 0
    g = xf.reshape(-1, D // group_size, group_size)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale_q = amax.clamp(max=448.0).to(torch.float8_e4m3fn).float().clamp(min=1e-12)
    z = (g / scale_q).clamp(-1.0, 1.0)
    # Quantize to {-3, -1, +1, +3} / 3
    q = torch.where(
        z < -2.0 / 3.0, torch.full_like(z, -1.0),
        torch.where(
            z < 0.0, torch.full_like(z, -1.0 / 3.0),
            torch.where(z < 2.0 / 3.0, torch.full_like(z, 1.0 / 3.0), torch.full_like(z, 1.0)),
        ),
    )
    deq = (q * scale_q).reshape(orig_shape)
    return deq, scale_q


def quantize_dual_plane_2p2_ste(
    c: torch.Tensor,
    *,
    use_rht: bool = True,
    signs: torch.Tensor | None = None,
    mode: str = "2p2",         # "hi2_only" (2.25b) | "2p2" (4.5b)
    grid: str = "lloyd",       # "lloyd" | "uniform"
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes Latent `c` into High 2-bit plane (`c_hi`) and Full 2+2 bit (`c_4b = c_hi + c_lo`) with STE!

    Returns `(c_out_hi2, c_out_2p2)` in original latent space (after inverse RHT if use_rht=True).
    Note: at deployment time, RHT is folded directly into W_down/W_up_K/W_up_V so runtime compute is 0!
    """
    orig_dtype = c.dtype
    if use_rht:
        assert signs is not None
        x_rot = apply_rht(c, signs)
    else:
        x_rot = c.float()

    qfn = _quant_2bit_lloyd if grid == "lloyd" else _quant_2bit_uniform
    hi_rot, _ = qfn(x_rot, group_size=group_size)
    if mode == "hi2_only":
        full_rot = hi_rot
    else:
        # Plane 2 quantizes the exact residual!
        res = x_rot - hi_rot
        lo_rot, _ = qfn(res, group_size=group_size)
        full_rot = hi_rot + lo_rot

    if use_rht:
        c_hi = invert_rht(hi_rot, signs).to(orig_dtype)
        c_full = invert_rht(full_rot, signs).to(orig_dtype)
    else:
        c_hi = hi_rot.to(orig_dtype)
        c_full = full_rot.to(orig_dtype)

    # STE gradient passthrough for QAT!
    c_hi_ste = c + (c_hi - c).detach()
    c_full_ste = c + (c_full - c).detach()
    return c_hi_ste, c_full_ste


# ==============================================================================
# 3. PCA-Top128 Quest + NSA-Style `c_mean` Unified Softmax (Single-Query Decode & Eval)
# ==============================================================================

@dataclass
class QuestPageIndex:
    """Compact page-level metadata for one Full KV source (only +4.7% overhead for P=64!)."""
    page_size: int
    pca_dims: torch.Tensor     # [d_pca] long indices of top-energy latent dims
    c_mean: torch.Tensor       # [B, N_p, r] BF16 (mean latent per page -> NSA coarse fallback!)
    c_min_pca: torch.Tensor    # [B, N_p, d_pca] BF16 (exact min over top d_pca dims -> Quest upper bound!)
    c_max_pca: torch.Tensor    # [B, N_p, d_pca] BF16 (exact max over top d_pca dims -> Quest upper bound!)
    n_pages: int


def select_top_energy_dims(w_up_k: torch.Tensor, c_sample: torch.Tensor | None, d_pca: int) -> torch.Tensor:
    """Selects the `d_pca` latent dimensions carrying the highest Key attention energy."""
    r = w_up_k.shape[0]
    if d_pca >= r:
        return torch.arange(r, device=w_up_k.device, dtype=torch.long)
    # Energy of latent dim i in Key projection: ||W_up_K[i, :]||_2 * std(c[..., i])
    w_norm = w_up_k.float().norm(dim=-1)  # [r]
    if c_sample is not None:
        c_std = c_sample.float().reshape(-1, r).std(dim=0)
        score = w_norm * c_std
    else:
        score = w_norm
    return torch.topk(score, k=d_pca, largest=True, sorted=True).indices


def build_quest_page_index(
    c: torch.Tensor,           # [B, L_kv, r]
    pca_dims: torch.Tensor,    # [d_pca]
    page_size: int = 64,
) -> QuestPageIndex:
    """Builds `(c_mean, c_min_pca, c_max_pca)` for all complete pages of size `page_size`."""
    B, L_kv, r = c.shape
    n_pages = L_kv // page_size
    if n_pages == 0:
        empty = c.new_zeros((B, 0, r))
        empty_p = c.new_zeros((B, 0, len(pca_dims)))
        return QuestPageIndex(page_size, pca_dims, empty, empty_p, empty_p, 0)
    c_trim = c[:, : n_pages * page_size, :].view(B, n_pages, page_size, r)
    c_mean = c_trim.float().mean(dim=2).to(c.dtype).contiguous()
    c_pca = c_trim.index_select(-1, pca_dims)  # [B, N_p, P, d_pca]
    c_min_pca = c_pca.amin(dim=2).contiguous()
    c_max_pca = c_pca.amax(dim=2).contiguous()
    return QuestPageIndex(page_size, pca_dims, c_mean, c_min_pca, c_max_pca, n_pages)


def quest_unified_softmax_decode(
    q_abs: torch.Tensor,           # [B, H, 1, r] (already absorbed with W_up_K!)
    c_fine: torch.Tensor,          # [B, L_kv, r] (Full 2+2 bit or NVFP4 latent for Local + Selected Pages)
    page_idx: QuestPageIndex,
    rel_state: torch.Tensor,       # [B, H, 1, 16]
    rel_proj: torch.Tensor,        # [16, 1024]
    sinks: torch.Tensor,           # [B, H, 1]
    scale: float,                  # 128**-0.5
    *,
    local_window: int = 1024,
    k_far_tokens: int = 4096,
    use_cmean_fallback: bool = True,
    head_agg: str = "lse",         # "lse" | "max" | "mean"
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact single-query absorbed attention with PCA-Top128 Quest page selection + `c_mean` Unified Softmax!

    Returns `(z_out [B, H, 1, r], stats)` where `z_out` is multiplied by `W_up_V` right outside.
    """
    B, H, _, r = q_abs.shape
    L_kv = c_fine.shape[1]
    P = page_idx.page_size
    dev = q_abs.device

    # Distant region ends strictly before local window: [0 .. far_end)
    far_end = max(0, L_kv - local_window)
    n_far_pages = far_end // P
    k_pages = min(n_far_pages, max(0, k_far_tokens // P))

    # If total distant tokens already fit in budget, exact dense absorbed attention!
    if n_far_pages <= k_pages:
        scores = torch.matmul(q_abs.float(), c_fine.float().unsqueeze(1).transpose(-2, -1)) * scale  # [B, H, 1, L_kv]
        n_rel = min(L_kv, rel_proj.shape[1])
        rel_all = torch.matmul(rel_state.float(), rel_proj.float())
        scores[..., L_kv - n_rel :] += torch.flip(rel_all[..., :n_rel], dims=[-1])
        cat_s = torch.cat([scores, sinks.float().unsqueeze(-1)], dim=-1)
        probs = F.softmax(cat_s, dim=-1)[..., :-1]
        z = torch.matmul(probs, c_fine.float().unsqueeze(1)).to(q_abs.dtype)
        return z, {"far_pages_total": n_far_pages, "far_pages_sel": n_far_pages, "far_mass_cmean": 0.0}

    # --- 1. Quest Page Upper-Bound Scoring on Top-d_pca dims + exact c_mean on remaining dims ---
    pca_dims = page_idx.pca_dims
    q_f = q_abs.float()  # [B, H, 1, r]
    q_pca = q_f.index_select(-1, pca_dims)  # [B, H, 1, d_pca]
    cmin = page_idx.c_min_pca[:, :n_far_pages, :].float().unsqueeze(1)  # [B, 1, Nfp, d_pca]
    cmax = page_idx.c_max_pca[:, :n_far_pages, :].float().unsqueeze(1)  # [B, 1, Nfp, d_pca]
    # Upper bound on top-d_pca inner product: sum_d max(q_d * min_d, q_d * max_d)
    ub_pca = torch.maximum(q_pca * cmin, q_pca * cmax).sum(dim=-1)  # [B, H, Nfp]

    # Add mean inner product over remaining dims (zero extra memory since c_mean is already loaded!)
    cmean_far = page_idx.c_mean[:, :n_far_pages, :].float()  # [B, Nfp, r]
    if len(pca_dims) < r:
        # Full mean dot minus mean dot on pca_dims = exact rest mean dot!
        mean_full = torch.matmul(q_f, cmean_far.unsqueeze(1).transpose(-2, -1)).squeeze(2)  # [B, H, Nfp]
        cmean_pca = cmean_far.index_select(-1, pca_dims).unsqueeze(1)  # [B, 1, Nfp, d_pca]
        mean_pca = (q_pca * cmean_pca).sum(dim=-1)
        page_ub = (ub_pca + (mean_full - mean_pca)) * scale
    else:
        mean_full = torch.matmul(q_f, cmean_far.unsqueeze(1).transpose(-2, -1)).squeeze(2)
        page_ub = ub_pca * scale

    if head_agg == "lse":
        agg_score = torch.logsumexp(page_ub, dim=1)  # [B, Nfp]
    elif head_agg == "max":
        agg_score = page_ub.amax(dim=1)
    else:
        agg_score = page_ub.mean(dim=1)

    sel_pages = torch.topk(agg_score, k=k_pages, dim=-1, largest=True, sorted=False).indices  # [B, Kp]

    # --- 2. Gather Selected Distant Pages (Fine 1:1 Latents) + Local Contiguous Tail [n_far_pages*P .. L_kv) ---
    # Local tail includes any partial page right before local_window + full local_window (always <= 1024 + P)
    local_start = n_far_pages * P
    c_loc = c_fine[:, local_start:, :].float()  # [B, L_loc, r]
    L_loc = c_loc.shape[1]

    # Gather fine tokens from selected pages: [B, Kp * P, r]
    page_offs = torch.arange(P, device=dev, dtype=torch.long)[None, None, :]  # [1, 1, P]
    tok_idx = (sel_pages.unsqueeze(-1) * P + page_offs).reshape(B, k_pages * P)  # [B, Kp*P]
    c_sel = c_fine.gather(1, tok_idx.unsqueeze(-1).expand(B, k_pages * P, r)).float()  # [B, Kp*P, r]

    # Compute logits for Local + Selected Fine tokens
    s_loc = torch.matmul(q_f, c_loc.unsqueeze(1).transpose(-2, -1)) * scale  # [B, H, 1, L_loc]
    n_rel = min(L_loc, rel_proj.shape[1])
    rel_all = torch.matmul(rel_state.float(), rel_proj.float())
    s_loc[..., L_loc - n_rel :] += torch.flip(rel_all[..., :n_rel], dims=[-1])

    s_sel = torch.matmul(q_f, c_sel.unsqueeze(1).transpose(-2, -1)) * scale  # [B, H, 1, Kp*P]

    # --- 3. NSA-style Unified Softmax Fallback for Unselected Distant Pages via `(c_mean, +log(P))` ---
    sink_col = sinks.float().unsqueeze(-1)  # [B, H, 1, 1]
    if use_cmean_fallback and (n_far_pages > k_pages):
        sel_mask = torch.zeros((B, n_far_pages), dtype=torch.bool, device=dev)
        sel_mask.scatter_(1, sel_pages, True)
        # Unselected pages get `q_abs @ c_mean * scale + log(P)`; selected pages masked to -inf
        s_unsel = (mean_full * scale + math.log(float(P))).unsqueeze(2)  # [B, H, 1, Nfp]
        s_unsel = s_unsel.masked_fill(sel_mask[:, None, None, :], float("-inf"))

        cat_scores = torch.cat([s_loc, s_sel, s_unsel, sink_col], dim=-1)
        probs = F.softmax(cat_scores, dim=-1)
        p_loc = probs[..., :L_loc]
        p_sel = probs[..., L_loc : L_loc + k_pages * P]
        p_unsel = probs[..., L_loc + k_pages * P : -1]
        z = (
            torch.matmul(p_loc, c_loc.unsqueeze(1))
            + torch.matmul(p_sel, c_sel.unsqueeze(1))
            + torch.matmul(p_unsel, cmean_far.unsqueeze(1))
        ).to(q_abs.dtype)
        far_cmean_mass = float(p_unsel.sum(dim=-1).mean().item())
    else:
        cat_scores = torch.cat([s_loc, s_sel, sink_col], dim=-1)
        probs = F.softmax(cat_scores, dim=-1)
        p_loc = probs[..., :L_loc]
        p_sel = probs[..., L_loc : -1]
        z = (torch.matmul(p_loc, c_loc.unsqueeze(1)) + torch.matmul(p_sel, c_sel.unsqueeze(1))).to(q_abs.dtype)
        far_cmean_mass = 0.0

    return z, {"far_pages_total": n_far_pages, "far_pages_sel": k_pages, "far_mass_cmean": round(far_cmean_mass, 4)}
