"""36-Visit Compact Cold-Prefix Adapter (`4x1024`, `4x768`, `4x512` in ONE checkpoint!).

Operates strictly on the 4 cold sources produced by the 36-visit 2-Pass Real Epilogue on `[0 .. t_replay)`:
  - Source 0 (`c_5`,    1536d) -> serves Visit 5
  - Source 1 (`c_23`,   1536d) -> serves Visits 11, 23, 35
  - Source 2 (`c_29`,   1536d) -> serves Visits 17, 29, 41
  - Source 3 (`c_47_2p`,1536d) -> serves Visit 47 (computed via L18..L22 SWA + L23 K/V + ep_in_2p/ep_kv_ref_2p)

Each source is projected via a Block-Orthogonal Matryoshka RHT `[512-Hadamard | 256-Hadamard | 256-Hadamard]`
into a 1024d latent sliceable at runtime across 3 tiers `r_cur in {512, 768, 1024}` and quantized via NVFP4 or RHT 2-bit:
  - `4x1024`: 2.25 GiB / 1M (NVFP4, 14.2x vs BF16 / 4.0x vs Base NVFP4) | 1.13 GiB / 1M (2-bit, 28.4x vs BF16 / 8.0x vs Base NVFP4)
  - `4x768`:  1.69 GiB / 1M (NVFP4, 19.0x vs BF16 / 5.3x vs Base NVFP4) | 0.84 GiB / 1M (2-bit, 37.9x vs BF16 / 10.7x vs Base NVFP4)
  - `4x512`:  1.13 GiB / 1M (NVFP4, 28.4x vs BF16 / 8.0x vs Base NVFP4) | 0.56 GiB / 1M (2-bit, 56.9x vs BF16 / 16.0x vs Base NVFP4)

Strictly Cold-Prefix-Only (`[0 .. t_replay)` when `t_replay > 0`):
  - NEVER invoked when `t_replay == 0` -> 0.00000 bit drift on Phase-A short/medium reasoning!
  - All per-visit up-projections `w_up[v]` (`[1024, 1536]`) are strictly linear & absorbable into prefix queries/readouts
    at 0 extra KV cache bytes!
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from src.dual_epilogue_cold import ZeroInitLoRA, ZeroInitSwiGLU, ZeroInitSwiGLUProj

MRL36_TIERS: tuple[int, ...] = (512, 768, 1024)
MRL36_BLOCK_SIZES: tuple[int, ...] = (512, 256, 256)
MRL36_ALL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
MRL36_SRC_VISITS: tuple[tuple[int, ...], ...] = (
    (5,),
    (11, 23, 35),
    (17, 29, 41),
    (47,),
)
MRL36_VISIT_TO_SRC: dict[int, int] = {
    5: 0,
    11: 1, 23: 1, 35: 1,
    17: 2, 29: 2, 41: 2,
    47: 3,
}
MRL36_VISIT_TO_MLA: dict[int, int] = {
    5: 5,
    11: 11, 23: 11, 35: 11,
    17: 17, 29: 17, 41: 17,
    47: 47,
}


def make_mrl36_block_rht(seed: int = 202608, device: str | torch.device = "cuda") -> torch.Tensor:
    """Build exact 1024x1024 block-diagonal orthogonal RHT matrix: [512-Hadamard | 256-Hadamard | 256-Hadamard].

    Because each band is independently permuted, sign-flipped, and Walsh-Hadamard rotated, every prefix
    slice `R[:r, :r]` for `r in {512, 768, 1024}` is strictly orthogonal (`R_r^T R_r = I_r`), outlier-flattened,
    and isolates energy bands so small singular values keep dedicated quantization dynamic range!
    """
    R = torch.zeros((1024, 1024), dtype=torch.float32, device=device)
    offset = 0
    for bi, bsz in enumerate(MRL36_BLOCK_SIZES):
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


class Matryoshka36vColdAdapter(nn.Module):
    """3-Tier Matryoshka (`4x1024`, `4x768`, `4x512`) Cold-Prefix Adapter for 36-Visit 2-Pass Real Epilogue."""

    def __init__(
        self,
        hidden_size: int = 2304,
        mla_rank: int = 1536,
        max_rank: int = 1024,
        ep_in_rank: int = 128,
        kv_ref_hidden: int = 1024,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.mla_rank = mla_rank
        self.max_rank = max_rank
        self.ep_in_rank = ep_in_rank
        self.kv_ref_hidden = kv_ref_hidden

        # 2-Pass Real-Epilogue adapters (warm-started from Looped-CED dual_epilogue.ep_in_2p & ep_kv_ref_2p)
        self.ep_in_2p = ZeroInitLoRA(hidden_size, hidden_size, rank=ep_in_rank)
        self.ep_kv_ref_2p = ZeroInitSwiGLU(mla_rank, hidden=kv_ref_hidden)
        # Depth-35 Epilogue enrichment into c_1 (c_23) & c_2 (c_29) before compression (0 extra KV bytes!)
        self.c1_enrich_2p = ZeroInitSwiGLUProj(hidden_size, mla_rank, hidden=kv_ref_hidden)
        self.c2_enrich_2p = ZeroInitSwiGLUProj(hidden_size, mla_rank, hidden=kv_ref_hidden)

        # 4 source down-projections: [1536, 1024] -> sliced to [:, :r_cur] for r_cur in {512, 768, 1024}
        self.w_down = nn.ParameterList([
            nn.Parameter(torch.empty(mla_rank, max_rank, dtype=torch.bfloat16))
            for _ in range(4)
        ])
        for wd in self.w_down:
            nn.init.normal_(wd, std=0.02)

        # 8 per-visit linear up-projections: [1024, 1536] -> sliced to [:r_cur, :] back into Phase-A 1536d MLA space
        self.w_up = nn.ParameterDict({
            str(v): nn.Parameter(torch.empty(max_rank, mla_rank, dtype=torch.bfloat16))
            for v in MRL36_ALL_VISITS
        })
        for wu in self.w_up.values():
            nn.init.normal_(wu, std=0.02)

    def adapt_epilogue_input(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.ep_in_2p.A.dtype
        return x + self.ep_in_2p(x.to(dt)).to(x.dtype)

    def refine_c47(self, c47: torch.Tensor) -> torch.Tensor:
        dt = self.ep_kv_ref_2p.gate.weight.dtype
        return c47 + self.ep_kv_ref_2p(c47.to(dt)).to(c47.dtype)

    def enrich_c23(self, c23: torch.Tensor, x_ep: torch.Tensor) -> torch.Tensor:
        if not self.c1_enrich_2p.down.weight.any():
            return c23
        dt = self.c1_enrich_2p.gate.weight.dtype
        return c23 + self.c1_enrich_2p(x_ep.to(dt)).to(c23.dtype)

    def enrich_c29(self, c29: torch.Tensor, x_ep: torch.Tensor) -> torch.Tensor:
        if not self.c2_enrich_2p.down.weight.any():
            return c29
        dt = self.c2_enrich_2p.gate.weight.dtype
        return c29 + self.c2_enrich_2p(x_ep.to(dt)).to(c29.dtype)

    def compress_source(self, c_src: torch.Tensor, src_idx: int, r_cur: int) -> torch.Tensor:
        wd = self.w_down[src_idx][:, :r_cur]
        return torch.matmul(c_src.to(wd.dtype), wd).to(c_src.dtype)

    def decompress_visit(self, z_q: torch.Tensor, dst_visit: int) -> torch.Tensor:
        r_cur = z_q.shape[-1]
        wu = self.w_up[str(dst_visit)][:r_cur, :]
        return torch.matmul(z_q.to(wu.dtype), wu).to(z_q.dtype)

    def warmstart_epilogue(self, ep_sd: dict[str, torch.Tensor]) -> None:
        """Warm-start `ep_in_2p` and `ep_kv_ref_2p` from a Looped-CED adapter state dict."""
        ep_in_sd = {
            k[len("dual_epilogue.ep_in_2p."):]: v
            for k, v in ep_sd.items()
            if k.startswith("dual_epilogue.ep_in_2p.")
        }
        ep_ref_sd = {
            k[len("dual_epilogue.ep_kv_ref_2p."):]: v
            for k, v in ep_sd.items()
            if k.startswith("dual_epilogue.ep_kv_ref_2p.")
        }
        if not ep_in_sd or not ep_ref_sd:
            raise KeyError("Looped-CED adapter missing dual_epilogue.ep_in_2p or ep_kv_ref_2p keys")
        self.ep_in_2p.load_state_dict(ep_in_sd, strict=True)
        self.ep_kv_ref_2p.load_state_dict(ep_ref_sd, strict=True)

    @torch.no_grad()
    def init_closed_form_mrl(
        self,
        src_latents: dict[int, torch.Tensor],
        ep_sd: dict[str, torch.Tensor],
        seed: int = 202608,
    ) -> dict[int, dict[int, float]]:
        """Exact closed-form Block-RHT Matryoshka SVD initialization for all 4 sources and 8 visits.

        For each source s in {0,1,2,3}:
          - Compute exact eigenvectors V_1024 of C_s^T C_s / N sorted strictly descending by eigenvalue.
          - Multiply on the right by block-diagonal orthogonal R_mrl = [512-Hadamard | 256-Hadamard | 256-Hadamard].
          - Set w_down[s] = V_1024 @ R_mrl.
          - For each visit v served by source s, construct exact Looped-CED row-vector linear map
            M_v = I (for v in {5, 23, 29}) or M_v = I + A_v^T B_v^T (matching x + F.linear(F.linear(x, A_v), B_v)),
            and set w_up[v] = R_mrl^T @ V_1024^T @ M_v.
        This is simultaneously the exact OLS optimum on r=512, r=768, AND r=1024 with zero cross-tier interference!
        """
        var_kept: dict[int, dict[int, float]] = {}
        eye = torch.eye(self.mla_rank, dtype=torch.float32, device=self.w_down[0].device)

        for s in range(4):
            C = src_latents[s].to(device=eye.device, dtype=torch.float32)
            assert C.ndim == 2 and C.shape[1] == self.mla_rank, f"src {s}: expected [N, {self.mla_rank}], got {tuple(C.shape)}"
            cov = (C.T @ C) / float(max(1, C.shape[0]))
            eigvals, eigvecs = torch.linalg.eigh(cov)
            idx = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[idx].clamp(min=0.0)
            eigvecs = eigvecs[:, idx]

            tot_var = eigvals.sum().clamp(min=1e-12)
            var_kept[s] = {r: float((eigvals[:r].sum() / tot_var).item()) for r in MRL36_TIERS}

            V_1024 = eigvecs[:, :self.max_rank]  # [1536, 1024]
            R_mrl = make_mrl36_block_rht(seed=seed + s * 31, device=eye.device)  # [1024, 1024]

            wd = V_1024 @ R_mrl
            self.w_down[s].data.copy_(wd.to(self.w_down[s].dtype))

            for v in MRL36_SRC_VISITS[s]:
                M_v = eye.clone()
                ka = f"dual_epilogue.p2_proj.{v}.A"
                kb = f"dual_epilogue.p2_proj.{v}.B"
                if ka in ep_sd and kb in ep_sd:
                    A = ep_sd[ka].to(device=eye.device, dtype=torch.float32)  # [512, 1536]
                    B = ep_sd[kb].to(device=eye.device, dtype=torch.float32)  # [1536, 512]
                    # Row-vector convention: x -> x + F.linear(F.linear(x, A), B) = x @ (I + A^T B^T)
                    M_v = M_v + (A.T @ B.T)
                wu = R_mrl.T @ V_1024.T @ M_v
                self.w_up[str(v)].data.copy_(wu.to(self.w_up[str(v)].dtype))

        return var_kept
