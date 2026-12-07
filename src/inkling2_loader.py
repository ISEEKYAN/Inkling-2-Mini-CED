"""Self-contained GPU loader for official Thinking Machines Inkling-2-Mini / varloop checkpoints.

Enforces exact loading contracts:
1. Direct TML raw safetensors key mapping (skips model.visual.* and mtp.*).
2. Exact GPU dequantization:
   - Layers 0..19 experts: NVFP4 (uint8 low/high E2M1 nibbles * E4M3 block-16 scale * (amax / outer_scale_denominator)).
   - Layers 20..23 experts: MXFP8 (float8_e4m3fn * 2**(ue8m0_scale - 127), block-32).
   - w13_weight row-interleaved gate (0::2) / up (1::2) de-interleaved into [gate, up].
3. Unembed truncated strictly to [:unpadded_vocab_size] (= 200,058).
4. Static vs dynamic SConv kernel orientations preserved cleanly (static: [C, 4], dynamic: [4, C]).
5. FP32 mandatory params (attn_res queries, cross_pass queries, router weight/bias, message gate forget/gain) kept in FP32.
6. Strict zero-missing / zero-orphan key verification for all text backbone tensors.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

# Exact E2M1 FP4 lookup table for 4-bit codes 0..15 (sign bit = bit 3)
_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@dataclass
class Inkling2Config:
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    unpadded_vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    swa_num_attention_heads: int
    swa_num_key_value_heads: int
    swa_head_dim: int
    sliding_window_size: int
    local_layer_ids: tuple[int, ...]
    d_rel: int
    rel_extent: int
    log_scaling_n_floor: float
    log_scaling_alpha: float
    rms_norm_eps: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    sconv_kernel_size: int
    final_logit_softcapping: float
    n_layers_per_attn_res_block: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    mlp_gate_softcap: float
    mlp_up_softcap: float
    route_scale: float
    loop_core_start: int
    loop_core_end: int
    loop_num_passes: int
    loop_gate_rank: int
    is_varloop: bool
    eos_token_id: int

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "Inkling2Config":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tc = raw["text_config"]
        lc = tc["loop_config"]
        return cls(
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            vocab_size=int(tc["vocab_size"]),
            unpadded_vocab_size=int(tc["unpadded_vocab_size"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            swa_num_attention_heads=int(tc.get("swa_num_attention_heads", tc["num_attention_heads"])),
            swa_num_key_value_heads=int(tc.get("swa_num_key_value_heads", tc["num_key_value_heads"])),
            swa_head_dim=int(tc.get("swa_head_dim", tc["head_dim"])),
            sliding_window_size=int(tc["sliding_window_size"]),
            local_layer_ids=tuple(int(i) for i in tc["local_layer_ids"]),
            d_rel=int(tc["d_rel"]),
            rel_extent=int(tc["rel_extent"]),
            log_scaling_n_floor=float(tc["log_scaling_n_floor"]),
            log_scaling_alpha=float(tc["log_scaling_alpha"]),
            rms_norm_eps=float(tc["rms_norm_eps"]),
            qk_l2_clip_threshold=float(tc["qk_l2_clip_threshold"]),
            rel_l2_clip_threshold=float(tc["rel_l2_clip_threshold"]),
            sconv_kernel_size=int(tc["sconv_kernel_size"]),
            final_logit_softcapping=float(tc["final_logit_softcapping"]),
            n_layers_per_attn_res_block=int(tc["n_layers_per_attn_res_block"]),
            n_routed_experts=int(tc["n_routed_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            intermediate_size=int(tc["intermediate_size"]),
            mlp_gate_softcap=float(tc["mlp_gate_softcap"]),
            mlp_up_softcap=float(tc["mlp_up_softcap"]),
            route_scale=float(tc["route_scale"]),
            loop_core_start=int(lc["core_start"]),
            loop_core_end=int(lc["core_end"]),
            loop_num_passes=int(lc["num_passes"]),
            loop_gate_rank=int(lc["gate_rank"]),
            is_varloop=bool(lc.get("is_varloop", False)),
            eos_token_id=int(raw.get("eos_token_id", 200006)),
        )

    @property
    def is_local(self) -> tuple[bool, ...]:
        s = set(self.local_layer_ids)
        return tuple(i in s for i in range(self.num_hidden_layers))

    @property
    def full_layer_ids(self) -> tuple[int, ...]:
        s = set(self.local_layer_ids)
        return tuple(i for i in range(self.num_hidden_layers) if i not in s)


def _dequant_nvfp4_gpu(
    packed_u8: torch.Tensor,
    scale_e4m3: torch.Tensor,
    amax_f32: torch.Tensor,
    denom_f32: torch.Tensor,
    e2m1_lut: torch.Tensor,
    deinterleave_w13: bool,
) -> torch.Tensor:
    """Dequantize [E, N, K/2] uint8 NVFP4 expert weights to BF16 [E, N, K] on GPU."""
    # Process in expert chunks to cap transient FP32 memory (~128 MB peak)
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
            # Row-interleaved gate (0::2) / up (1::2) -> concatenated [gate, up]
            half = N // 2
            out[start:end, :half, :] = w[:, 0::2, :]
            out[start:end, half:, :] = w[:, 1::2, :]
        else:
            out[start:end] = w
    return out


def _dequant_mxfp8_gpu(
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


def load_inkling2_weights(
    model_dir: str | Path,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> tuple[Inkling2Config, dict[str, Any]]:
    """Load and dequantize official Inkling-2-Mini text backbone into a structured GPU dict.

    Returns (config, weights_dict) where weights_dict has:
      - global tensors (embed, embed_norm, norm, unembed[:200058], attn_res_*, cross_pass_*)
      - layers: list of 24 per-layer dicts (all weights in canonical BF16/FP32 dtypes)
    """
    t0 = time.time()
    model_dir = Path(model_dir)
    cfg = Inkling2Config.from_dir(model_dir)
    dev = torch.device(device)

    # Parse hf_quant_config.json to verify per-tensor quant scheme
    quant_map: dict[str, str] = {}
    hq_path = model_dir / "hf_quant_config.json"
    if hq_path.is_file():
        hq = json.loads(hq_path.read_text(encoding="utf-8"))
        for grp in hq["model"]["parameter_groups"]:
            wt = grp.get("weight_transform", "cast")
            for tname in grp.get("tensors", []):
                quant_map[tname] = wt

    st_path = model_dir / "model-00001-of-00001.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint file: {st_path}")

    e2m1_lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=dev)
    consumed: set[str] = set()

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        all_keys = set(f.keys())
        text_keys = {
            k for k in all_keys
            if not k.startswith(("model.visual.", "model.vision_tower.", "mtp.", "nextn_predict."))
        }

        def get(key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
            if key not in all_keys:
                raise KeyError(f"Missing expected tensor: {key}")
            consumed.add(key)
            t = f.get_tensor(key).to(device=dev, non_blocking=False)
            if dtype is not None:
                t = t.to(dtype)
            return t

        def load_expert_weight(base_key: str, deinterleave_w13: bool) -> torch.Tensor:
            scheme = quant_map.get(base_key, "cast")
            w_raw = get(base_key)
            if scheme == "nvfp4_nearest":
                scale = get(base_key + "_scale")
                amax = get(base_key + "_amax")
                denom = get(base_key + "_outer_scale_denominator")
                w = _dequant_nvfp4_gpu(w_raw, scale, amax, denom, e2m1_lut, deinterleave_w13)
                del w_raw, scale, amax, denom
                return w
            elif scheme == "mxfp8_nearest":
                scale = get(base_key + "_scale")
                w = _dequant_mxfp8_gpu(w_raw, scale, deinterleave_w13)
                del w_raw, scale
                return w
            else:
                w = w_raw.to(torch.bfloat16)
                if deinterleave_w13:
                    half = w.shape[1] // 2
                    w = torch.cat([w[:, 0::2, :], w[:, 1::2, :]], dim=1).contiguous()
                return w

        weights: dict[str, Any] = {}
        weights["embed"] = get("model.llm.embed.weight", torch.bfloat16)
        weights["embed_norm"] = get("model.llm.embed_norm.weight", torch.bfloat16)
        weights["norm"] = get("model.llm.norm.weight", torch.bfloat16)
        unembed_full = get("model.llm.unembed.weight", torch.bfloat16)
        assert unembed_full.shape == (cfg.vocab_size, cfg.hidden_size), unembed_full.shape
        weights["unembed"] = unembed_full[: cfg.unpadded_vocab_size].contiguous()
        del unembed_full

        # Attention Residual queries (strictly FP32)
        weights["attn_res_output_query"] = get("model.llm.attn_res.output_query", torch.float32)
        weights["attn_res_attn_queries"] = [
            get(f"model.llm.attn_res.attn_queries.{i}", torch.float32)
            for i in range(cfg.num_hidden_layers - 1)
        ]
        weights["attn_res_mlp_queries"] = [
            get(f"model.llm.attn_res.mlp_queries.{i}", torch.float32)
            for i in range(cfg.num_hidden_layers)
        ]

        # Cross-pass message queries (strictly FP32, interleaved per loop layer)
        # queries[2*l] = Q, queries[2*l+1] = MLP; kv_queries[2*l] = K, kv_queries[2*l+1] = V
        cp_qm = get("model.llm.middle_cycle_cross_pass_queries", torch.float32)
        cp_kv = get("model.llm.middle_cycle_cross_pass_kv_queries", torch.float32)
        num_loop = cfg.loop_core_end - cfg.loop_core_start
        assert cp_qm.shape == (2 * num_loop, cfg.hidden_size), cp_qm.shape
        assert cp_kv.shape == (2 * num_loop, cfg.hidden_size), cp_kv.shape
        weights["cross_pass_q_queries"] = [cp_qm[2 * l].clone() for l in range(num_loop)]
        weights["cross_pass_mlp_queries"] = [cp_qm[2 * l + 1].clone() for l in range(num_loop)]
        weights["cross_pass_k_queries"] = [cp_kv[2 * l].clone() for l in range(num_loop)]
        weights["cross_pass_v_queries"] = [cp_kv[2 * l + 1].clone() for l in range(num_loop)]
        del cp_qm, cp_kv

        is_local = cfg.is_local
        layers: list[dict[str, Any]] = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.llm.layers.{i}"
            ld: dict[str, Any] = {"layer_idx": i, "is_local": is_local[i]}

            # Attention linear weights (BF16)
            ld["wq"] = get(f"{p}.attn.wq_du.weight", torch.bfloat16)
            ld["wk"] = get(f"{p}.attn.wk_dv.weight", torch.bfloat16)
            ld["wv"] = get(f"{p}.attn.wv_dv.weight", torch.bfloat16)
            ld["wo"] = get(f"{p}.attn.wo_ud.weight", torch.bfloat16)
            ld["gate_attn"] = get(f"{p}.attn.gate_attn.weight", torch.bfloat16)
            ld["wr"] = get(f"{p}.attn.wr_du.weight", torch.bfloat16)
            ld["rel_proj"] = get(f"{p}.attn.rel_logits_proj.proj", torch.bfloat16)
            ld["sink_proj"] = get(f"{p}.attn.attn_sink_proj.weight", torch.bfloat16)
            ld["q_clip_scale"] = get(f"{p}.attn.q_l2_clip.scale", torch.float32)
            ld["rel_clip_scale"] = get(f"{p}.attn.rel_l2_clip.scale", torch.float32)

            if is_local[i]:
                ld["attn_norm"] = get(f"{p}.attn_norm.weight", torch.bfloat16)
                ld["k_sconv_w"] = get(f"{p}.attn.k_sconv.weight", torch.float32).squeeze(1).contiguous()
                ld["v_sconv_w"] = get(f"{p}.attn.v_sconv.weight", torch.float32).squeeze(1).contiguous()
            else:
                ld["q_input_norm"] = get(f"{p}.q_input_norm.weight", torch.bfloat16)
                ld["k_input_norm"] = get(f"{p}.k_input_norm.weight", torch.bfloat16)
                ld["v_input_norm"] = get(f"{p}.v_input_norm.weight", torch.bfloat16)
                ld["k_sconv_static"] = get(f"{p}.attn.k_sconv.static_w", torch.float32).contiguous()
                ld["k_sconv_proj"] = get(f"{p}.attn.k_sconv.weight_proj", torch.bfloat16)
                ld["v_sconv_static"] = get(f"{p}.attn.v_sconv.static_w", torch.float32).contiguous()
                ld["v_sconv_proj"] = get(f"{p}.attn.v_sconv.weight_proj", torch.bfloat16)

            # Sublayer SConv (static, [hidden_size, k]) & MLP norm
            ld["attn_sconv_w"] = get(f"{p}.attn_sconv.weight", torch.float32).squeeze(1).contiguous()
            ld["mlp_sconv_w"] = get(f"{p}.mlp_sconv.weight", torch.float32).squeeze(1).contiguous()
            ld["mlp_norm"] = get(f"{p}.mlp_norm.weight", torch.bfloat16)

            # MoE router (strictly FP32) & experts (dequantized BF16)
            ld["router_w"] = get(f"{p}.mlp.gate.weight", torch.float32)
            ld["router_bias"] = get(f"{p}.mlp.gate.bias", torch.float32)
            ld["w13"] = load_expert_weight(f"{p}.mlp.experts.w13_weight", deinterleave_w13=True)
            ld["w2"] = load_expert_weight(f"{p}.mlp.experts.w2_weight", deinterleave_w13=False)

            # Cross-pass message gates for loop core layers (forget/gain strictly FP32)
            if cfg.loop_core_start <= i < cfg.loop_core_end:
                ctrls = {}
                for cname in ("attn", "k", "v", "mlp"):
                    ctrls[cname] = {
                        "down": get(f"{p}.controllers.{cname}.down_weight", torch.bfloat16),
                        "forget": get(f"{p}.controllers.{cname}.forget_weight", torch.float32),
                        "gain": get(f"{p}.controllers.{cname}.gain_weight", torch.float32),
                    }
                ld["controllers"] = ctrls

            layers.append(ld)

        weights["layers"] = layers

    unconsumed = sorted(text_keys - consumed)
    if unconsumed:
        raise RuntimeError(f"Unconsumed text backbone tensors ({len(unconsumed)}): {unconsumed[:10]}")

    if verbose:
        alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
        print(
            f"[inkling2_loader] Loaded {model_dir.name} ({len(consumed)} tensors, 0 unconsumed) "
            f"in {time.time() - t0:.2f}s | GPU alloc: {alloc_gb:.2f} GiB",
            flush=True,
        )
    return cfg, weights
