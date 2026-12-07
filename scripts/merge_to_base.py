#!/usr/bin/env python3
"""Self-contained standalone merger: fuses `Inkling-2-Mini-CED-LoRA` into `thinkingmachines/Inkling-2-Mini` (BF16).

Zero repository dependencies (requires only `torch` and `safetensors`):
- Dequantizes official Inkling-2-Mini NVFP4/MXFP8 experts to BF16 on GPU/CPU.
- Losslessly merges Pass-1 Attention LoRAs (L5..L23), all 19 MoE LoRA layers (128 experts each),
  updated 44 loop MessageGates, and cross-pass queries into standard BF16 safetensors shards (~4 GB each).
- Writes NoPE-MLA (`r=1536`), default `4x1536` Looped-CED cold heads (`dual_epilogue.*`), bundled
  Compact Cold `4x1024` head (`mrl36_cold.*`), Pass 2/3 Attention LoRAs, and canonical RHT signs into
  `ced_extras.safetensors` (329 MiB BF16), ready for direct BF16 serving or EXL3 quantization.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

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


def merge_lora_to_base(base_model_dir: Path, lora_pkg_dir: Path, out_bf16_dir: Path) -> None:
    if not (lora_pkg_dir / "ced_config.json").is_file():
        raise FileNotFoundError(
            f"Missing ced_config.json in --lora-dir={lora_pkg_dir}. "
            "Pass the path to the Inkling-2-Mini-CED-LoRA folder."
        )
    out_bf16_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg, w = load_inkling2_weights(base_model_dir, device=device, verbose=True)

    ced_cfg = json.loads((lora_pkg_dir / "ced_config.json").read_text(encoding="utf-8"))
    ced_sd = load_file(str(lora_pkg_dir / "ced_adapter.safetensors"), device=str(device))
    moe_sd = load_file(str(lora_pkg_dir / "moe_lora.safetensors"), device=str(device))

    attn_r = int(ced_cfg["attn_lora_rank"])
    attn_alpha = ced_cfg.get("attn_lora_alpha")
    attn_scale = float(attn_r if attn_alpha is None else attn_alpha) / attn_r
    moe_r = int(ced_cfg["moe_lora_rank"])
    moe_alpha = ced_cfg.get("moe_lora_alpha")
    moe_scale = float(moe_r if moe_alpha is None else moe_alpha) / moe_r

    # 1. Merge Pass-0 (Pass 1) Attention LoRAs into base weights
    proj_map = {"q": "wq", "o": "wo", "gate": "gate_attn", "wr": "wr", "k": "wk", "v": "wv"}
    for li in range(cfg.num_hidden_layers):
        ld = w["layers"][li]
        for pname, wname in proj_map.items():
            ka, kb = f"pass_attn_loras.{li}_p0.{pname}.A", f"pass_attn_loras.{li}_p0.{pname}.B"
            if ka in ced_sd and kb in ced_sd:
                delta = (ced_sd[kb].float() @ ced_sd[ka].float()) * attn_scale
                ld[wname] = (ld[wname].float() + delta).to(torch.bfloat16).contiguous()

    # 2. Merge all 19 MoE LoRA layers into base [E=128, N, K] w13/w2 weights
    for li in range(cfg.num_hidden_layers):
        ka13 = f"{li}.experts.lora.w13_A"
        if ka13 in moe_sd:
            ld = w["layers"][li]
            d13 = torch.bmm(moe_sd[ka13].float(), moe_sd[f"{li}.experts.lora.w13_B"].float()) * moe_scale
            d2 = torch.bmm(moe_sd[f"{li}.experts.lora.w2_A"].float(), moe_sd[f"{li}.experts.lora.w2_B"].float()) * moe_scale
            ld["w13"] = (ld["w13"].float() + d13.transpose(1, 2)).to(torch.bfloat16).contiguous()
            ld["w2"] = (ld["w2"].float() + d2.transpose(1, 2)).to(torch.bfloat16).contiguous()

    # 3. Overwrite updated 44 MessageGates directly into base weights
    num_loop = cfg.loop_core_end - cfg.loop_core_start
    for l_idx in range(num_loop):
        li = cfg.loop_core_start + l_idx
        for cname in ("attn", "k", "v", "mlp"):
            kd = f"msg_gates.{l_idx}_{cname}.down"
            if kd in ced_sd:
                w["layers"][li]["controllers"][cname]["down"] = ced_sd[kd].to(torch.bfloat16)
                w["layers"][li]["controllers"][cname]["forget"] = ced_sd[f"msg_gates.{l_idx}_{cname}.forget"].float()
                w["layers"][li]["controllers"][cname]["gain"] = ced_sd[f"msg_gates.{l_idx}_{cname}.gain"].float()

    # 4. Emit ced_extras.safetensors (NoPE-MLA + 4x1536 & 4x1024 cold heads + Pass 2/3 Attn LoRAs + RHT signs)
    extras = {
        k: v.cpu().contiguous()
        for k, v in ced_sd.items()
        if k.startswith(("mla.", "dual_epilogue.", "mrl36_cold.", "bridge.", "prefix_proj.", "rht_signs.", "cp_"))
        or ("_p1." in k)
        or ("_p2." in k)
    }
    save_file(extras, str(out_bf16_dir / "ced_extras.safetensors"))
    shutil.copy2(lora_pkg_dir / "ced_config.json", out_bf16_dir / "ced_config.json")
    for fname in ("chat_template.jinja", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        sf = base_model_dir / fname
        if sf.is_file():
            shutil.copy2(sf, out_bf16_dir / fname)

    cfg_raw = json.loads((base_model_dir / "config.json").read_text(encoding="utf-8"))
    for k in ("vision_config", "quantization_config", "mtp_config"):
        cfg_raw.pop(k, None)
    if "text_config" in cfg_raw and isinstance(cfg_raw["text_config"], dict):
        cfg_raw["text_config"].pop("num_nextn_predict_layers", None)
    (out_bf16_dir / "config.json").write_text(json.dumps(cfg_raw, indent=2), encoding="utf-8")

    # 5. Save merged BF16 base weights in ~4 GB safetensors shards
    weight_map: dict[str, str] = {}
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 1
    max_shard_bytes = 4 * (1024**3)

    def add_t(name: str, t: torch.Tensor) -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        tc = t.detach().cpu().contiguous()
        nb = tc.numel() * tc.element_size()
        if cur_bytes + nb > max_shard_bytes and cur_shard:
            sname = f"model-{shard_idx:05d}.safetensors"
            save_file(cur_shard, str(out_bf16_dir / sname))
            for kn in cur_shard:
                weight_map[kn] = sname
            cur_shard = {}
            cur_bytes = 0
            shard_idx += 1
        cur_shard[name] = tc
        cur_bytes += nb

    add_t("model.llm.embed.weight", w["embed"])
    add_t("model.llm.embed_norm.weight", w["embed_norm"])
    add_t("model.llm.norm.weight", w["norm"])
    unembed_full = torch.zeros((cfg.vocab_size, cfg.hidden_size), dtype=w["unembed"].dtype)
    unembed_full[: w["unembed"].shape[0]] = w["unembed"].cpu()
    add_t("model.llm.unembed.weight", unembed_full)
    del unembed_full
    add_t("model.llm.attn_res.output_query", w["attn_res_output_query"])
    for i, q in enumerate(w["attn_res_attn_queries"]):
        add_t(f"model.llm.attn_res.attn_queries.{i}", q)
    for i, q in enumerate(w["attn_res_mlp_queries"]):
        add_t(f"model.llm.attn_res.mlp_queries.{i}", q)

    cp_qm = torch.zeros((2 * num_loop, cfg.hidden_size), dtype=torch.float32)
    cp_kv = torch.zeros((2 * num_loop, cfg.hidden_size), dtype=torch.float32)
    for l_idx in range(num_loop):
        cp_qm[2 * l_idx] = (ced_sd[f"cp_q.{l_idx}"] if f"cp_q.{l_idx}" in ced_sd else w["cross_pass_q_queries"][l_idx]).float().cpu()
        cp_qm[2 * l_idx + 1] = (ced_sd[f"cp_mlp.{l_idx}"] if f"cp_mlp.{l_idx}" in ced_sd else w["cross_pass_mlp_queries"][l_idx]).float().cpu()
        cp_kv[2 * l_idx] = (ced_sd[f"cp_k.{l_idx}"] if f"cp_k.{l_idx}" in ced_sd else w["cross_pass_k_queries"][l_idx]).float().cpu()
        cp_kv[2 * l_idx + 1] = (ced_sd[f"cp_v.{l_idx}"] if f"cp_v.{l_idx}" in ced_sd else w["cross_pass_v_queries"][l_idx]).float().cpu()
    add_t("model.llm.middle_cycle_cross_pass_queries", cp_qm)
    add_t("model.llm.middle_cycle_cross_pass_kv_queries", cp_kv)

    for i, ld in enumerate(w["layers"]):
        p = f"model.llm.layers.{i}"
        add_t(f"{p}.attn.wq_du.weight", ld["wq"])
        add_t(f"{p}.attn.wk_dv.weight", ld["wk"])
        add_t(f"{p}.attn.wv_dv.weight", ld["wv"])
        add_t(f"{p}.attn.wo_ud.weight", ld["wo"])
        add_t(f"{p}.attn.gate_attn.weight", ld["gate_attn"])
        add_t(f"{p}.attn.wr_du.weight", ld["wr"])
        add_t(f"{p}.attn.rel_logits_proj.proj", ld["rel_proj"])
        add_t(f"{p}.attn.attn_sink_proj.weight", ld["sink_proj"])
        add_t(f"{p}.attn.q_l2_clip.scale", ld["q_clip_scale"])
        add_t(f"{p}.attn.rel_l2_clip.scale", ld["rel_clip_scale"])
        if ld["is_local"]:
            add_t(f"{p}.attn_norm.weight", ld["attn_norm"])
            add_t(f"{p}.attn.k_sconv.weight", ld["k_sconv_w"].unsqueeze(1))
            add_t(f"{p}.attn.v_sconv.weight", ld["v_sconv_w"].unsqueeze(1))
        else:
            add_t(f"{p}.q_input_norm.weight", ld["q_input_norm"])
            add_t(f"{p}.k_input_norm.weight", ld["k_input_norm"])
            add_t(f"{p}.v_input_norm.weight", ld["v_input_norm"])
            add_t(f"{p}.attn.k_sconv.static_w", ld["k_sconv_static"])
            add_t(f"{p}.attn.k_sconv.weight_proj", ld["k_sconv_proj"])
            add_t(f"{p}.attn.v_sconv.static_w", ld["v_sconv_static"])
            add_t(f"{p}.attn.v_sconv.weight_proj", ld["v_sconv_proj"])
        add_t(f"{p}.attn_sconv.weight", ld["attn_sconv_w"].unsqueeze(1))
        add_t(f"{p}.mlp_sconv.weight", ld["mlp_sconv_w"].unsqueeze(1))
        add_t(f"{p}.mlp_norm.weight", ld["mlp_norm"])
        add_t(f"{p}.mlp.gate.weight", ld["router_w"])
        add_t(f"{p}.mlp.gate.bias", ld["router_bias"])
        E, two_I, _ = ld["w13"].shape
        half_I = two_I // 2
        for e in range(E):
            add_t(f"{p}.mlp.experts.{e}.gate_proj.weight", ld["w13"][e, :half_I, :])
            add_t(f"{p}.mlp.experts.{e}.up_proj.weight", ld["w13"][e, half_I:, :])
            add_t(f"{p}.mlp.experts.{e}.down_proj.weight", ld["w2"][e])
        if "controllers" in ld:
            for cname, ctrl in ld["controllers"].items():
                add_t(f"{p}.controllers.{cname}.down_weight", ctrl["down"])
                add_t(f"{p}.controllers.{cname}.forget_weight", ctrl["forget"])
                add_t(f"{p}.controllers.{cname}.gain_weight", ctrl["gain"])

    if cur_shard:
        sname = f"model-{shard_idx:05d}.safetensors"
        save_file(cur_shard, str(out_bf16_dir / sname))
        for kn in cur_shard:
            weight_map[kn] = sname

    (out_bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "pt"}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    print(f"[merge_to_base] DONE -> {out_bf16_dir} ({shard_idx} shards + ced_extras.safetensors)", flush=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    default_lora = str(here) if (here / "ced_config.json").is_file() else ""
    ap = argparse.ArgumentParser(description="Merge Inkling-2-Mini-CED-LoRA into official Inkling-2-Mini base weights (BF16)")
    ap.add_argument("--base-dir", "--base-model-dir", dest="base_dir", required=True, help="Path to official thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--lora-dir", default=default_lora, required=(not default_lora), help="Path to Inkling-2-Mini-CED-LoRA")
    ap.add_argument("--out-dir", required=True, help="Output directory for merged BF16 shards + ced_extras.safetensors")
    args = ap.parse_args()
    merge_lora_to_base(Path(args.base_dir), Path(args.lora_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
