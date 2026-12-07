"""vLLM Model Implementation for Inkling-2-Mini (Base) & Inkling-CED-MLA with FULL CUDA Graph + DFlash 2."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.sequence import IntermediateTensors

from .config import Inkling2HFConfig, Inkling2RuntimeConfig
from .ops import (
    _E2M1_TABLE,
    apply_message_gate_fg_2d,
    block_attn_residual_2d,
    dequant_mxfp8_gpu,
    dequant_nvfp4_gpu,
    dynamic_sconv_varlen,
    fused_fake_nvfp4,
    l2_clip,
    log_scale_2d,
    moe_forward_infer,
    rms_norm,
    softcap,
    static_sconv_varlen,
)
from .paged_attn import (
    InklingAttentionLayer,
    InklingAttentionMetadata,
    InklingSConvMetadata,
    InklingVisitSConvState,
    paged_inkling_attention,
    write_paged_kv,
)


class Inkling2EmbedTokens(nn.Module):
    """Shared Inkling-2-Mini normed token embedding (shared cleanly with DFlash 2 draft model)."""

    def __init__(self, vocab_size: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty((vocab_size, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.norm_weight = nn.Parameter(torch.empty((hidden_size,), dtype=torch.bfloat16), requires_grad=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return rms_norm(F.embedding(input_ids, self.weight), self.norm_weight, self.eps)


class Inkling2Model(nn.Module):
    """48-visit Inkling-2-Mini & Inkling-CED-MLA backbone with FULL CUDA Graph + DFlash 2 aux tap support."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__()
        self.vllm_config = vllm_config
        hf_cfg = vllm_config.model_config.hf_config
        if not isinstance(hf_cfg, Inkling2HFConfig):
            hf_cfg = Inkling2HFConfig(**hf_cfg.to_dict())
        self.hf_config = hf_cfg
        self.cfg: Inkling2RuntimeConfig = hf_cfg.to_runtime_config()
        self.is_ced: bool = self.cfg.is_ced
        self.w_replay: int = self.cfg.w_replay
        self.use_nvfp4_kv: bool = self.cfg.use_nvfp4_kv
        self.hybrid_decode_kv: bool = self.cfg.hybrid_decode_kv
        self.suffix_fp8_kv: bool = self.cfg.suffix_fp8_kv
        self.yoco_single_cache: bool = self.cfg.yoco_single_cache
        self.yoco_rank: int = int(os.environ.get("VLLM_INKLING_YOCO_RANK", str(self.cfg.yoco_rank)))
        self.yoco_quant: str = str(os.environ.get("VLLM_INKLING_YOCO_QUANT", self.cfg.yoco_quant))
        self.yoco_prefix: Any = None
        self.prefix_4src: Any = None
        self.p4_rank: int = int(os.environ.get("VLLM_INKLING_P4_RANK", "768"))
        self.p4_quant: str = str(os.environ.get("VLLM_INKLING_P4_QUANT", "nvfp4"))
        self.dual_epilogue: Any = None
        self.cold_passes: int = int(os.environ.get("VLLM_INKLING_COLD_PASSES", "2"))
        self.cold_quant: str = str(os.environ.get("VLLM_INKLING_COLD_QUANT", "nvfp4"))
        self.mrl36_cold: Any = None
        # Unified runtime selector when a single checkpoint bundles BOTH default 4x1536 (`dual_epilogue.*`)
        # and Compact Cold 4x1024 (`mrl36_cold.*`): VLLM_INKLING_COLD_DIM=1536|1024 (default 1536)
        _cold_dim_env = os.environ.get("VLLM_INKLING_COLD_DIM", "").strip()
        if _cold_dim_env:
            if _cold_dim_env not in ("1536", "1024"):
                raise ValueError(f"Unsupported VLLM_INKLING_COLD_DIM={_cold_dim_env!r}; expected '1536' or '1024'")
            self.cold_dim_req: int | None = int(_cold_dim_env)
        else:
            self.cold_dim_req = None
        self.mrl36_rank: int = 1024 if self.cold_dim_req == 1024 else int(os.environ.get("VLLM_INKLING_MRL36_RANK", "1024"))
        self.mrl36_quant: str = str(os.environ.get("VLLM_INKLING_MRL36_QUANT", self.cold_quant))
        self.max_num_batched_tokens: int = int(vllm_config.scheduler_config.max_num_batched_tokens)
        self.num_spec_tokens: int = int(vllm_config.num_speculative_tokens or 0)

        # Aux hidden state taps for DFlash 2 (configured via set_aux_hidden_state_layers)
        self.aux_tap_ids: tuple[int, ...] = ()

        c = self.cfg
        is_local = c.is_local
        self.visit_schedule: list[tuple[int, int, int, bool]] = []
        v = 0
        for i in range(c.loop_core_start):
            self.visit_schedule.append((v, i, 0, False))
            v += 1
        for p in range(c.loop_num_passes):
            for i in range(c.loop_core_start, c.loop_core_end):
                self.visit_schedule.append((v, i, p, p > 0))
                v += 1
        for i in range(c.loop_core_end, c.num_hidden_layers):
            self.visit_schedule.append((v, i, 0, False))
            v += 1
        assert len(self.visit_schedule) == 48

        # Shared normed embedding module (discovered by load_dflash_model via target_inner.embed_tokens!)
        self.embed_tokens = Inkling2EmbedTokens(c.vocab_size, c.hidden_size, c.rms_norm_eps)

        # Register vLLM AttentionLayerBase instances (layer indices 0..47)
        self.attn_layers = nn.ModuleDict()
        for visit, li, _p, _hm in self.visit_schedule:
            if is_local[li]:
                self.attn_layers[str(visit)] = InklingAttentionLayer(
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.layers.{visit}.attn",
                    num_heads=c.swa_num_attention_heads,
                    num_kv_heads=c.swa_num_key_value_heads,
                    head_size=c.swa_head_dim,
                    sliding_window=c.sliding_window_size,
                )
            else:
                if self.is_ced and (not self.hybrid_decode_kv) and visit in (23, 29, 35, 41):
                    continue
                self.attn_layers[str(visit)] = InklingAttentionLayer(
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.layers.{visit}.attn",
                    num_heads=c.num_attention_heads,
                    num_kv_heads=c.num_key_value_heads,
                    head_size=c.head_dim,
                    sliding_window=None,
                )

        # Register managed SConv state layers (indices 48..195 so DFlash 2 uses 200..204 cleanly!)
        # - Without spec decode (K=0): 1 layer per visit (39 KiB <= 64 KiB page)
        # - With spec decode (K>0, e.g. DFlash 2 K=7 -> state_len=10):
        #   3 uniform single-slot layers per visit ('attn', 'mlp', 'kv', each 46 KiB <= 64 KiB page!)
        kv_dim = c.num_key_value_heads * c.head_dim
        self.use_split_spec_sconv = self.num_spec_tokens > 0
        state_len = 3 + self.num_spec_tokens
        self.sconv_layers = nn.ModuleDict()
        next_idx = 48
        if self.use_split_spec_sconv:
            for visit in range(48):
                for tag in ("attn", "mlp", "kv"):
                    self.sconv_layers[f"{visit}_{tag}"] = InklingVisitSConvState(
                        vllm_config=vllm_config,
                        prefix=f"{prefix}.layers.{next_idx}.sconv",
                        hidden_size=c.hidden_size,
                        kv_dim=kv_dim,
                        single_slot_spec=True,
                        state_len=state_len,
                    )
                    next_idx += 1
        else:
            for visit in range(48):
                self.sconv_layers[str(visit)] = InklingVisitSConvState(
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.layers.{next_idx}.sconv",
                    hidden_size=c.hidden_size,
                    kv_dim=kv_dim,
                    single_slot_spec=False,
                    state_len=3,
                )
                next_idx += 1

        if self.is_ced:
            self.bridge_sconv_layer = InklingVisitSConvState(
                vllm_config=vllm_config,
                prefix=f"{prefix}.layers.{next_idx}.bridge_sconv",
                hidden_size=c.hidden_size,
                kv_dim=kv_dim,
                single_slot_spec=self.use_split_spec_sconv,
                state_len=state_len,
            )
        else:
            self.bridge_sconv_layer = None

        self._full_meta_layer_name = self.attn_layers["5"].prefix

        # Runtime GPU weights populated in load_all_weights()
        self.w: dict[str, Any] = {}
        self.ced_w_qrgs: dict[tuple[int, int], torch.Tensor] = {}
        self.ced_w_kv: dict[tuple[int, int], torch.Tensor] = {}
        self.ced_w_k: dict[tuple[int, int], torch.Tensor] = {}
        self.ced_w_v: dict[tuple[int, int], torch.Tensor] = {}
        self.ced_w_o: dict[tuple[int, int], torch.Tensor] = {}
        self.ced_mgate: dict[str, dict[str, torch.Tensor]] = {}
        self.ced_cp_q: list[torch.Tensor] = []
        self.ced_cp_mlp: list[torch.Tensor] = []
        self.ced_cp_k: dict[str, torch.Tensor] = {}
        self.ced_cp_v: dict[str, torch.Tensor] = {}
        self.ced_mla: dict[int, dict[str, torch.Tensor]] = {}
        self.ced_prefix_proj: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.ced_bridge: dict[str, Any] | None = None
        self.ced_full_loras: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}

    def load_all_weights(self, model_dir: str | Path, device: torch.device) -> None:
        t0 = time.time()
        model_dir = Path(model_dir)
        c = self.cfg

        quant_map: dict[str, str] = {}
        hq_path = model_dir / "inkling_quant_config.json"
        if not hq_path.is_file():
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

        e2m1_lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            all_keys = set(f.keys())

            def get(key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
                if key not in all_keys:
                    raise KeyError(f"Missing expected tensor: {key}")
                t = f.get_tensor(key).to(device=device, non_blocking=False)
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
                    w = dequant_nvfp4_gpu(w_raw, scale, amax, denom, e2m1_lut, deinterleave_w13)
                    del w_raw, scale, amax, denom
                    return w
                elif scheme == "mxfp8_nearest":
                    scale = get(base_key + "_scale")
                    w = dequant_mxfp8_gpu(w_raw, scale, deinterleave_w13)
                    del w_raw, scale
                    return w
                else:
                    w = w_raw.to(torch.bfloat16)
                    if deinterleave_w13:
                        half = w.shape[1] // 2
                        w = torch.cat([w[:, 0::2, :], w[:, 1::2, :]], dim=1).contiguous()
                    return w

            w: dict[str, Any] = {}
            embed_w = get("model.llm.embed.weight", torch.bfloat16)
            embed_norm_w = get("model.llm.embed_norm.weight", torch.bfloat16)
            self.embed_tokens.weight.data.copy_(embed_w)
            self.embed_tokens.norm_weight.data.copy_(embed_norm_w)
            w["embed"] = self.embed_tokens.weight.data
            w["embed_norm"] = self.embed_tokens.norm_weight.data
            del embed_w, embed_norm_w

            w["norm"] = get("model.llm.norm.weight", torch.bfloat16)
            unembed_full = get("model.llm.unembed.weight", torch.bfloat16)
            w["unembed"] = unembed_full[: c.unpadded_vocab_size].contiguous()
            del unembed_full

            w["attn_res_output_query"] = get("model.llm.attn_res.output_query", torch.float32)
            w["attn_res_attn_queries"] = [
                get(f"model.llm.attn_res.attn_queries.{i}", torch.float32)
                for i in range(c.num_hidden_layers - 1)
            ]
            w["attn_res_mlp_queries"] = [
                get(f"model.llm.attn_res.mlp_queries.{i}", torch.float32)
                for i in range(c.num_hidden_layers)
            ]

            cp_qm = get("model.llm.middle_cycle_cross_pass_queries", torch.float32)
            cp_kv = get("model.llm.middle_cycle_cross_pass_kv_queries", torch.float32)
            num_loop = c.loop_core_end - c.loop_core_start
            w["cross_pass_q_queries"] = [cp_qm[2 * l].clone() for l in range(num_loop)]
            w["cross_pass_mlp_queries"] = [cp_qm[2 * l + 1].clone() for l in range(num_loop)]
            w["cross_pass_k_queries"] = [cp_kv[2 * l].clone() for l in range(num_loop)]
            w["cross_pass_v_queries"] = [cp_kv[2 * l + 1].clone() for l in range(num_loop)]
            del cp_qm, cp_kv

            is_local = c.is_local
            layers: list[dict[str, Any]] = []
            for i in range(c.num_hidden_layers):
                p = f"model.llm.layers.{i}"
                ld: dict[str, Any] = {"layer_idx": i, "is_local": is_local[i]}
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

                ld["w_qrgs"] = torch.cat([ld["wq"], ld["wr"], ld["gate_attn"], ld["sink_proj"]], dim=0).contiguous()
                ld["w_kv"] = torch.cat([ld["wk"], ld["wv"]], dim=0).contiguous()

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

                ld["attn_sconv_w"] = get(f"{p}.attn_sconv.weight", torch.float32).squeeze(1).contiguous()
                ld["mlp_sconv_w"] = get(f"{p}.mlp_sconv.weight", torch.float32).squeeze(1).contiguous()
                ld["mlp_norm"] = get(f"{p}.mlp_norm.weight", torch.bfloat16)

                ld["router_w"] = get(f"{p}.mlp.gate.weight", torch.float32)
                ld["router_bias"] = get(f"{p}.mlp.gate.bias", torch.float32)
                w13 = load_expert_weight(f"{p}.mlp.experts.w13_weight", deinterleave_w13=True)
                w2 = load_expert_weight(f"{p}.mlp.experts.w2_weight", deinterleave_w13=False)
                ld["w13_t"] = w13.transpose(1, 2).contiguous()
                ld["w2_t"] = w2.transpose(1, 2).contiguous()
                del w13, w2

                if c.loop_core_start <= i < c.loop_core_end:
                    ctrls = {}
                    for cname in ("attn", "k", "v", "mlp"):
                        down = get(f"{p}.controllers.{cname}.down_weight", torch.bfloat16)
                        forget = get(f"{p}.controllers.{cname}.forget_weight", torch.float32)
                        gain = get(f"{p}.controllers.{cname}.gain_weight", torch.float32)
                        ctrls[cname] = {
                            "down": down,
                            "fg": torch.cat([forget, gain], dim=0).contiguous(),
                        }
                    ld["controllers"] = ctrls

                layers.append(ld)

            w["layers"] = layers
            self.w = w

        if self.is_ced:
            self._load_ced_overlay(model_dir, device)

        torch.cuda.empty_cache()
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        print(
            f"[vllm_inkling] Loaded {'CED-MLA' if self.is_ced else 'Base'} ({model_dir.name}) "
            f"in {time.time() - t0:.2f}s | NVFP4_KV={self.use_nvfp4_kv} | W_replay={self.w_replay} "
            f"| spec_k={self.num_spec_tokens} | GPU alloc={alloc_gb:.2f} GiB",
            flush=True,
        )

    def _load_ced_overlay(self, model_dir: Path, device: torch.device) -> None:
        c = self.cfg
        ced_cfg = c.ced_config
        adapter_path = Path(ced_cfg.get("adapter_path", model_dir / "latest_adapter.pt"))
        if not adapter_path.is_absolute():
            adapter_path = model_dir / adapter_path
        ckpt = torch.load(adapter_path, map_location="cpu", weights_only=False)
        sd: dict[str, torch.Tensor] = ckpt["adapter"]
        cargs = ckpt.get("args", {})

        mla_rank = int(cargs.get("mla_rank", ced_cfg.get("mla_rank", 1024)))
        attn_lora_r = int(cargs.get("attn_lora_rank", 0))
        attn_lora_alpha = cargs.get("attn_lora_alpha", None)
        attn_scale = (float(attn_lora_alpha) / attn_lora_r) if (attn_lora_r > 0 and attn_lora_alpha is not None) else 1.0
        lora_rank = int(cargs.get("lora_rank", 0))

        for v in (5, 11, 17, 47):
            entry: dict[str, torch.Tensor] = {
                "w_up_k": sd[f"mla.{v}.w_up_k"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "w_up_v": sd[f"mla.{v}.w_up_v"].to(device=device, dtype=torch.bfloat16).contiguous(),
            }
            if f"mla.{v}.w_down" in sd:
                entry["w_down"] = sd[f"mla.{v}.w_down"].to(device=device, dtype=torch.bfloat16).contiguous()
            self.ced_mla[v] = entry

        for pv in (23, 29, 35, 41):
            ka, kb = f"prefix_proj.{pv}.A", f"prefix_proj.{pv}.B"
            if ka in sd and kb in sd:
                self.ced_prefix_proj[pv] = (
                    sd[ka].to(device=device, dtype=torch.bfloat16).contiguous(),
                    sd[kb].to(device=device, dtype=torch.bfloat16).contiguous(),
                )

        if "yoco_prefix.w_down" in sd:
            from src.yoco_mrl import MatryoshkaYocoPrefix
            y_sd = {k[len("yoco_prefix."):]: v for k, v in sd.items() if k.startswith("yoco_prefix.")}
            yp = MatryoshkaYocoPrefix(in_dim=10752, max_rank=2048, kv_dim=c.num_key_value_heads * c.head_dim, swiglu_dim=1024, rms_eps=c.rms_norm_eps)
            yp.load_state_dict(y_sd, strict=True)
            self.yoco_prefix = yp.to(device=device).eval()
            self.yoco_single_cache = True
            print(f"[vllm_inkling] Loaded Matryoshka YOCO Single-Cache Prefix (rank={self.yoco_rank}, quant={self.yoco_quant})", flush=True)

        has_dual = "dual_epilogue.ep_in_1p.A" in sd
        has_mrl36 = "mrl36_cold.ep_in_2p.A" in sd
        # Mutually exclusive routing when BOTH heads exist in a unified release checkpoint:
        #   - Default (or VLLM_INKLING_COLD_DIM=1536): use default 4x1536 (`dual_epilogue`)
        #   - VLLM_INKLING_COLD_DIM=1024: use Compact Cold 4x1024 (`mrl36_cold`)
        use_mrl36 = has_mrl36 and ((not has_dual) or (self.cold_dim_req == 1024))
        use_dual = has_dual and (not use_mrl36)

        if use_dual:
            from src.dual_epilogue_cold import DualPassEpilogueColdAdapter
            de_sd = {k[len("dual_epilogue."):]: v for k, v in sd.items() if k.startswith("dual_epilogue.")}
            dem = DualPassEpilogueColdAdapter(
                hidden_size=c.hidden_size, mla_rank=mla_rank, ep_in_rank=128, proj_rank=512, kv_ref_hidden=1024
            )
            dem.load_state_dict(de_sd, strict=False)
            self.dual_epilogue = dem.to(device=device).eval()
            print(f"[vllm_inkling] Loaded Default 4x1536 Cold-Prefix Adapter (cold_passes={self.cold_passes}, quant={self.cold_quant})", flush=True)

        if use_mrl36:
            from src.mrl_36v_cold import Matryoshka36vColdAdapter
            m36_sd = {k[len("mrl36_cold."):]: v for k, v in sd.items() if k.startswith("mrl36_cold.")}
            m36 = Matryoshka36vColdAdapter(
                hidden_size=c.hidden_size, mla_rank=mla_rank, max_rank=1024, ep_in_rank=128, kv_ref_hidden=1024
            )
            m36.load_state_dict(m36_sd, strict=False)
            self.mrl36_cold = m36.to(device=device).eval()
            assert self.mrl36_rank == 1024, f"Invalid Compact Cold dim={self.mrl36_rank}"
            assert self.mrl36_quant in ("nvfp4", "2bit", "none"), f"Invalid cold quant={self.mrl36_quant}"
            print(
                f"[vllm_inkling] Loaded Compact Cold-Prefix Adapter "
                f"(4x{self.mrl36_rank}, quant={self.mrl36_quant})",
                flush=True,
            )

        if "bridge.kv_queries" in sd:
            self.ced_bridge = {
                "kv_queries": sd["bridge.kv_queries"].to(device=device, dtype=torch.float32).contiguous(),
                "k_norm": sd["bridge.k_norm"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "v_norm": sd["bridge.v_norm"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "w_bridge": sd["bridge.w_bridge"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "swiglu_gate_w": sd["bridge.swiglu_gate.weight"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "swiglu_up_w": sd["bridge.swiglu_up.weight"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "swiglu_down_w": sd["bridge.swiglu_down.weight"].to(device=device, dtype=torch.bfloat16).contiguous(),
                "conv_w": sd["bridge.conv_w"].to(device=device, dtype=torch.float32).contiguous() if "bridge.conv_w" in sd else None,
            }
        else:
            self.ced_bridge = None

        num_loop = c.loop_core_end - c.loop_core_start
        self.ced_cp_q = [sd[f"cp_q.{l}"].to(device=device, dtype=torch.float32).contiguous() for l in range(num_loop)]
        self.ced_cp_mlp = [sd[f"cp_mlp.{l}"].to(device=device, dtype=torch.float32).contiguous() for l in range(num_loop)]
        for l in range(num_loop):
            if f"cp_k.{l}" in sd:
                self.ced_cp_k[str(l)] = sd[f"cp_k.{l}"].to(device=device, dtype=torch.float32).contiguous()
            if f"cp_v.{l}" in sd:
                self.ced_cp_v[str(l)] = sd[f"cp_v.{l}"].to(device=device, dtype=torch.float32).contiguous()
            for cname in ("attn", "k", "v", "mlp"):
                k_down = f"msg_gates.{l}_{cname}.down"
                if k_down in sd:
                    down = sd[k_down].to(device=device, dtype=torch.bfloat16).contiguous()
                    forget = sd[f"msg_gates.{l}_{cname}.forget"].to(device=device, dtype=torch.float32)
                    gain = sd[f"msg_gates.{l}_{cname}.gain"].to(device=device, dtype=torch.float32)
                    self.ced_mgate[f"{l}_{cname}"] = {
                        "down": down,
                        "fg": torch.cat([forget, gain], dim=0).contiguous(),
                    }

        if lora_rank > 0:
            for v in (23, 29, 35, 41, 47):
                if f"full_loras.{v}.q.A" in sd:
                    bundle = {}
                    for pname in ("q", "o", "gate", "wr"):
                        A = sd[f"full_loras.{v}.{pname}.A"].to(device=device, dtype=torch.bfloat16).contiguous()
                        B = sd[f"full_loras.{v}.{pname}.B"].to(device=device, dtype=torch.bfloat16).contiguous()
                        bundle[pname] = (A, B, 64.0 / float(lora_rank))
                    self.ced_full_loras[v] = bundle

        proj_map = {"q": "wq", "o": "wo", "gate": "gate_attn", "wr": "wr", "k": "wk", "v": "wv"}
        n_pass_folded = 0
        for li in range(c.num_hidden_layers):
            ld = self.w["layers"][li]
            base = {
                "wq": sd[f"unfrozen_attn.{li}.wq"].to(device=device, dtype=torch.bfloat16) if f"unfrozen_attn.{li}.wq" in sd else ld["wq"],
                "wr": sd[f"unfrozen_attn.{li}.wr"].to(device=device, dtype=torch.bfloat16) if f"unfrozen_attn.{li}.wr" in sd else ld["wr"],
                "gate_attn": sd[f"unfrozen_attn.{li}.gate_attn"].to(device=device, dtype=torch.bfloat16) if f"unfrozen_attn.{li}.gate_attn" in sd else ld["gate_attn"],
                "wo": sd[f"unfrozen_attn.{li}.wo"].to(device=device, dtype=torch.bfloat16) if f"unfrozen_attn.{li}.wo" in sd else ld["wo"],
                "wk": sd[f"unfrozen_attn.{li}.wk"].to(device=device, dtype=torch.bfloat16) if f"unfrozen_attn.{li}.wk" in sd else ld["wk"],
                "wv": sd[f"unfrozen_attn.{li}.wv"].to(device=device, dtype=torch.bfloat16) if f"unfrozen_attn.{li}.wv" in sd else ld["wv"],
            }
            passes = (0, 1, 2) if (c.loop_core_start <= li < c.loop_core_end) else (0,)
            for p_idx in passes:
                ov = dict(base)
                folded_any = False
                for wname in ("wq", "wo", "gate_attn", "wr"):
                    pk = f"pass_attn.{li}_p{p_idx}.{wname}"
                    if pk in sd:
                        ov[wname] = sd[pk].to(device=device, dtype=torch.bfloat16)
                        folded_any = True
                for wname in ("wk", "wv"):
                    pk = f"pass_shared_kv.{li}.{wname}"
                    if pk in sd:
                        ov[wname] = sd[pk].to(device=device, dtype=torch.bfloat16)
                        folded_any = True
                for pname, wname in proj_map.items():
                    ka = f"pass_attn_loras.{li}_p{p_idx}.{pname}.A"
                    kb = f"pass_attn_loras.{li}_p{p_idx}.{pname}.B"
                    if ka in sd and kb in sd:
                        A = sd[ka].to(device=device, dtype=torch.float32)
                        B = sd[kb].to(device=device, dtype=torch.float32)
                        ov[wname] = (ov[wname].float() + (B @ A) * attn_scale).to(torch.bfloat16).contiguous()
                        folded_any = True
                if folded_any:
                    n_pass_folded += 1
                self.ced_w_qrgs[(li, p_idx)] = torch.cat([ov["wq"], ov["wr"], ov["gate_attn"], ld["sink_proj"]], dim=0).contiguous()
                self.ced_w_kv[(li, p_idx)] = torch.cat([ov["wk"], ov["wv"]], dim=0).contiguous()
                self.ced_w_k[(li, p_idx)] = ov["wk"].contiguous()
                self.ced_w_v[(li, p_idx)] = ov["wv"].contiguous()
                self.ced_w_o[(li, p_idx)] = ov["wo"].contiguous()

        moe_dir = Path(ced_cfg.get("experts_dir", adapter_path.parent))
        if not moe_dir.is_absolute():
            moe_dir = model_dir / moe_dir
        merged_shards = [moe_dir / f"merged_experts_ep{r}.pt" for r in range(4)]
        unmerged_shards = [moe_dir / f"latest_experts_ep{r}.pt" for r in range(4)]
        n_moe_merged = 0
        if all(p.is_file() and p.stat().st_size > 1_000_000 for p in merged_shards):
            shards = [torch.load(p, map_location="cpu", weights_only=False)["experts"] for p in merged_shards]
            for li in range(c.num_hidden_layers):
                k13, k2 = f"{li}.experts.w13_t", f"{li}.experts.w2_t"
                if k13 in shards[0]:
                    self.w["layers"][li]["w13_t"] = torch.cat([s[k13] for s in shards], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
                    self.w["layers"][li]["w2_t"] = torch.cat([s[k2] for s in shards], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
                    n_moe_merged += 1
            del shards
        elif all(p.is_file() for p in unmerged_shards):
            moe_r = int(cargs.get("moe_lora_rank", 0))
            moe_a = cargs.get("moe_lora_alpha", None)
            moe_scale = (float(moe_a) / moe_r) if (moe_r > 0 and moe_a is not None) else 1.0
            shards = [torch.load(p, map_location="cpu", weights_only=False)["experts"] for p in unmerged_shards]
            for li in range(c.num_hidden_layers):
                ka13 = f"{li}.experts.lora.w13_A"
                if ka13 in shards[0]:
                    ld = self.w["layers"][li]
                    w13 = ld["w13_t"]
                    w2 = ld["w2_t"]
                    e_loc = w13.shape[0] // 4
                    for r in range(4):
                        s0, s1 = r * e_loc, (r + 1) * e_loc
                        A13 = shards[r][f"{li}.experts.lora.w13_A"].to(device=device, dtype=torch.float32)
                        B13 = shards[r][f"{li}.experts.lora.w13_B"].to(device=device, dtype=torch.float32)
                        A2 = shards[r][f"{li}.experts.lora.w2_A"].to(device=device, dtype=torch.float32)
                        B2 = shards[r][f"{li}.experts.lora.w2_B"].to(device=device, dtype=torch.float32)
                        w13[s0:s1] = (w13[s0:s1].float() + torch.bmm(A13, B13) * moe_scale).to(torch.bfloat16)
                        w2[s0:s1] = (w2[s0:s1].float() + torch.bmm(A2, B2) * moe_scale).to(torch.bfloat16)
                    n_moe_merged += 1
            del shards

        if int(cargs.get("moe_lora_rank", 0)) > 0:
            assert n_moe_merged > 0, f"Expected CED MoE LoRA shards in {moe_dir}, got 0 merged layers!"
        print(
            f"[vllm_inkling] Folded CED overlay: mla_r={mla_rank} pass_attn={n_pass_folded} "
            f"moe_lora_layers={n_moe_merged} step={ckpt.get('step')}",
            flush=True,
        )

    def _get_sconv_slot_and_meta(
        self,
        sc_layer: InklingVisitSConvState,
        attn_md_dict: dict[str, Any] | None,
    ) -> tuple[InklingSConvMetadata | None, tuple[torch.Tensor, ...]]:
        sc_meta = attn_md_dict.get(sc_layer.prefix) if attn_md_dict else None
        return sc_meta, sc_layer.kv_cache

    def _run_bridge_2d(
        self,
        embed: torch.Tensor,
        out_5: torch.Tensor,
        out_11_p1: torch.Tensor,
        out_17_p1: torch.Tensor,
        attn_md_dict: dict[str, Any] | None,
        qloc: torch.Tensor | None,
        has_init: torch.Tensor | None,
        max_q_len: int,
    ) -> torch.Tensor:
        br = self.ced_bridge
        assert br is not None
        agg = block_attn_residual_2d([embed, out_5, out_11_p1], out_17_p1, br["kv_queries"], self.cfg.rms_norm_eps)
        hk = rms_norm(agg[:, 0, :], br["k_norm"], self.cfg.rms_norm_eps).to(torch.bfloat16)
        hv = rms_norm(agg[:, 1, :], br["v_norm"], self.cfg.rms_norm_eps).to(torch.bfloat16)
        feat = torch.cat([hk, hv], dim=-1)
        c_lat = torch.matmul(feat, br["w_bridge"])
        gate = F.silu(F.linear(feat, br["swiglu_gate_w"]))
        up = F.linear(feat, br["swiglu_up_w"])
        c_lat = c_lat + F.linear(gate * up, br["swiglu_down_w"])
        if br["conv_w"] is not None:
            st_buf = None
            br_meta = None
            if self.bridge_sconv_layer is not None and len(self.bridge_sconv_layer.kv_cache) >= 1:
                br_meta = attn_md_dict.get(self.bridge_sconv_layer.prefix) if attn_md_dict else None
                if self.use_split_spec_sconv:
                    st_buf = self.bridge_sconv_layer.kv_cache[0][:, :, : c_lat.shape[-1]]
                elif len(self.bridge_sconv_layer.kv_cache) >= 3:
                    st_buf = self.bridge_sconv_layer.kv_cache[2][:, :, : c_lat.shape[-1]]
            c_lat = static_sconv_varlen(
                c_lat, br["conv_w"], st_buf, qloc,
                br_meta.state_indices if br_meta is not None else None,
                has_init, max_q_len,
                num_accepted_tokens=br_meta.num_accepted_tokens if br_meta is not None else None,
                is_spec_verify=br_meta.is_spec_verify if br_meta is not None else None,
                out_scale=1.0,
            )
        if self.use_nvfp4_kv:
            c_lat = fused_fake_nvfp4(c_lat)
        return c_lat

    def _run_layer_2d(
        self,
        visit: int,
        layer_idx: int,
        pass_idx: int,
        has_msg: bool,
        x: torch.Tensor,
        blocks: list[torch.Tensor],
        positions: torch.Tensor,
        prev_block: torch.Tensor | None,
        prev_x: torch.Tensor | None,
        attn_md_dict: dict[str, Any] | None,
        R: int,
        num_actual: int,
        qloc: torch.Tensor | None,
        seq_lens: torch.Tensor | None,
        has_init: torch.Tensor | None,
        max_q_len: int,
        max_seq_len: int,
        dec_tok_idx: torch.Tensor | None = None,
        kv_start_pos: torch.Tensor | None = None,
        yoco_enc_kv_out: dict[int, torch.Tensor] | None = None,
        dual_c_out: dict[int, torch.Tensor] | None = None,
        cold_scratch_req_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        c = self.cfg
        w = self.w
        ld = w["layers"][layer_idx]
        is_local = ld["is_local"]
        T = x.shape[0]

        read_shared = False
        shared_src_visit = visit
        if self.is_ced and (not self.hybrid_decode_kv) and not is_local:
            if visit in (23, 35):
                read_shared, shared_src_visit = True, 11
            elif visit in (29, 41):
                read_shared, shared_src_visit = True, 17
            elif visit == 47:
                read_shared, shared_src_visit = True, 47

        attn_layer: InklingAttentionLayer = self.attn_layers[str(shared_src_visit)]
        attn_meta: InklingAttentionMetadata | None = (
            attn_md_dict.get(attn_layer.prefix) if attn_md_dict else None
        )
        if attn_meta is not None:
            block_table = attn_meta.block_table[cold_scratch_req_idx] if cold_scratch_req_idx is not None else attn_meta.block_table[:R]
        else:
            block_table = None
        slot_mapping = None
        if attn_meta is not None:
            sm = attn_meta.slot_mapping[:num_actual]
            slot_mapping = sm[dec_tok_idx] if (dec_tok_idx is not None and (is_local or self.hybrid_decode_kv)) else sm

        # Fetch per-slot SConv state buffers & their respective group metadata
        if cold_scratch_req_idx is not None:
            P_sc = int(cold_scratch_req_idx.shape[0])
            sc_idx_tmp = torch.arange(P_sc, dtype=torch.int32, device=x.device)
            class _ScratchMeta:
                state_indices = sc_idx_tmp
                num_accepted_tokens = None
                is_spec_verify = None
            sc_a_meta = sc_m_meta = sc_kv_meta = _ScratchMeta()
            attn_sc_buf = torch.zeros((P_sc, 3, c.hidden_size), dtype=x.dtype, device=x.device)
            mlp_sc_buf = torch.zeros((P_sc, 3, c.hidden_size), dtype=x.dtype, device=x.device)
            kv_dim_sc = (c.swa_num_key_value_heads * c.swa_head_dim) if is_local else (c.num_key_value_heads * c.head_dim)
            k_sc_buf = torch.zeros((P_sc, 3, kv_dim_sc), dtype=x.dtype, device=x.device)
            v_sc_buf = torch.zeros((P_sc, 3, kv_dim_sc), dtype=x.dtype, device=x.device)
        elif self.use_split_spec_sconv:
            sc_a_meta, sc_a_kv = self._get_sconv_slot_and_meta(self.sconv_layers[f"{visit}_attn"], attn_md_dict)
            sc_m_meta, sc_m_kv = self._get_sconv_slot_and_meta(self.sconv_layers[f"{visit}_mlp"], attn_md_dict)
            sc_kv_meta, sc_kv_kv = self._get_sconv_slot_and_meta(self.sconv_layers[f"{visit}_kv"], attn_md_dict)
            attn_sc_buf = sc_a_kv[0] if len(sc_a_kv) == 1 else None
            mlp_sc_buf = sc_m_kv[0] if len(sc_m_kv) == 1 else None
            kv_dim = c.num_key_value_heads * c.head_dim
            k_sc_buf = sc_kv_kv[0][:, :, :kv_dim] if len(sc_kv_kv) == 1 else None
            v_sc_buf = sc_kv_kv[0][:, :, kv_dim : 2 * kv_dim] if len(sc_kv_kv) == 1 else None
        else:
            sc_meta, sc_kv = self._get_sconv_slot_and_meta(self.sconv_layers[str(visit)], attn_md_dict)
            sc_a_meta = sc_m_meta = sc_kv_meta = sc_meta
            has_sc = len(sc_kv) == 4
            attn_sc_buf = sc_kv[0] if has_sc else None
            mlp_sc_buf = sc_kv[1] if has_sc else None
            k_sc_buf = sc_kv[2] if has_sc else None
            v_sc_buf = sc_kv[3] if has_sc else None

        # 1. Cross-pass messages
        msg_q = msg_k = msg_v = msg_mlp = None
        if has_msg:
            l_idx = layer_idx - c.loop_core_start
            if self.is_ced:
                if read_shared:
                    qs = torch.stack([self.ced_cp_q[l_idx], self.ced_cp_mlp[l_idx]], dim=0)
                    mo = block_attn_residual_2d([prev_block], prev_x, qs, c.rms_norm_eps)
                    msg_q, msg_mlp = mo[:, 0, :], mo[:, 1, :]
                else:
                    qs = torch.stack([
                        self.ced_cp_q[l_idx],
                        self.ced_cp_k[str(l_idx)],
                        self.ced_cp_v[str(l_idx)],
                        self.ced_cp_mlp[l_idx],
                    ], dim=0)
                    mo = block_attn_residual_2d([prev_block], prev_x, qs, c.rms_norm_eps)
                    msg_q, msg_k, msg_v, msg_mlp = mo[:, 0, :], mo[:, 1, :], mo[:, 2, :], mo[:, 3, :]
            else:
                qs = torch.stack([
                    w["cross_pass_q_queries"][l_idx],
                    w["cross_pass_k_queries"][l_idx],
                    w["cross_pass_v_queries"][l_idx],
                    w["cross_pass_mlp_queries"][l_idx],
                ], dim=0)
                mo = block_attn_residual_2d([prev_block], prev_x, qs, c.rms_norm_eps)
                msg_q, msg_k, msg_v, msg_mlp = mo[:, 0, :], mo[:, 1, :], mo[:, 2, :], mo[:, 3, :]

        # 2. Block Attention Residual + Message Gates + Input RMSNorms
        if layer_idx == 0:
            in_q = in_k = in_v = x
        else:
            agg = block_attn_residual_2d(blocks, x, w["attn_res_attn_queries"][layer_idx - 1], c.rms_norm_eps)
            if is_local:
                in_q = in_k = in_v = agg[:, 0, :]
            else:
                in_q, in_k, in_v = agg[:, 0, :], agg[:, 1, :], agg[:, 2, :]

        if has_msg:
            l_idx = layer_idx - c.loop_core_start
            if self.is_ced:
                ctrl_q = self.ced_mgate[f"{l_idx}_attn"]
                in_q = apply_message_gate_fg_2d(in_q, msg_q, ctrl_q["down"], ctrl_q["fg"], c.rms_norm_eps)
                if not read_shared:
                    ctrl_k = self.ced_mgate[f"{l_idx}_k"]
                    ctrl_v = self.ced_mgate[f"{l_idx}_v"]
                    in_k = apply_message_gate_fg_2d(in_k, msg_k, ctrl_k["down"], ctrl_k["fg"], c.rms_norm_eps)
                    in_v = apply_message_gate_fg_2d(in_v, msg_v, ctrl_v["down"], ctrl_v["fg"], c.rms_norm_eps)
            else:
                ctrls = ld["controllers"]
                in_q = apply_message_gate_fg_2d(in_q, msg_q, ctrls["attn"]["down"], ctrls["attn"]["fg"], c.rms_norm_eps)
                in_k = apply_message_gate_fg_2d(in_k, msg_k, ctrls["k"]["down"], ctrls["k"]["fg"], c.rms_norm_eps)
                in_v = apply_message_gate_fg_2d(in_v, msg_v, ctrls["v"]["down"], ctrls["v"]["fg"], c.rms_norm_eps)

        if is_local:
            qx = rms_norm(in_q, ld["attn_norm"], c.rms_norm_eps).to(x.dtype)
            kx = rms_norm(in_k, ld["attn_norm"], c.rms_norm_eps).to(x.dtype) if has_msg else qx
            vx = rms_norm(in_v, ld["attn_norm"], c.rms_norm_eps).to(x.dtype) if has_msg else qx
        else:
            qx = rms_norm(in_q, ld["q_input_norm"], c.rms_norm_eps).to(x.dtype)
            if not read_shared:
                kx = rms_norm(in_k, ld["k_input_norm"], c.rms_norm_eps).to(x.dtype)
                vx = rms_norm(in_v, ld["v_input_norm"], c.rms_norm_eps).to(x.dtype)

        # 3. Q, Rel, Gate, Sink projections
        heads = c.swa_num_attention_heads if is_local else c.num_attention_heads
        kv_heads = c.swa_num_key_value_heads if is_local else c.num_key_value_heads
        hd = c.swa_head_dim if is_local else c.head_dim
        q_dim, r_dim = heads * hd, heads * c.d_rel

        w_qrgs = self.ced_w_qrgs[(layer_idx, pass_idx)] if self.is_ced else ld["w_qrgs"]
        w_o = self.ced_w_o[(layer_idx, pass_idx)] if self.is_ced else ld["wo"]
        lora = self.ced_full_loras.get(visit) if self.is_ced else None

        q_lin, r_lin, g_lin, s_lin = F.linear(qx, w_qrgs).split([q_dim, r_dim, q_dim, heads], dim=-1)
        if lora is not None:
            for nm, target in (("q", "q"), ("wr", "r"), ("gate", "g")):
                A, B, sc = lora[nm]
                delta = F.linear(F.linear(qx, A), B) * sc
                if target == "q":
                    q_lin = q_lin + delta
                elif target == "r":
                    r_lin = r_lin + delta
                else:
                    g_lin = g_lin + delta

        q = l2_clip(q_lin.view(T, heads, hd), c.qk_l2_clip_threshold, ld["q_clip_scale"])
        rel_state = l2_clip(r_lin.view(T, heads, c.d_rel), c.rel_l2_clip_threshold, ld["rel_clip_scale"])
        if not is_local:
            q = log_scale_2d(q, positions, c.log_scaling_n_floor, c.log_scaling_alpha)
            rel_state = log_scale_2d(rel_state, positions, c.log_scaling_n_floor, c.log_scaling_alpha)

        # 4. K/V compute + SConv + MLA + NVFP4 + Paged KV Write
        if not read_shared:
            kv_sidx = sc_kv_meta.state_indices if sc_kv_meta is not None else None
            kv_acc = sc_kv_meta.num_accepted_tokens if sc_kv_meta is not None else None
            kv_spec = sc_kv_meta.is_spec_verify if sc_kv_meta is not None else None
            if is_local:
                if kx is vx:
                    w_kv = self.ced_w_kv[(layer_idx, pass_idx)] if self.is_ced else ld["w_kv"]
                    k_proj, v_proj = F.linear(kx, w_kv).chunk(2, dim=-1)
                else:
                    w_k = self.ced_w_k[(layer_idx, pass_idx)] if self.is_ced else ld["wk"]
                    w_v = self.ced_w_v[(layer_idx, pass_idx)] if self.is_ced else ld["wv"]
                    k_proj, v_proj = F.linear(kx, w_k), F.linear(vx, w_v)
                k_proj = static_sconv_varlen(
                    k_proj, ld["k_sconv_w"], k_sc_buf, qloc, kv_sidx, has_init, max_q_len,
                    num_accepted_tokens=kv_acc, is_spec_verify=kv_spec,
                )
                v_proj = static_sconv_varlen(
                    v_proj, ld["v_sconv_w"], v_sc_buf, qloc, kv_sidx, has_init, max_q_len,
                    num_accepted_tokens=kv_acc, is_spec_verify=kv_spec,
                )
            else:
                w_k = self.ced_w_k[(layer_idx, pass_idx)] if self.is_ced else ld["wk"]
                w_v = self.ced_w_v[(layer_idx, pass_idx)] if self.is_ced else ld["wv"]
                k_proj, v_proj = F.linear(kx, w_k), F.linear(vx, w_v)
                k_proj = dynamic_sconv_varlen(
                    k_proj, kx, ld["k_sconv_static"], ld["k_sconv_proj"], kv_heads,
                    k_sc_buf, qloc, kv_sidx, has_init, max_q_len,
                    num_accepted_tokens=kv_acc, is_spec_verify=kv_spec,
                )
                v_proj = dynamic_sconv_varlen(
                    v_proj, vx, ld["v_sconv_static"], ld["v_sconv_proj"], kv_heads,
                    v_sc_buf, qloc, kv_sidx, has_init, max_q_len,
                    num_accepted_tokens=kv_acc, is_spec_verify=kv_spec,
                )

            k_cur = l2_clip(k_proj.view(T, kv_heads, hd), c.qk_l2_clip_threshold)
            v_cur = rms_norm(v_proj.view(T, kv_heads, hd), None, c.rms_norm_eps)

            if not is_local and self.is_ced:
                mla_key = {5: 5, 11: 11, 23: 11, 35: 11, 17: 17, 29: 17, 41: 17, 47: 47}[visit]
                mla = self.ced_mla[mla_key]
                u = torch.cat([k_cur.reshape(T, kv_heads * hd), v_cur.reshape(T, kv_heads * hd)], dim=-1)
                c_lat = torch.matmul(u, mla["w_down"])
                if dual_c_out is not None and visit in (5, 11, 17, 23, 29):
                    dual_c_out[visit] = c_lat
                if self.use_nvfp4_kv:
                    # CED-Hybrid dual precision: long Encoder prefix uses NVFP4; suffix/decode uses lossless RHT-FP8!
                    if self.suffix_fp8_kv and (visit >= 18 or max_q_len <= self.w_replay or self.dual_epilogue is not None or self.mrl36_cold is not None):
                        cf = c_lat.float()
                        sc = cf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
                        c_lat = ((cf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc).to(c_lat.dtype)
                    else:
                        c_lat = fused_fake_nvfp4(c_lat)
                k_cur = torch.matmul(c_lat, mla["w_up_k"]).view(T, kv_heads, hd)
                v_cur = torch.matmul(c_lat, mla["w_up_v"]).view(T, kv_heads, hd)

            if attn_meta is not None and attn_layer.key_cache is not None and slot_mapping is not None:
                write_paged_kv(k_cur, v_cur, attn_layer.key_cache, attn_layer.value_cache, slot_mapping)
                if yoco_enc_kv_out is not None and (not is_local) and visit in (5, 11, 17):
                    yoco_enc_kv_out[visit] = torch.cat([k_cur.reshape(T, kv_heads * hd), v_cur.reshape(T, kv_heads * hd)], dim=-1)
                # CED-Hybrid (Hybrid-CED 4-source mode only; skipped when yoco_single_cache, dual_epilogue, or mrl36_cold handles prefix!):
                if (not self.yoco_single_cache) and (self.dual_epilogue is None) and (self.mrl36_cold is None) and self.hybrid_decode_kv and (not is_local) and visit in (11, 17) and max_q_len > self.w_replay and attn_md_dict is not None:
                    mla_src = self.ced_mla[visit]
                    for dst_v in ((23, 35) if visit == 11 else (29, 41)):
                        dl = self.attn_layers[str(dst_v)]
                        dm = attn_md_dict.get(dl.prefix)
                        if dm is not None and dl.key_cache is not None:
                            if dst_v in self.ced_prefix_proj:
                                pA, pB = self.ced_prefix_proj[dst_v]
                                c_dst = c_lat + F.linear(F.linear(c_lat, pA), pB)
                                k_dst = torch.matmul(c_dst, mla_src["w_up_k"]).view(T, kv_heads, hd)
                                v_dst = torch.matmul(c_dst, mla_src["w_up_v"]).view(T, kv_heads, hd)
                            else:
                                k_dst, v_dst = k_cur, v_cur
                            write_paged_kv(k_dst, v_dst, dl.key_cache, dl.value_cache, dm.slot_mapping[:num_actual])

        # 5. Paged Attention Core
        if attn_meta is not None and attn_layer.key_cache is not None:
            attn_out = paged_inkling_attention(
                q=q,
                rel_state=rel_state,
                rel_proj=ld["rel_proj"],
                sinks=s_lin,
                key_cache=attn_layer.key_cache,
                value_cache=attn_layer.value_cache,
                query_start_loc=qloc,
                seq_lens=seq_lens,
                block_table=block_table,
                max_query_len=max_q_len,
                max_seq_len=max_seq_len,
                scale=hd ** -0.5,
                sliding_window=c.sliding_window_size if is_local else None,
                kv_start_pos=kv_start_pos if is_local else None,
            ).reshape(T, heads * hd)
        else:
            attn_out = torch.zeros((T, heads * hd), dtype=x.dtype, device=x.device)

        gated = (attn_out.float() * torch.sigmoid(g_lin.float())).to(attn_out.dtype)
        attn_out = F.linear(gated, w_o)
        if lora is not None:
            A, B, sc = lora["o"]
            attn_out = attn_out + F.linear(F.linear(gated, A), B) * sc

        # 6. Attention SConv + Residual Block Update
        partial = static_sconv_varlen(
            attn_out, ld["attn_sconv_w"], attn_sc_buf, qloc,
            sc_a_meta.state_indices if sc_a_meta is not None else None,
            has_init, max_q_len,
            num_accepted_tokens=sc_a_meta.num_accepted_tokens if sc_a_meta is not None else None,
            is_spec_verify=sc_a_meta.is_spec_verify if sc_a_meta is not None else None,
        )
        partial_f = partial.float()
        if layer_idx % c.n_layers_per_attn_res_block == 0:
            blocks = [*blocks, x]
        else:
            partial_f = x.float() + partial_f

        # 7. MLP Block Residual + Message Gate + MoE + MLP SConv
        mlp_in = block_attn_residual_2d(blocks, partial_f, w["attn_res_mlp_queries"][layer_idx], c.rms_norm_eps)[:, 0, :]
        if has_msg:
            l_idx = layer_idx - c.loop_core_start
            ctrl = self.ced_mgate[f"{l_idx}_mlp"] if self.is_ced else ld["controllers"]["mlp"]
            mlp_in = apply_message_gate_fg_2d(mlp_in, msg_mlp, ctrl["down"], ctrl["fg"], c.rms_norm_eps)
        mlp_in = rms_norm(mlp_in, ld["mlp_norm"], c.rms_norm_eps).to(x.dtype)
        moe_out = moe_forward_infer(
            mlp_in, ld["router_w"], ld["router_bias"], ld["w13_t"], ld["w2_t"],
            c.num_experts_per_tok, c.route_scale, c.mlp_gate_softcap, c.mlp_up_softcap,
        )
        moe_conv = static_sconv_varlen(
            moe_out, ld["mlp_sconv_w"], mlp_sc_buf, qloc,
            sc_m_meta.state_indices if sc_m_meta is not None else None,
            has_init, max_q_len,
            num_accepted_tokens=sc_m_meta.num_accepted_tokens if sc_m_meta is not None else None,
            is_spec_verify=sc_m_meta.is_spec_verify if sc_m_meta is not None else None,
        )
        new_x = (partial_f + moe_conv.float()).to(x.dtype)
        return new_x, blocks

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        del intermediate_tensors
        c = self.cfg
        w = self.w
        capture_taps = bool(self.aux_tap_ids)
        taps: dict[int, torch.Tensor] = {}

        fwd_ctx = get_forward_context()
        attn_md_raw = fwd_ctx.attn_metadata
        attn_md_dict: dict[str, Any] | None = attn_md_raw if (isinstance(attn_md_raw, dict) and attn_md_raw) else None
        full_meta: InklingAttentionMetadata | None = (
            attn_md_dict.get(self._full_meta_layer_name) if attn_md_dict else None
        )

        total_tokens = inputs_embeds.shape[0] if inputs_embeds is not None else input_ids.shape[0]
        if full_meta is not None:
            num_actual = full_meta.num_actual_tokens
            ids_act = input_ids[:num_actual] if input_ids is not None else None
            pos_act = positions[:num_actual]
            emb_act = inputs_embeds[:num_actual] if inputs_embeds is not None else None
        else:
            num_actual = total_tokens
            ids_act = input_ids
            pos_act = positions
            emb_act = inputs_embeds

        dev = pos_act.device
        if emb_act is not None:
            x = emb_act
        else:
            x = self.embed_tokens(ids_act)
        embed_out = x

        if full_meta is not None:
            R = full_meta.num_reqs
            enc_qloc = full_meta.query_start_loc[: R + 1]
            enc_seq_lens = full_meta.seq_lens[:R]
            enc_q_lens = enc_qloc[1:] - enc_qloc[:-1]
            enc_has_init = (enc_seq_lens - enc_q_lens) > 0
            enc_max_q = full_meta.max_query_len
            enc_max_seq = full_meta.max_seq_len
        else:
            R = 0
            enc_qloc = enc_seq_lens = enc_has_init = None
            enc_max_q = enc_max_seq = 0

        blocks: list[torch.Tensor] = []
        cap_yoco_u: dict[int, torch.Tensor] | None = {} if (self.yoco_single_cache and (self.yoco_prefix is not None or self.prefix_4src is not None) and enc_max_q > self.w_replay) else None
        cap_dual_c: dict[int, torch.Tensor] | None = {} if ((self.dual_epilogue is not None or self.mrl36_cold is not None) and enc_max_q > self.w_replay) else None

        # ---- Encoder Phase 1: Prelude (Visits 0..5, Layers 0..5) ----
        for visit, li, p_idx, hm in self.visit_schedule[:6]:
            if capture_taps and visit in self.aux_tap_ids:
                taps[visit] = x
            x, blocks = self._run_layer_2d(
                visit, li, p_idx, hm, x, blocks, pos_act, None, None,
                attn_md_dict, R, num_actual,
                enc_qloc, enc_seq_lens, enc_has_init, enc_max_q, enc_max_seq,
                yoco_enc_kv_out=cap_yoco_u,
                dual_c_out=cap_dual_c,
            )
        entry_x, entry_blocks = x, list(blocks)

        # ---- Encoder Phase 2: Loop Pass 1 (Visits 6..17, Layers 6..17) ----
        for visit, li, p_idx, hm in self.visit_schedule[6:18]:
            if capture_taps and visit in self.aux_tap_ids:
                taps[visit] = x
            x, blocks = self._run_layer_2d(
                visit, li, p_idx, hm, x, blocks, pos_act, None, None,
                attn_md_dict, R, num_actual,
                enc_qloc, enc_seq_lens, enc_has_init, enc_max_q, enc_max_seq,
                yoco_enc_kv_out=cap_yoco_u,
                dual_c_out=cap_dual_c,
            )

        out_11_p1 = blocks[len(entry_blocks) + 1]
        out_17_p1 = x
        blocks_after_17 = list(blocks)

        # ---- Visit-47 CED Bridge (skipped when yoco_single_cache, dual_epilogue, or mrl36_cold handles prefix!) ----
        if self.is_ced and (not self.yoco_single_cache) and (self.dual_epilogue is None) and (self.mrl36_cold is None) and ((not self.hybrid_decode_kv) or (enc_max_q > self.w_replay)):
            c47 = self._run_bridge_2d(
                embed_out, entry_x, out_11_p1, out_17_p1,
                attn_md_dict, enc_qloc, enc_has_init, enc_max_q,
            )
            mla47 = self.ced_mla[47]
            k47 = torch.matmul(c47, mla47["w_up_k"]).view(num_actual, c.num_key_value_heads, c.head_dim)
            v47 = torch.matmul(c47, mla47["w_up_v"]).view(num_actual, c.num_key_value_heads, c.head_dim)
            l47: InklingAttentionLayer = self.attn_layers["47"]
            l47_meta = attn_md_dict.get(l47.prefix) if attn_md_dict else None
            if l47_meta is not None and l47.key_cache is not None:
                write_paged_kv(k47, v47, l47.key_cache, l47.value_cache, l47_meta.slot_mapping[:num_actual])

        # ---- CED Bounded Replay (W_replay=2048; skipped during decode/verify since enc_max_q <= 16 <= 2048!) ----
        use_replay_slice = False
        dec_tok_idx: torch.Tensor | None = None
        dec_qloc = enc_qloc
        dec_has_init = enc_has_init
        dec_max_q = enc_max_q
        dec_pos = pos_act
        dec_kv_start: torch.Tensor | None = None
        dec_entry_x = entry_x
        dec_entry_blocks = entry_blocks
        prev_block = out_11_p1
        prev_x = out_17_p1

        if (
            self.is_ced
            and self.w_replay > 0
            and full_meta is not None
            and enc_max_q > self.w_replay
        ):
            qloc_cpu = full_meta.query_start_loc_cpu[: R + 1].tolist()
            seq_cpu = (
                full_meta.seq_lens_cpu[:R].tolist()
                if full_meta.seq_lens_cpu is not None
                else enc_seq_lens.tolist()
            )
            ranges: list[tuple[int, int, int, bool]] = []
            pref_ranges: list[tuple[int, int]] = []
            pref_req_ids: list[int] = []
            any_trunc = False
            for r_i in range(R):
                qs_r, qe_r = qloc_cpu[r_i], qloc_cpu[r_i + 1]
                qlen_r = qe_r - qs_r
                slen_r = seq_cpu[r_i]
                ctx_r = slen_r - qlen_r
                if ctx_r == 0 and qlen_r > self.w_replay and qlen_r <= self.max_num_batched_tokens:
                    t_rep = qlen_r - self.w_replay
                    ranges.append((qs_r + t_rep, qe_r, t_rep, False))
                    pref_ranges.append((qs_r, qs_r + t_rep))
                    pref_req_ids.append(r_i)
                    any_trunc = True
                else:
                    ranges.append((qs_r, qe_r, 0, ctx_r > 0))

            if any_trunc and self.dual_epilogue is not None and cap_dual_c is not None and pref_ranges and attn_md_dict is not None:
                from src.yoco_mrl import fake_rht_2bit_lloyd_ste
                P_cnt = len(pref_ranges)
                pref_tok_idx = torch.cat([torch.arange(ps, pe, device=dev, dtype=torch.long) for ps, pe in pref_ranges], dim=0)
                pref_req_t = torch.tensor(pref_req_ids, dtype=torch.long, device=dev)
                pref_qloc_list = [0]
                for ps, pe in pref_ranges:
                    pref_qloc_list.append(pref_qloc_list[-1] + (pe - ps))
                pref_qloc = torch.tensor(pref_qloc_list, dtype=torch.int32, device=dev)
                pref_seq_lens = torch.tensor([pe - ps for ps, pe in pref_ranges], dtype=torch.int32, device=dev)
                pref_has_init = torch.zeros((P_cnt,), dtype=torch.bool, device=dev)
                pref_max_q = max(pe - ps for ps, pe in pref_ranges)
                pref_pos = pos_act[pref_tok_idx]

                def _q_cold(t_lat: torch.Tensor) -> torch.Tensor:
                    if self.cold_quant == "nvfp4":
                        return fused_fake_nvfp4(t_lat)
                    if self.cold_quant == "2bit":
                        return fake_rht_2bit_lloyd_ste(t_lat)
                    return t_lat

                def _write_cold_mla(dst_v: int, mla_src_v: int, c_vec: torch.Tensor) -> None:
                    ml = self.ced_mla[mla_src_v]
                    T_p = c_vec.shape[0]
                    k_d = torch.matmul(c_vec, ml["w_up_k"]).view(T_p, c.num_key_value_heads, c.head_dim)
                    v_d = torch.matmul(c_vec, ml["w_up_v"]).view(T_p, c.num_key_value_heads, c.head_dim)
                    ks = self.dual_epilogue.get_k_scale(dst_v)
                    k_d = (k_d.float() * ks.view(1, -1, 1)).to(k_d.dtype)
                    dl = self.attn_layers[str(dst_v)]
                    dm = attn_md_dict.get(dl.prefix)
                    if dm is not None and dl.key_cache is not None:
                        write_paged_kv(k_d, v_d, dl.key_cache, dl.value_cache, dm.slot_mapping[:num_actual][pref_tok_idx])

                def _run_cold_epilogue_c47(x_ep_in: torch.Tensor, b_ep_in: list[torch.Tensor], cp: int) -> torch.Tensor:
                    # 1. Adapt Epilogue input + run 5 local SWA layers (L18..L22, Visits 42..46) strictly on pref_tok_idx!
                    x_ep = self.dual_epilogue.adapt_epilogue_input(x_ep_in, cp)
                    b_ep = list(b_ep_in)
                    for visit_e, li_e, p_e, hm_e in self.visit_schedule[42:47]:
                        x_ep, b_ep = self._run_layer_2d(
                            visit_e, li_e, p_e, hm_e, x_ep, b_ep, pref_pos, None, None,
                            attn_md_dict, P_cnt, num_actual,
                            pref_qloc, pref_seq_lens, pref_has_init, pref_max_q, pref_max_q,
                            dec_tok_idx=pref_tok_idx,
                            cold_scratch_req_idx=pref_req_t,
                        )
                    # 2. Layer 23 (Visit 47): K/V + dynamic SConv + mla[47].w_down + refine + quant ONLY (SKIPS V47 Full-Attn & L23 MoE!)
                    li23 = c.num_hidden_layers - 1
                    ld23 = w["layers"][li23]
                    agg23 = block_attn_residual_2d(b_ep, x_ep, w["attn_res_attn_queries"][li23 - 1], c.rms_norm_eps)
                    kx23 = rms_norm(agg23[:, 1, :], ld23["k_input_norm"], c.rms_norm_eps).to(x_ep.dtype)
                    vx23 = rms_norm(agg23[:, 2, :], ld23["v_input_norm"], c.rms_norm_eps).to(x_ep.dtype)
                    k_p23 = F.linear(kx23, self.ced_w_k[(li23, 0)])
                    v_p23 = F.linear(vx23, self.ced_w_v[(li23, 0)])
                    kv_h, hd23 = c.num_key_value_heads, c.head_dim
                    sc_idx23 = torch.arange(P_cnt, dtype=torch.int32, device=dev)
                    k_sb23 = torch.zeros((P_cnt, 3, kv_h * hd23), dtype=x_ep.dtype, device=dev)
                    v_sb23 = torch.zeros((P_cnt, 3, kv_h * hd23), dtype=x_ep.dtype, device=dev)
                    k_p23 = dynamic_sconv_varlen(k_p23, kx23, ld23["k_sconv_static"], ld23["k_sconv_proj"], kv_h, k_sb23, pref_qloc, sc_idx23, pref_has_init, pref_max_q)
                    v_p23 = dynamic_sconv_varlen(v_p23, vx23, ld23["v_sconv_static"], ld23["v_sconv_proj"], kv_h, v_sb23, pref_qloc, sc_idx23, pref_has_init, pref_max_q)
                    T_p = x_ep.shape[0]
                    k_c23 = l2_clip(k_p23.view(T_p, kv_h, hd23), c.qk_l2_clip_threshold)
                    v_c23 = rms_norm(v_p23.view(T_p, kv_h, hd23), None, c.rms_norm_eps)
                    u47 = torch.cat([k_c23.reshape(T_p, kv_h * hd23), v_c23.reshape(T_p, kv_h * hd23)], dim=-1)
                    c47 = torch.matmul(u47, self.ced_mla[47]["w_down"])
                    c47 = self.dual_epilogue.refine_c47(c47, cp)
                    return _q_cold(c47), x_ep

                c5_q = _q_cold(cap_dual_c[5][pref_tok_idx])
                _write_cold_mla(5, 5, c5_q)

                if self.cold_passes == 1:
                    c11_q = _q_cold(cap_dual_c[11][pref_tok_idx])
                    c17_q = _q_cold(cap_dual_c[17][pref_tok_idx])
                    c47_q, _ = _run_cold_epilogue_c47(out_17_p1[pref_tok_idx].contiguous(), [b[pref_tok_idx].contiguous() for b in blocks_after_17], 1)
                    _write_cold_mla(11, 11, c11_q)
                    _write_cold_mla(17, 17, c17_q)
                    for dv in (23, 35):
                        _write_cold_mla(dv, 11, self.dual_epilogue.project_latent(c11_q, dv, 1))
                    for dv in (29, 41):
                        _write_cold_mla(dv, 17, self.dual_epilogue.project_latent(c17_q, dv, 1))
                    _write_cold_mla(47, 47, self.dual_epilogue.project_latent(c47_q, 47, 1))
                else:
                    # Mode 2 (2-Pass 36v): run Pass 2 (V18..29) strictly on pref_tok_idx -> Real Epilogue -> 4 sources [c5, c23, c29, c47]!
                    x_p2 = entry_x[pref_tok_idx].contiguous()
                    b_p2 = [b[pref_tok_idx].contiguous() for b in entry_blocks]
                    pb_p2 = out_11_p1[pref_tok_idx].contiguous()
                    px_p2 = out_17_p1[pref_tok_idx].contiguous()
                    cap_p2_c: dict[int, torch.Tensor] = {}
                    for visit_2, li_2, p_2, hm_2 in self.visit_schedule[18:30]:
                        x_p2, b_p2 = self._run_layer_2d(
                            visit_2, li_2, p_2, hm_2, x_p2, b_p2, pref_pos, pb_p2, px_p2,
                            attn_md_dict, P_cnt, num_actual,
                            pref_qloc, pref_seq_lens, pref_has_init, pref_max_q, pref_max_q,
                            dec_tok_idx=pref_tok_idx,
                            dual_c_out=cap_p2_c,
                            cold_scratch_req_idx=pref_req_t,
                        )
                    c47_q, x_ep_out = _run_cold_epilogue_c47(x_p2, b_p2, 2)
                    c23_q = _q_cold(self.dual_epilogue.enrich_c23(cap_p2_c[23], x_ep_out))
                    c29_q = _q_cold(self.dual_epilogue.enrich_c29(cap_p2_c[29], x_ep_out))
                    for dv in (11, 23, 35):
                        _write_cold_mla(dv, 11, self.dual_epilogue.project_latent(c23_q, dv, 2))
                    for dv in (17, 29, 41):
                        _write_cold_mla(dv, 17, self.dual_epilogue.project_latent(c29_q, dv, 2))
                    _write_cold_mla(47, 47, self.dual_epilogue.project_latent(c47_q, 47, 2))

            if any_trunc and self.mrl36_cold is not None and cap_dual_c is not None and pref_ranges and attn_md_dict is not None:
                from src.mrl_36v_cold import MRL36_ALL_VISITS, MRL36_VISIT_TO_MLA, MRL36_VISIT_TO_SRC
                from src.yoco_mrl import fake_rht_2bit_lloyd_ste
                P_cnt = len(pref_ranges)
                pref_tok_idx = torch.cat([torch.arange(ps, pe, device=dev, dtype=torch.long) for ps, pe in pref_ranges], dim=0)
                pref_req_t = torch.tensor(pref_req_ids, dtype=torch.long, device=dev)
                pref_qloc_list = [0]
                for ps, pe in pref_ranges:
                    pref_qloc_list.append(pref_qloc_list[-1] + (pe - ps))
                pref_qloc = torch.tensor(pref_qloc_list, dtype=torch.int32, device=dev)
                pref_seq_lens = torch.tensor([pe - ps for ps, pe in pref_ranges], dtype=torch.int32, device=dev)
                pref_has_init = torch.zeros((P_cnt,), dtype=torch.bool, device=dev)
                pref_max_q = max(pe - ps for ps, pe in pref_ranges)
                pref_pos = pos_act[pref_tok_idx]

                def _q_mrl36(z_lat: torch.Tensor) -> torch.Tensor:
                    if self.mrl36_quant == "nvfp4":
                        return fused_fake_nvfp4(z_lat)
                    if self.mrl36_quant == "2bit":
                        return fake_rht_2bit_lloyd_ste(z_lat)
                    return z_lat

                def _write_mrl36_mla(dst_v: int, mla_src_v: int, c_vec: torch.Tensor) -> None:
                    ml = self.ced_mla[mla_src_v]
                    T_p = c_vec.shape[0]
                    k_d = torch.matmul(c_vec, ml["w_up_k"]).view(T_p, c.num_key_value_heads, c.head_dim)
                    v_d = torch.matmul(c_vec, ml["w_up_v"]).view(T_p, c.num_key_value_heads, c.head_dim)
                    dl = self.attn_layers[str(dst_v)]
                    dm = attn_md_dict.get(dl.prefix)
                    if dm is not None and dl.key_cache is not None:
                        write_paged_kv(k_d, v_d, dl.key_cache, dl.value_cache, dm.slot_mapping[:num_actual][pref_tok_idx])

                # 1. Run Pass 2 (V18..29) strictly on pref_tok_idx to capture clean c23 & c29 + out_29_p2
                x_p2 = entry_x[pref_tok_idx].contiguous()
                b_p2 = [b[pref_tok_idx].contiguous() for b in entry_blocks]
                pb_p2 = out_11_p1[pref_tok_idx].contiguous()
                px_p2 = out_17_p1[pref_tok_idx].contiguous()
                cap_p2_c: dict[int, torch.Tensor] = {}
                for visit_2, li_2, p_2, hm_2 in self.visit_schedule[18:30]:
                    x_p2, b_p2 = self._run_layer_2d(
                        visit_2, li_2, p_2, hm_2, x_p2, b_p2, pref_pos, pb_p2, px_p2,
                        attn_md_dict, P_cnt, num_actual,
                        pref_qloc, pref_seq_lens, pref_has_init, pref_max_q, pref_max_q,
                        dec_tok_idx=pref_tok_idx,
                        dual_c_out=cap_p2_c,
                        cold_scratch_req_idx=pref_req_t,
                    )

                # 2. Run Real Epilogue (L18..L22 SWA + L23 K/V + refine_c47) strictly on pref_tok_idx -> clean c47_2p
                x_ep = self.mrl36_cold.adapt_epilogue_input(x_p2)
                b_ep = list(b_p2)
                for visit_e, li_e, p_e, hm_e in self.visit_schedule[42:47]:
                    x_ep, b_ep = self._run_layer_2d(
                        visit_e, li_e, p_e, hm_e, x_ep, b_ep, pref_pos, None, None,
                        attn_md_dict, P_cnt, num_actual,
                        pref_qloc, pref_seq_lens, pref_has_init, pref_max_q, pref_max_q,
                        dec_tok_idx=pref_tok_idx,
                        cold_scratch_req_idx=pref_req_t,
                    )
                li23 = c.num_hidden_layers - 1
                ld23 = w["layers"][li23]
                agg23 = block_attn_residual_2d(b_ep, x_ep, w["attn_res_attn_queries"][li23 - 1], c.rms_norm_eps)
                kx23 = rms_norm(agg23[:, 1, :], ld23["k_input_norm"], c.rms_norm_eps).to(x_ep.dtype)
                vx23 = rms_norm(agg23[:, 2, :], ld23["v_input_norm"], c.rms_norm_eps).to(x_ep.dtype)
                k_p23 = F.linear(kx23, self.ced_w_k[(li23, 0)])
                v_p23 = F.linear(vx23, self.ced_w_v[(li23, 0)])
                kv_h, hd23 = c.num_key_value_heads, c.head_dim
                sc_idx23 = torch.arange(P_cnt, dtype=torch.int32, device=dev)
                k_sb23 = torch.zeros((P_cnt, 3, kv_h * hd23), dtype=x_ep.dtype, device=dev)
                v_sb23 = torch.zeros((P_cnt, 3, kv_h * hd23), dtype=x_ep.dtype, device=dev)
                k_p23 = dynamic_sconv_varlen(k_p23, kx23, ld23["k_sconv_static"], ld23["k_sconv_proj"], kv_h, k_sb23, pref_qloc, sc_idx23, pref_has_init, pref_max_q)
                v_p23 = dynamic_sconv_varlen(v_p23, vx23, ld23["v_sconv_static"], ld23["v_sconv_proj"], kv_h, v_sb23, pref_qloc, sc_idx23, pref_has_init, pref_max_q)
                T_p = x_ep.shape[0]
                k_c23 = l2_clip(k_p23.view(T_p, kv_h, hd23), c.qk_l2_clip_threshold)
                v_c23 = rms_norm(v_p23.view(T_p, kv_h, hd23), None, c.rms_norm_eps)
                u47 = torch.cat([k_c23.reshape(T_p, kv_h * hd23), v_c23.reshape(T_p, kv_h * hd23)], dim=-1)
                c47_2p = self.mrl36_cold.refine_c47(torch.matmul(u47, self.ced_mla[47]["w_down"]))

                # 3. Enrich c_23 & c_29 with depth-35 Epilogue features -> compress 4 sources -> quantize -> expand all 8 visits
                src_clean = (
                    cap_dual_c[5][pref_tok_idx],
                    self.mrl36_cold.enrich_c23(cap_p2_c[23], x_ep),
                    self.mrl36_cold.enrich_c29(cap_p2_c[29], x_ep),
                    c47_2p,
                )
                z_q = [
                    _q_mrl36(self.mrl36_cold.compress_source(src_clean[s], s, self.mrl36_rank))
                    for s in range(4)
                ]
                for dv in MRL36_ALL_VISITS:
                    c_hat = self.mrl36_cold.decompress_visit(z_q[MRL36_VISIT_TO_SRC[dv]], dv)
                    _write_mrl36_mla(dv, MRL36_VISIT_TO_MLA[dv], c_hat)

            if any_trunc and cap_yoco_u is not None and pref_ranges and attn_md_dict is not None:
                from src.yoco_mrl import ALL_GLOBAL_VISITS, fake_rht_2bit_lloyd_ste
                p_idx_parts = [torch.arange(ps, pe, device=dev, dtype=torch.long) for ps, pe in pref_ranges]
                pref_tok_idx = torch.cat(p_idx_parts, dim=0)
                p_sid_parts = [torch.full((pe - ps,), r_k, device=dev, dtype=torch.int32) for r_k, (ps, pe) in enumerate(pref_ranges)]
                pref_sid = torch.cat(p_sid_parts, dim=0)
                pm = self.prefix_4src if self.prefix_4src is not None else self.yoco_prefix
                agg_br = block_attn_residual_2d(
                    [embed_out[pref_tok_idx], entry_x[pref_tok_idx], out_11_p1[pref_tok_idx]],
                    out_17_p1[pref_tok_idx], pm.kv_queries, pm.eps,
                )
                hk_p = rms_norm(agg_br[:, 0, :], pm.k_norm, pm.eps).to(torch.bfloat16)
                hv_p = rms_norm(agg_br[:, 1, :], pm.v_norm, pm.eps).to(torch.bfloat16)
                x_enc_p = torch.cat([cap_yoco_u[5][pref_tok_idx], cap_yoco_u[11][pref_tok_idx], cap_yoco_u[17][pref_tok_idx], hk_p, hv_p], dim=-1)
                if self.prefix_4src is not None:
                    lats = pm.encode_all(x_enc_p, r_cur=self.p4_rank, seq_idx=pref_sid)
                    if self.p4_quant == "nvfp4":
                        lats = [fused_fake_nvfp4(t) for t in lats]
                    elif self.p4_quant == "2bit":
                        lats = [fake_rht_2bit_lloyd_ste(t) for t in lats]
                    for gv in ALL_GLOBAL_VISITS:
                        gl = self.attn_layers[str(gv)]
                        gm = attn_md_dict.get(gl.prefix)
                        if gm is not None and gl.key_cache is not None:
                            gk, gv_t = pm.decode_visit(lats, gv, c.num_key_value_heads, c.head_dim)
                            write_paged_kv(gk, gv_t, gl.key_cache, gl.value_cache, gm.slot_mapping[:num_actual][pref_tok_idx])
                else:
                    z_p = pm.encode(x_enc_p, r_cur=self.yoco_rank, seq_idx=pref_sid)
                    if self.yoco_quant == "nvfp4":
                        z_p = fused_fake_nvfp4(z_p)
                    elif self.yoco_quant == "2bit":
                        z_p = fake_rht_2bit_lloyd_ste(z_p)
                    for gv in ALL_GLOBAL_VISITS:
                        gl = self.attn_layers[str(gv)]
                        gm = attn_md_dict.get(gl.prefix)
                        if gm is not None and gl.key_cache is not None:
                            gk, gv_t = pm.decode_visit(z_p, gv, c.num_key_value_heads, c.head_dim)
                            write_paged_kv(gk, gv_t, gl.key_cache, gl.value_cache, gm.slot_mapping[:num_actual][pref_tok_idx])

            if any_trunc:
                use_replay_slice = True
                idx_parts = [torch.arange(s, e, device=dev, dtype=torch.long) for s, e, _, _ in ranges]
                dec_tok_idx = torch.cat(idx_parts, dim=0)
                dec_qloc_list = [0]
                for s, e, _, _ in ranges:
                    dec_qloc_list.append(dec_qloc_list[-1] + (e - s))
                dec_qloc = torch.tensor(dec_qloc_list, dtype=torch.int32, device=dev)
                dec_has_init = torch.tensor([hi for _, _, _, hi in ranges], dtype=torch.bool, device=dev)
                dec_kv_start = torch.tensor([ks for _, _, ks, _ in ranges], dtype=torch.int32, device=dev)
                dec_max_q = max(e - s for s, e, _, _ in ranges)
                dec_pos = pos_act[dec_tok_idx]
                dec_entry_x = entry_x[dec_tok_idx].contiguous()
                dec_entry_blocks = [b[dec_tok_idx].contiguous() for b in entry_blocks]
                prev_block = out_11_p1[dec_tok_idx].contiguous()
                prev_x = out_17_p1[dec_tok_idx].contiguous()

        # ---- Decoder Phase 1: Loop Pass 2 & Pass 3 (Visits 18..41) ----
        for pass_offset in (18, 30):
            x = dec_entry_x
            blocks = list(dec_entry_blocks)
            for visit, li, p_idx, hm in self.visit_schedule[pass_offset : pass_offset + 12]:
                if capture_taps and visit in self.aux_tap_ids:
                    taps[visit] = x
                x, blocks = self._run_layer_2d(
                    visit, li, p_idx, hm, x, blocks, dec_pos, prev_block, prev_x,
                    attn_md_dict, R, num_actual,
                    dec_qloc, enc_seq_lens, dec_has_init, dec_max_q, enc_max_seq,
                    dec_tok_idx=dec_tok_idx,
                    kv_start_pos=dec_kv_start,
                )
            prev_block = blocks[len(dec_entry_blocks) + 1]
            prev_x = x

        # ---- Decoder Phase 2: Epilogue (Visits 42..47, Layers 18..23) ----
        for visit, li, p_idx, hm in self.visit_schedule[42:48]:
            if capture_taps and visit in self.aux_tap_ids:
                taps[visit] = x
            x, blocks = self._run_layer_2d(
                visit, li, p_idx, hm, x, blocks, dec_pos, None, None,
                attn_md_dict, R, num_actual,
                dec_qloc, enc_seq_lens, dec_has_init, dec_max_q, enc_max_seq,
                dec_tok_idx=dec_tok_idx,
                kv_start_pos=dec_kv_start,
            )

        final = block_attn_residual_2d(blocks, x, w["attn_res_output_query"], c.rms_norm_eps)[:, 0, :]
        final = rms_norm(final, w["norm"], c.rms_norm_eps).to(x.dtype)
        if capture_taps and 48 in self.aux_tap_ids:
            taps[48] = final

        def _expand_to_total(tensor: torch.Tensor, is_dec_sliced: bool) -> torch.Tensor:
            if not is_dec_sliced and tensor.shape[0] == total_tokens:
                return tensor
            buf = torch.zeros((total_tokens, c.hidden_size), dtype=tensor.dtype, device=dev)
            if is_dec_sliced and dec_tok_idx is not None:
                buf[dec_tok_idx] = tensor
            else:
                buf[: tensor.shape[0]] = tensor
            return buf

        out_final = _expand_to_total(final, use_replay_slice)
        if not capture_taps:
            return out_final

        aux_list = [
            _expand_to_total(taps[tid], use_replay_slice and tid >= 18)
            for tid in self.aux_tap_ids
        ]
        return out_final, aux_list


class Inkling2ForCausalLM(nn.Module, SupportsEagle3):
    """Top-level vLLM V1/V2 CausalLM for Inkling-2-Mini (Base & CED-MLA) with CUDA Graph + DFlash 2."""

    has_inner_state = True
    supports_eagle3 = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.model = Inkling2Model(vllm_config=vllm_config, prefix=f"{prefix}.model" if prefix else "model")
        c = self.model.cfg
        # Real ParallelLMHead with unpadded vocab_size=200058 so DFlash 2 shares lm_head cleanly!
        self.lm_head = ParallelLMHead(
            c.unpadded_vocab_size,
            c.hidden_size,
            quant_config=None,
            prefix=f"{prefix}.lm_head" if prefix else "lm_head",
        )

    @staticmethod
    def get_model_state_cls():
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
        return MambaHybridModelState

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # vLLM's get_eagle3_aux_layers_from_config adds +1 to dflash_config.target_layer_ids ([5,23,41,48] -> (6,24,42,49))
        self.model.aux_tap_ids = tuple(int(l) - 1 for l in layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return (6, 24, 42, 49)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        c = self.model.cfg
        raw_logits = F.linear(hidden_states, self.lm_head.weight[: c.unpadded_vocab_size])
        return softcap(raw_logits, c.final_logit_softcapping)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights
        device = self.lm_head.weight.device
        if device.type == "meta":
            device = torch.device("cuda")
        model_path = self.vllm_config.model_config.model
        self.model.load_all_weights(model_path, device=device)
        c = self.model.cfg
        self.lm_head.weight.data.zero_()
        self.lm_head.weight.data[: c.unpadded_vocab_size].copy_(self.model.w["unembed"])
        # Free duplicate unembed tensor since lm_head.weight holds it now
        self.model.w["unembed"] = self.lm_head.weight.data[: c.unpadded_vocab_size]
        return {name for name, _ in self.named_parameters()}
