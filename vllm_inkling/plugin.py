"""vLLM General Plugin registration for Inkling-2-Mini, Inkling-CED-MLA, and Inkling-2-Mini-DFlash2."""

from __future__ import annotations

_REGISTERED = False


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from transformers import AutoConfig
    from vllm import ModelRegistry
    import vllm.transformers_utils.config as vllm_cfg_mod
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from .config import Inkling2HFConfig

    # 1. Register HF PreTrainedConfig for model_type="inkling2_loop"
    AutoConfig.register("inkling2_loop", Inkling2HFConfig, exist_ok=True)
    if hasattr(vllm_cfg_mod, "_CONFIG_REGISTRY"):
        vllm_cfg_mod._CONFIG_REGISTRY["inkling2_loop"] = Inkling2HFConfig

    # 2. Register custom Inkling Triton Paged Attention Backend
    if "INKLING_TRITON" not in AttentionBackendEnum._member_map_:
        register_backend("INKLING_TRITON", "vllm_inkling.paged_attn.InklingAttentionBackend")

    # 3. Register Inkling2ForCausalLM target model & DFlash2DraftModel speculator
    ModelRegistry.register_model("Inkling2ForCausalLM", "vllm_inkling.model:Inkling2ForCausalLM")
    ModelRegistry.register_model("DFlash2DraftModel", "vllm_inkling.dflash2_model:InklingDFlash2ForCausalLM")
