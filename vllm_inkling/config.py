"""HuggingFace PreTrainedConfig wrapper & runtime config for Inkling-2-Mini / Inkling-CED-MLA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from transformers import PreTrainedConfig


@dataclass
class Inkling2RuntimeConfig:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    local_layer_ids: tuple[int, ...] = (
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22
    )
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: float = 8192.0
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    sconv_kernel_size: int = 4
    final_logit_softcapping: float = 30.0
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    loop_core_start: int = 6
    loop_core_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64
    is_varloop: bool = False
    eos_token_id: int = 200006
    ced_config: dict[str, Any] = field(default_factory=dict)

    @property
    def is_local(self) -> tuple[bool, ...]:
        s = set(self.local_layer_ids)
        return tuple(i in s for i in range(self.num_hidden_layers))

    @property
    def is_ced(self) -> bool:
        return bool(self.ced_config.get("enabled", False))

    @property
    def w_replay(self) -> int:
        return int(self.ced_config.get("w_replay", 2048))

    @property
    def use_nvfp4_kv(self) -> bool:
        return bool(self.ced_config.get("use_nvfp4_kv", False))

    @property
    def hybrid_decode_kv(self) -> bool:
        return bool(self.ced_config.get("hybrid_decode_kv", False))

    @property
    def suffix_fp8_kv(self) -> bool:
        return bool(self.ced_config.get("suffix_fp8_kv", False))

    @property
    def yoco_single_cache(self) -> bool:
        return bool(self.ced_config.get("yoco_single_cache", False))

    @property
    def yoco_rank(self) -> int:
        return int(self.ced_config.get("yoco_rank", 1536))

    @property
    def yoco_quant(self) -> str:
        return str(self.ced_config.get("yoco_quant", "nvfp4"))


class Inkling2HFConfig(PreTrainedConfig):
    """Transformers-compatible config for Inkling-2-Mini & Inkling-CED-MLA in vLLM."""

    model_type = "inkling2_loop"

    def __init__(
        self,
        hidden_size: int = 2304,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 24,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        vocab_size: int = 200058,
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-6,
        intermediate_size: int = 1152,
        eos_token_id: int = 200006,
        tie_word_embeddings: bool = False,
        text_config: dict[str, Any] | None = None,
        ced_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        # Extract fields from text_config if provided (official Inkling-2-Mini schema)
        tc = dict(text_config) if isinstance(text_config, dict) else {}
        if tc:
            hidden_size = int(tc.get("hidden_size", hidden_size))
            num_hidden_layers = int(tc.get("num_hidden_layers", num_hidden_layers))
            num_attention_heads = int(tc.get("num_attention_heads", num_attention_heads))
            num_key_value_heads = int(tc.get("num_key_value_heads", num_key_value_heads))
            head_dim = int(tc.get("head_dim", head_dim))
            # Always expose unpadded_vocab_size (=200058) to vLLM tokenizer / sampler / lm_head!
            vocab_size = int(tc.get("unpadded_vocab_size", vocab_size))
            max_position_embeddings = int(
                tc.get("model_max_length", tc.get("max_position_embeddings", max_position_embeddings))
            )
            rms_norm_eps = float(tc.get("rms_norm_eps", rms_norm_eps))
            intermediate_size = int(tc.get("intermediate_size", intermediate_size))

        # Strip external quantization_config so vLLM does not override our exact loader
        kwargs.pop("quantization_config", None)
        kwargs.setdefault("torch_dtype", "bfloat16")
        kwargs.setdefault("architectures", ["Inkling2ForCausalLM"])

        super().__init__(
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.intermediate_size = intermediate_size
        # Keep top-level sliding_window=None; each attention layer declares its own spec.
        self.sliding_window = None
        self.text_config_dict = tc
        self.ced_config = dict(ced_config) if isinstance(ced_config, dict) else {}

    def get_text_config(self, decoder: bool = False) -> "Inkling2HFConfig":
        # Pure text causal LM inside vLLM: return self so ModelConfig reads top-level attrs cleanly.
        return self

    def to_runtime_config(self) -> Inkling2RuntimeConfig:
        tc = self.text_config_dict or {}
        lc = tc.get("loop_config", {})
        return Inkling2RuntimeConfig(
            hidden_size=int(tc.get("hidden_size", self.hidden_size)),
            num_hidden_layers=int(tc.get("num_hidden_layers", self.num_hidden_layers)),
            vocab_size=int(tc.get("vocab_size", 201024)),
            unpadded_vocab_size=int(tc.get("unpadded_vocab_size", self.vocab_size)),
            num_attention_heads=int(tc.get("num_attention_heads", self.num_attention_heads)),
            num_key_value_heads=int(tc.get("num_key_value_heads", self.num_key_value_heads)),
            head_dim=int(tc.get("head_dim", self.head_dim)),
            swa_num_attention_heads=int(tc.get("swa_num_attention_heads", self.num_attention_heads)),
            swa_num_key_value_heads=int(tc.get("swa_num_key_value_heads", self.num_key_value_heads)),
            swa_head_dim=int(tc.get("swa_head_dim", self.head_dim)),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            local_layer_ids=tuple(
                int(i)
                for i in tc.get(
                    "local_layer_ids",
                    [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                )
            ),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            log_scaling_n_floor=float(tc.get("log_scaling_n_floor", 8192.0)),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            rms_norm_eps=float(tc.get("rms_norm_eps", self.rms_norm_eps)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            n_routed_experts=int(tc.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            intermediate_size=int(tc.get("intermediate_size", self.intermediate_size)),
            mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)),
            route_scale=float(tc.get("route_scale", 8.0)),
            loop_core_start=int(lc.get("core_start", 6)),
            loop_core_end=int(lc.get("core_end", 18)),
            loop_num_passes=int(lc.get("num_passes", 3)),
            loop_gate_rank=int(lc.get("gate_rank", 64)),
            is_varloop=bool(lc.get("is_varloop", False)),
            eos_token_id=int(getattr(self, "eos_token_id", 200006) or 200006),
            ced_config=dict(self.ced_config),
        )
