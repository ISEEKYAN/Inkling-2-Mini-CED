"""Inkling-2-Mini DFlash 2 Draft Model adapter for vLLM V2 Model Runner.

Adapts vLLM's built-in DFlash2Qwen3ForCausalLM to Inkling-2-Mini-DFlash2:
  1. Registers under architecture name `DFlash2DraftModel`.
  2. Supports `selector_softcap_mode == "after_correction"` (applies softcap=30.0 AFTER
     CandidateSelector edge scoring rather than before, matching the official Inkling-2-Mini-DFlash2 architecture).
  3. Shares Target's normed `embed_tokens` and unpadded `lm_head` (`vocab_size=200058`),
     so candidate top-K projection never proposes padded tokens >= 200058.
  4. Implements CUDA-Graph-safe pure PyTorch `compute_candidates` (zero FlashInfer topk JIT stall!).
  5. Uses start_layer_id=200 to prevent any layer-index collision with Target's 0..199 layers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
)
from vllm.model_executor.models.utils import maybe_prefix


class _PostSoftcapCandidateSelector(nn.Module):
    """Wraps DFlash2 CandidateSelector to apply softcap AFTER edge-score correction."""

    def __init__(self, inner: nn.Module, cap: float) -> None:
        super().__init__()
        self.inner = inner
        self.cap = float(cap)
        self.top_k = inner.top_k

    def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
        return self.inner.named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate)

    def named_modules(self, memo=None, prefix: str = "", remove_duplicate: bool = True):
        return self.inner.named_modules(memo=memo, prefix=prefix, remove_duplicate=remove_duplicate)

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        scores = self.inner(candidate_ids, unary_logits, hidden_states, anchor_token_ids)
        return torch.tanh(scores.float() / self.cap) * self.cap


class InklingDFlash2Model(DFlash2Qwen3Model):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 200,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config or {}
        self.selector_softcap_mode = str(
            draft_config.get("selector_softcap_mode", "before_correction")
        )
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        if self.selector_softcap_mode == "after_correction" and softcap > 0.0:
            self._post_softcap = softcap
            self.candidate_selector = _PostSoftcapCandidateSelector(self.candidate_selector, softcap)
        else:
            self._post_softcap = 0.0


class InklingDFlash2ForCausalLM(DFlash2Qwen3ForCausalLM):
    """vLLM-registered DFlash2DraftModel for Inkling-2-Mini (Base & CED-MLA)."""

    model_cls = InklingDFlash2Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config

        target_vocab_size = int(vllm_config.model_config.get_vocab_size())
        self._target_vocab_size = target_vocab_size
        self.config.draft_vocab_size = target_vocab_size

        self.model = self.model_cls(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=200,
        )

        draft_config = self.config.dflash_config or {}
        self.lm_head = ParallelLMHead(
            target_vocab_size,
            self.config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self._logit_scale = float(
            draft_config.get("output_multiplier", getattr(self.config, "logit_scale", 1.0))
        )
        self.logits_processor = LogitsProcessor(target_vocab_size, scale=self._logit_scale)
        self.draft_id_to_target_id = None

        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        mode = str(draft_config.get("selector_softcap_mode", "before_correction"))
        self._pre_softcap = softcap if (softcap > 0.0 and mode == "before_correction") else None
        self.candidate_logits_processor = LogitsProcessor(
            target_vocab_size,
            scale=self._logit_scale,
            soft_cap=self._pre_softcap,
        )

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast CUDA-Graph-safe top-K candidate projection (no FlashInfer topk JIT compile stall!)."""
        w = self.lm_head.weight[: self._target_vocab_size]
        logits = F.linear(hidden_states, w)
        if self._logit_scale != 1.0:
            logits = logits * self._logit_scale
        if self._pre_softcap is not None:
            logits = torch.tanh(logits.float() / self._pre_softcap) * self._pre_softcap
        vals, ids = torch.topk(
            logits.float(), k=self.model.candidate_selector.top_k, dim=-1
        )
        return ids, vals

    def load_weights(self, weights):
        wrapped = isinstance(self.model.candidate_selector, _PostSoftcapCandidateSelector)
        if not wrapped:
            return super().load_weights(weights)

        wrapper = self.model.candidate_selector
        self.model.candidate_selector = wrapper.inner
        try:
            loaded = super().load_weights(weights)
        finally:
            self.model.candidate_selector = wrapper
        return loaded
