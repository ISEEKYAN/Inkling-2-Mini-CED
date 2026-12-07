"""Pluggable vLLM adapter for Inkling-2-Mini (Base) and Inkling-CED-MLA (CED r=1536 + LoRA + NVFP4)."""

from .plugin import register

__all__ = ["register"]
