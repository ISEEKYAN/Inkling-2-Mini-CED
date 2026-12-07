"""Zero-copy vLLM checkpoint exporter for Inkling-2-Mini (Base) & Inkling-2-Mini-CED (Unified 1536/1024).

Creates a vLLM-ready checkpoint directory containing:
  - config.json (with architectures=["Inkling2ForCausalLM"] and ced_config)
  - symlinks to official base model safetensors, tokenizer files, and chat_template.jinja
  - adapter weights converted cleanly from either a Hugging Face `Inkling-2-Mini-CED-LoRA` bundle
    (`--lora-dir`) or a local training run directory (`--run-dir`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_BASE_SYMLINKS = (
    "model-00001-of-00001.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
)


def _symlink_force(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def export_inkling_vllm_dir(
    base_model_dir: str | Path,
    out_dir: str | Path,
    lora_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
    use_nvfp4_kv: bool = True,
    w_replay: int = 2048,
    hybrid_decode_kv: bool | None = None,
) -> Path:
    base_dir = Path(base_model_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    tc = raw_cfg["text_config"]

    ced_enabled = (lora_dir is not None) or (run_dir is not None)
    ced_config: dict[str, Any] = {
        "enabled": ced_enabled,
        "w_replay": int(w_replay) if ced_enabled else 0,
        "use_nvfp4_kv": bool(use_nvfp4_kv) if ced_enabled else False,
        "hybrid_decode_kv": False,
        "suffix_fp8_kv": False,
    }

    if lora_dir is not None:
        import torch
        from safetensors.torch import load_file

        l_dir = Path(lora_dir).resolve()
        ced_cfg_json = json.loads((l_dir / "ced_config.json").read_text(encoding="utf-8"))
        ced_sd = load_file(str(l_dir / "ced_adapter.safetensors"), device="cpu")
        moe_sd = load_file(str(l_dir / "moe_lora.safetensors"), device="cpu")

        # Save unified adapter dict for fast GPU loading in vllm_inkling
        args_meta = {
            "mla_rank": int(ced_cfg_json.get("mla_rank", 1536)),
            "attn_lora_rank": int(ced_cfg_json.get("attn_lora_rank", 128)),
            "attn_lora_alpha": ced_cfg_json.get("attn_lora_alpha"),
            "moe_lora_rank": int(ced_cfg_json.get("moe_lora_rank", 32)),
            "moe_lora_alpha": ced_cfg_json.get("moe_lora_alpha"),
            "hybrid_decode_kv": bool(ced_cfg_json.get("hybrid_decode_kv", True)),
            "suffix_fp8_kv": bool(ced_cfg_json.get("suffix_fp8_kv", True)),
            "w_replay": int(w_replay),
        }
        torch.save({"adapter": ced_sd, "args": args_meta}, out_path / "latest_adapter.pt")

        # Unpack [E=128, ...] MoE LoRA tensors into 4 clean shards matching vllm_inkling loader
        for ep_r in range(4):
            s0, s1 = ep_r * 32, (ep_r + 1) * 32
            ep_dict = {k: v[s0:s1].contiguous() for k, v in moe_sd.items()}
            torch.save({"experts": ep_dict}, out_path / f"latest_experts_ep{ep_r}.pt")

        ced_config["adapter_path"] = "latest_adapter.pt"
        ced_config["experts_dir"] = "."
        ced_config["hybrid_decode_kv"] = True if hybrid_decode_kv is None else bool(hybrid_decode_kv)
        ced_config["suffix_fp8_kv"] = bool(args_meta["suffix_fp8_kv"])
    elif run_dir is not None:
        import torch

        r_dir = Path(run_dir).resolve()
        adapter_src = r_dir / "latest_adapter.pt"
        if not adapter_src.is_file():
            raise FileNotFoundError(f"Missing adapter checkpoint: {adapter_src}")
        _symlink_force(adapter_src, out_path / "latest_adapter.pt")
        ced_config["adapter_path"] = "latest_adapter.pt"
        ced_config["experts_dir"] = "."
        _ck = torch.load(adapter_src, map_location="cpu", weights_only=False)
        _cargs = _ck.get("args", {})
        if hybrid_decode_kv is None:
            hybrid_decode_kv = bool(_cargs.get("hybrid_decode_kv", False) or ("mla.47.w_down" in _ck.get("adapter", {})))
        ced_config["hybrid_decode_kv"] = bool(hybrid_decode_kv)
        ced_config["suffix_fp8_kv"] = bool(_cargs.get("suffix_fp8_kv", False))
        del _ck
        for r in range(4):
            for prefix in ("latest_experts_ep", "merged_experts_ep"):
                ep_src = r_dir / f"{prefix}{r}.pt"
                if ep_src.is_file():
                    _symlink_force(ep_src, out_path / f"{prefix}{r}.pt")

    vllm_cfg = {
        "architectures": ["Inkling2ForCausalLM"],
        "model_type": "inkling2_loop",
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
        "hidden_size": int(tc["hidden_size"]),
        "num_hidden_layers": int(tc["num_hidden_layers"]),
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "vocab_size": int(tc["unpadded_vocab_size"]),
        "max_position_embeddings": int(tc.get("model_max_length", 1048576)),
        "rms_norm_eps": float(tc["rms_norm_eps"]),
        "intermediate_size": int(tc["intermediate_size"]),
        "eos_token_id": int(raw_cfg.get("eos_token_id", 200006)),
        "tie_word_embeddings": False,
        "text_config": tc,
        "ced_config": ced_config,
    }
    (out_path / "config.json").write_text(json.dumps(vllm_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for fname in _BASE_SYMLINKS:
        src = base_dir / fname
        if src.is_file():
            _symlink_force(src, out_path / fname)

    stale_hq = out_path / "hf_quant_config.json"
    if stale_hq.is_symlink() or stale_hq.exists():
        stale_hq.unlink()
    hq_src = base_dir / "hf_quant_config.json"
    if hq_src.is_file():
        _symlink_force(hq_src, out_path / "inkling_quant_config.json")

    print(
        f"[export_checkpoint] Exported {'CED-MLA' if ced_enabled else 'Base'} -> {out_path} "
        f"(nvfp4_kv={ced_config['use_nvfp4_kv']}, w_replay={ced_config['w_replay']})",
        flush=True,
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Inkling-2-Mini / Inkling-2-Mini-CED checkpoint directory for vLLM")
    ap.add_argument("--base-model-dir", required=True, help="Path to official thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--out-dir", required=True, help="Output vLLM export directory")
    ap.add_argument("--lora-dir", default="", help="Path to Inkling-2-Mini-CED-LoRA Hugging Face bundle")
    ap.add_argument("--run-dir", default="", help="Optional local training run directory containing latest_adapter.pt")
    ap.add_argument("--nvfp4-kv", action="store_true", help="Enable NVFP4 cold-prefix KV compression")
    ap.add_argument("--w-replay", type=int, default=2048)
    args = ap.parse_args()

    export_inkling_vllm_dir(
        base_model_dir=args.base_model_dir,
        out_dir=args.out_dir,
        lora_dir=args.lora_dir or None,
        run_dir=args.run_dir or None,
        use_nvfp4_kv=args.nvfp4_kv,
        w_replay=args.w_replay,
    )


if __name__ == "__main__":
    main()
