# Inkling-2-Mini-CED

**Pure Architectural KV Compression via Causal Encoder-Decoder (`2.67×–4.00×` Smaller 1M KV at Uniform NVFP4 / `9.5×–14.2×` vs. BF16), `1.36×–1.52×` Faster Cold Prefill, `100%` RULER up to `1M` Tokens, and Lossless Parity on Short (`85.74% vs 85.10%` / `668` Problems) & Long Reasoning (`LongBench-v2` `54.08% vs 55.07%`, `Cold-HEFix 93%`, `Cold-MATH 86%`) via ≈45M-Token LoRA**

[![HF LoRA](https://img.shields.io/badge/HuggingFace-CED--LoRA-yellow)](https://huggingface.co/ISEEKYAN/Inkling-2-Mini-CED-LoRA)
[![HF EXL3](https://img.shields.io/badge/HuggingFace-EXL3--3.3bpw-orange)](https://huggingface.co/ISEEKYAN/Inkling-2-Mini-CED-EXL3-3.3bpw)
[![Tech Report PDF](https://img.shields.io/badge/Report-PDF-red)](docs/Inkling-2-Mini-CED-Technical-Report.pdf)
[![Tech Report MD](https://img.shields.io/badge/Report-Markdown-informational)](docs/TECHNICAL_REPORT.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

### How this started

I was playing around with [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on my **RTX 5080 (16GB)** using [`xzzqqq/flint-5080`](https://github.com/xzzqqq/flint-5080). With ExLlamaV3 (EXL3) 3.3 bpw weights (≈11.4 GiB / 12.3 GB), short chats ran super fast and felt surprisingly smart—until I pushed context length and immediately ran straight into a **KV cache wall** (even in NVFP4, 1M global KV is still `9.00 GiB` on top of ≈11.4 GiB weights, and cold prefill grinds through all 48 looped visits serially).

That sparked a fun weekend rabbit hole: *without pretraining from scratch or cheating with lossy 2-bit tricks, how much KV memory (and prefill compute as a bonus!) can we squeeze out purely through clean architectural tweaks + a lightweight LoRA?*

What came out of it is a 4-stage pure-architectural pipeline—**NoPE-MLA (No Position Embeddings Multi-Head Latent Attention) → Looped-CED (Causal Encoder-Decoder) → Tiered Cold/Hot KV Cache → Compact Cold KV (`4×1024`)**—adapted with just **≈45M tokens of decoupled LoRA self-distillation**. Compared apples-to-apples at **uniform NVFP4 precision**, it shrinks 1M global KV cache by **`2.67×` (`3.38 GiB`, default `4×1536`)** and **`4.00×` (`2.25 GiB`, Compact Cold `4×1024`—fits 1M NVFP4 right onto a 16GB card!)**, speeds up cold prefill **`1.36×–1.52×`** (`32K–256K`), and stays bit-exact compatible with the official `Inkling-2-Mini-DFlash2` draft model.

---

## Highlights (All Compared at Uniform NVFP4 Precision)

| Dimension | Official `Inkling-2-Mini` (`48v`) | **`Inkling-2-Mini-CED` (`36v`)** | Net Gain |
|---|---:|---:|---|
| **1M Global KV (Uniform NVFP4)** | `9.00 GiB` *(BF16: `32.00 GiB`)* | **`3.38 GiB`** (`4×1536`) / **`2.25 GiB`** (`4×1024`) | **`2.67× / 4.00×`** vs Base NVFP4 (`9.5× / 14.2×` vs BF16) |
| **Cold Prefill TTFT (`32K / 64K / 128K / 256K`)** | `1.51s / 3.51s / 9.47s / 29.51s` | **`1.11s / 2.46s / 6.42s / 19.45s`** | **`1.36× / 1.42× / 1.47× / 1.52×` faster** *(optional `24v`: `2.13×–2.40×`)* |
| **Long-Context Decode (`8K–32K` + DFlash 2)** | `204.2 tok/s` (`τ = 2.79`) | **`538.8 tok/s`** (`τ = 2.99`) | **`2.64×` faster** |
| **Short 7-Suite Weighted Micro / Macro (`668`)** | `85.10%` / `82.57%` | **`85.74%`** / **`83.74%`** | **On par (`+0.64 / +1.17 pp`)** |
| **Cold-Prefix `RULER 8K → 1M` (`117` cases)** | `100.00%` | **`100.00%` (all 8 lengths `8K–1M` 100%!)** | **Exact parity (`117/117`)** |
| **Full 503 `LongBench-v2` CoT (`Short / Long`)** | `55.07%` (`65.0% / 38.9%`, `1720s`) | **`54.08%`** (`69.4% / 42.6%`, `1496s`) | **`-0.99 pp` overall (`1.15×` faster)** |
| **Cold-Prefix `Cold-HEFix` / `Cold-MATH500` @ 32K** | `92.0%` / `85.0%` | **`93.0%` / `86.0%`** (`4×1024`: `94.0% / 86.0%`) | **On par (`+1.0 / +1.0 pp`)** |
| **Training Budget** | Pretraining | **≈45M tokens** decoupled LoRA self-distillation | Zero pretraining |

---

## Four-Stage Pure Architectural Pipeline: NoPE-MLA → Looped-CED → Tiered Cold/Hot KV Cache → Compact Cold KV

### 1. Absorbed NoPE-MLA (`2048d → 1536d`)
- Inkling's global attention layers use pure **NoPE (No Position Embeddings)**, so Multi-Head Latent Attention (**MLA**) matrix absorption `q_abs = q @ W_up_K` is **100% exact with zero `k_rope` side-cache**.
- Joint per-head energy-balanced SVD across shared loop passes (`L11` for `V11/23/35`, `L17` for `V17/29/41`) reduces KV width `2048d → 1536d` (**`1.33×`**) while retaining **`99.14%–99.55%` variance at 0-shot** and upgrading Decode from Grouped-Query Attention (**GQA** 3:1) → **Multi-Query Attention (MQA 24:1, `8×` KV reuse)**.
- An orthogonal Randomized Hadamard Transform (**RHT**) rotation is folded permanently into `W_down` & `W_up` (`0` extra FLOPs) to keep FP8 / NVFP4 quantization smooth without outlier clipping.

### 2. Looped-CED (Causal Encoder-Decoder, `48v → 36v`: `8 → 4` Shared KV + Bonus Prefill Speedup)
![CED + MLA Architecture](figures/fig1a_ced_arch.png)
- Because **`Inkling-2-Mini` is a 3-pass looped MoE** (`L0..5` → `3× [L6..17]` → `L18..23`), our **Looped-CED** cuts loop iterations from **3 passes → 2 passes** on the long prompt prefix `[0 .. L - 2048)` and jumps directly from Pass 2 (`V29`) into Epilogue (`L18..L22` Sliding-Window Attention [SWA] + `L23` K/V only), **discarding `c_11 / c_17` to halve global KV (`8 → 4`, `3.38 GiB/1M` NVFP4 = `2.67×` vs Base NVFP4)** while skipping Pass 3 (12 visits) & `V47` Attn/MoE:
  - **Bonus Cold-Prefill Compute Savings**: MoE `48 → 35` (**`-27.1%`**), Local SWA `40 → 30` (**`-25.0%`**), and **Global `O(n²)` Full Attention `8 → 5` (`-37.5%`)** — driving real Time-to-First-Token (**TTFT**) speedup from **`1.36×` (`32K`) → `1.42×` (`64K`) → `1.47×` (`128K`) → `1.52×` (`256K`)**, asymptotically approaching `1.60×` up to `1M`.
  - *(Optional 1-Pass `24v` fast mode: `VLLM_INKLING_COLD_PASSES=1` cuts Global Attn `8 → 3` [`-62.5%`] for `2.13×–2.40×` cold prefill speedup.)*

### 3. Tiered Cold/Hot KV Cache (`W_replay = 2048` + Decode)
![Tiered Cold / Hot KV Cache](figures/fig1b_cold_hot_kv.png)
- Compressing every token indiscriminately hurts multi-step reasoning. Instead, we partition KV cache into an **`O(n)` compressed Cold Prefix** (`[0..L-2048)`, 99.8% of 1M) and an **`O(1)` exact Hot Zone** (`[L-2048..L+T_gen)`, `< 0.08 GiB`), where all 8 global layers write exact `1536d` FP8 latents and attend seamlessly over `[Cold 4-Src || Hot 8-Src]` while Visits `0..4` stay bit-exact frozen for `Inkling-2-Mini-DFlash2`.
- **Decoupled 2-Phase LoRA (`~45M` tokens total)**: **Phase A (`23M`, `t_replay = 0`)** polishes the 8-source hot MLA + Pass/MoE LoRA (`val_asst_kl = 0.0045`); **Phase B (`22M`, `10K–124K + 1M pos_offset`)** **100% freezes Phase A** and trains only the cold-prefix adapters on native `10K–124K` long-context on-policy CoT (many-shot ICL, full books & multi-doc QA) + `64K` repos/multi-hop tasks — guaranteeing **0.00000 short-context drift**.

### 4. Compact Cold KV (`4×1536 → 4×1024`, `+46 MiB` Bundled)
- Because the cold prefix is cleanly decoupled from the hot zone, we can compress its 4 latents by another **`33%`** via a lightweight block-orthogonal SVD head (`+46 MiB` inside the same release safetensors) to **`2.25 GiB/1M` NVFP4 (`4.00×` vs Base NVFP4 / `14.2×` vs BF16)**, switchable at runtime via `VLLM_INKLING_COLD_DIM=1536|1024` with **zero re-quantization** — fitting a full 1M NVFP4 context directly on a 16GB GPU! *(Pushing further to `r ≤ 768` crosses the degradation cliff, so our unified bundle ships `1536` + `1024`.)*

---

## Pure Architectural KV Compression Ladder (`32K → 1M`, Uniform NVFP4)

![KV Cache Scaling](figures/fig2_kv_scaling_and_compression.png)

| Architectural Stage (Uniform NVFP4) | `32K` | `128K` | `256K` | `512K` | **`1M` Global (`+0.16` SWA)** | vs. Base NVFP4 / vs. Base BF16 |
|---|---:|---:|---:|---:|---:|---:|
| **Base BF16** (`8× 2048d` GQA) | `1.00 GiB` | `4.00 GiB` | `8.00 GiB` | `16.00 GiB` | `32.00 GiB` (`32.16`) | — / `1.0×` |
| **Base NVFP4** (`8× 2048d` GQA) | `0.28 GiB` | `1.13 GiB` | `2.25 GiB` | `4.50 GiB` | `9.00 GiB` (`9.16`) | `1.00×` / `3.6×` |
| **MLA NVFP4** (`8× 1536d` NoPE-MLA) | `0.21 GiB` | `0.84 GiB` | `1.69 GiB` | `3.38 GiB` | `6.75 GiB` (`6.91`) | **`1.33×`** / `4.7×` |
| **CED NVFP4 (`4×1536d`, Default)** | `0.11 GiB` | `0.42 GiB` | `0.84 GiB` | `1.69 GiB` | **`3.38 GiB`** (`3.53`) | **`2.67×`** / **`9.5×`** |
| **Compact Cold NVFP4 (`4×1024d`)** | **`0.07 GiB`** | **`0.28 GiB`** | **`0.56 GiB`** | **`1.13 GiB`** | **`2.25 GiB`** (`2.41`) | **`4.00×`** / **`14.2×`** |

---

## End-to-End Speed, Benchmarks & Compact Cold KV Comparison

![End-to-End Speed & Benchmarks](figures/fig3_e2e_results.png)

- **Cold Prefill (`B=1` median)**: Default `36v`: `32K` `1.51s → 1.11s` (**1.36×**), `64K` `3.51s → 2.46s` (**1.42×**), `128K` `9.47s → 6.42s` (**1.47×**), **`256K` `29.51s → 19.45s` (`1.52×`)**.
- **vLLM FULL CUDA Graph + DFlash 2 (`B = 1`)**: Code `421.8 tok/s` (`τ = 7.30`), Math `290.0 tok/s` (`τ = 5.29`), **8K–32K Long Context `538.8 tok/s` (`2.64×` faster than Base `204.2`)**.
- **Short/Med Hot-Zone 7-Suite (`668` Problems, identical across all cold tiers)**:
  - **Weighted Micro / Macro**: **`85.74%` vs `85.10%` (`+0.64 pp`)** | **`83.74%` vs `82.57%` (`+1.17 pp`)** (`LCB v6 65.0%`, `AIME24 83.3%`, `AIME25 avg@4 @ 28K 85.8%`, `BFCL 83.3%`, `HE+ 85.4%`, `HEFix 93.3%`, `MATH-500 90.0%`; on the 6 strictly greedy `T=0.0` suites `n=638`: `547/638 = 85.74%` vs `543/638 = 85.11%`; with 1-shot 16K greedy AIME25 `76.67% vs 70.00%`, all-7 greedy micro is `85.03% [568/668]` vs `84.73% [566/668]`).

### Compact Cold KV Scaling Comparison (`4×1536` vs. `4×1024` vs. `4×768` vs. `4×512`, All Uniform NVFP4)

![Compact Cold KV Scaling & Full-503 Comparison](figures/fig4_compact_cold_scaling.png)

| Cold Tier (Uniform NVFP4) | 1M Global KV (vs NVFP4 / BF16) | `RULER 8K–128K` | `Cold-MATH @32K` | `Cold-HEFix @32K` | **Full 503 `LB2` CoT** (`S / M / L`) | Strat-126 `LB2` CoT | `LB2` Direct (`503`) |
|---|---:|---:|---:|---:|---|---:|---:|
| **Official `Base`** (`8×2048`) | `9.00G` (`1.00× / 3.6×`) | `100.0%` | `85.0%` | `92.0%` | **`55.07%`** (`65.0 / 54.9 / 38.9`) | `60.32%` | `46.92%` |
| **`CED 4×1536` (Default)** | **`3.38G`** (`2.67× / 9.5×`) | **`100.0%`** *(100% to 1M!)* | **`86.0%`** | **`93.0%`** | **`54.08%`** (**`69.4` / `47.0` / `42.6`**) | `57.14%` | **`42.94%`** |
| **`Compact Cold 4×1024` (Shipped)** | **`2.25G`** (`4.00× / 14.2×`) | **`100.0%`** *(100% to 1M!)* | **`86.0%`** | **`94.0%`** | **`52.49%`** (`65.0 / 48.8 / 38.9`) | `57.94%` | `38.17%` |
| *`4×768` (Cliff Study · Unshipped)* | *`1.69G`* (`5.33× / 19.0×`) | *`100.0%`* | *`86.0%`* | *`93.0%`* | — | *`54.76%`* | *`39.76%`* |
| *`4×512` (Cliff Study · Unshipped)* | *`1.13G`* (`8.00× / 28.4×`) | *`100.0%`* | *`87.0%`* | *`85.0%`* | — | *`42.86%`* | *`37.57%`* |

- **Takeaways**: Since we perform pure redundancy compression + KL self-distillation from the frozen base model, small positive deltas simply reflect benchmark evaluation variance—the goal is parity with Official Base. `4×1536` stays within `-0.99 pp` on full-503 `LongBench-v2` (`54.08%`, `Short 69.4%` / `Long 42.6%` on par with Base); `4×1024` cuts cold KV & decode read bandwidth by another **`33%`** (`2.25 GiB/1M` NVFP4 — fits 1M natively on 16GB GPUs without dropping below NVFP4) while keeping `52.49%` overall (`Short 65.0%` & `Long 38.9%`, `94%` Cold-HEFix); pushing further to `r ≤ 768` (`4×768` and `4×512`) crosses into the degradation / information cliff (`54.76% → 42.86%`), so our unified release strictly ships **`1536` + `1024`**.
- **Deployment Notes on 2-bit Quantization & Sparse Decode**: While native RHT 2-bit QAT is supported (retaining 100% RULER up to 1M), it degrades complex long-document reasoning (`LB2-CoT ~52–53%`), so we focus strictly on pure-NVFP4 architectural compression. For `512K–1M` production serving, we recommend pairing this checkpoint with training-free **`NoPE Quest + c_mean`** sparse decode in your inference engine.

---

## Repository Structure

```text
├── vllm_inkling/           # Zero-fork vLLM plugin (FULL CUDA Graph + Native DFlash 2 + 1536/1024 Cold/Hot Engine)
├── src/
│   ├── dual_epilogue_cold.py # Default 4x1536 cold-prefix adapters (36v default + optional 24v fast mode)
│   ├── mrl_36v_cold.py       # Bundled Compact Cold KV adapter (4x1024)
│   └── inkling2_model.py     # Reference NoPE-MLA + Looped-CED implementation
├── scripts/                # Standalone LoRA-to-base BF16 merger (merge_to_base.py)
├── docs/                   # Technical report (TECHNICAL_REPORT.md & PDF)
└── figures/                # Publication figures
```

## Quickstart

```bash
pip install -e .

python -m vllm_inkling.export_checkpoint \
  --base-model-dir /path/to/Inkling-2-Mini \
  --lora-dir /path/to/Inkling-2-Mini-CED-LoRA \
  --out-dir ./inkling2_ced_vllm \
  --nvfp4-kv --w-replay 2048

# Runtime cold-width selection from the SAME unified checkpoint: 1536 (default) | 1024 (compact)
VLLM_INKLING_COLD_DIM=1536 VLLM_INKLING_COLD_QUANT=nvfp4 \
  ./vllm_inkling/run_serve.sh ./inkling2_ced_vllm 8000 131072
```

> **Runtime & Hardware Note**: `vllm_inkling` dequantizes model weights to BF16 (`~53 GiB`, targeting 80 GB+ server GPUs for exact accuracy evaluation, cold-prefill TTFT, and DFlash 2 throughput benchmarking) and applies **fake/simulated NVFP4 quantization** in the 1536d KV buffer to verify bit-faithful accuracy. For actual 16 GB consumer GPU VRAM savings (`≈11.4 GiB` weights + `2.25–3.38 GiB` packed 1M NVFP4 KV), use the quantized [`Inkling-2-Mini-CED-EXL3-3.3bpw`](https://huggingface.co/ISEEKYAN/Inkling-2-Mini-CED-EXL3-3.3bpw) checkpoint with a packed-KV local engine such as [`flint-5080`](https://github.com/xzzqqq/flint-5080).

## References

- **DeepSeek-V2 (MLA)**: DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434), 2024.
- **YOCO (Cross-Layer KV Sharing)**: Y. Sun et al., *You Only Cache Once: Decoder-Decoder Architectures for Language Models*, NeurIPS 2024, [arXiv:2405.05254](https://arxiv.org/abs/2405.05254).
- **RULER**: C.-P. Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, COLM 2024, [arXiv:2404.06654](https://arxiv.org/abs/2404.06654).
- **LongBench v2**: Y. Bai et al., *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-Context Multitasks*, [arXiv:2412.15204](https://arxiv.org/abs/2412.15204), 2024.
- **Inkling-2-Mini & DFlash 2**: Thinking Machines, [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 2026.

## Citation

```bibtex
@misc{bai2026inkling2ced,
  title  = {Inkling-2-Mini-CED},
  author = {Yan Bai},
  year   = {2026},
  howpublished = {\url{https://github.com/ISEEKYAN/Inkling-2-Mini-CED}}
}
```

## Acknowledgements

- Thanks to **Zhiqing Xu** for [`flint-5080`](https://github.com/xzzqqq/flint-5080), which made running `Inkling-2-Mini` locally on a 16 GB RTX 5080 a joy and sparked this entire project.
- Built on top of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and `Inkling-2-Mini-DFlash2`, with EXL3 quantization powered by [`exllamav3`](https://github.com/turboderp-org/exllamav3).
