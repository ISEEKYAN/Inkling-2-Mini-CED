# Inkling-2-Mini-CED: Extreme Pure-Architectural KV Cache Compression and Faster Cold Prefill for Looped MoE Transformers via 45M-Token LoRA

> **Technical Report** · Open-Source Release (`Inkling-2-Mini-CED-LoRA` & `Inkling-2-Mini-CED-EXL3-3.3bpw`)  
> **Base Model**: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B total / ≈3B active, 24 physical layers unrolled into 48 logical visits via a 3-pass middle loop)  
> **Code & Weights**: [GitHub](https://github.com/ISEEKYAN/Inkling-2-Mini-CED) · [Hugging Face LoRA](https://huggingface.co/ISEEKYAN/Inkling-2-Mini-CED-LoRA) · [Hugging Face EXL3 3.3bpw](https://huggingface.co/ISEEKYAN/Inkling-2-Mini-CED-EXL3-3.3bpw)

---

## Abstract

Long-context serving of looped Mixture-of-Experts (MoE) models on memory-constrained local GPUs (e.g., 16 GB RTX 5080) faces two compounding bottlenecks: global Key-Value (KV) cache footprint grows linearly to **`32.00 GiB` (BF16)** / **`9.00 GiB` (NVFP4)** at 1M tokens, while cold prefill executes all 48 logical visits serially over every prompt token. Rather than retraining from scratch or relying on ultra-low-bit quantization heuristics, we present **`Inkling-2-Mini-CED`**, a four-stage **pure-architectural** retrofitting pipeline—**NoPE-MLA (No Position Embeddings Multi-Head Latent Attention) → Looped-CED (Causal Encoder-Decoder) → Tiered Cold/Hot KV Cache → Compact Cold KV (`4×1024`)**—adapted exclusively through **≈45M tokens of decoupled two-phase pure-KL LoRA self-distillation** (`23M` hot-zone + `22M` cold-prefix).

Compared strictly at **uniform NVFP4 precision**, our architecture reduces 1M global KV cache by **`2.67×`** (`9.00 → 3.38 GiB`, default `4×1536`) and **`4.00×`** (`9.00 → 2.25 GiB`, compact `4×1024`, **`14.2×`** vs. BF16)—fitting full 1M NVFP4 contexts natively into 16 GB VRAM alongside ≈11.4 GiB ExLlamaV3 (EXL3) 3.3 bpw model weights—while **simultaneously accelerating cold prefill Time-to-First-Token (TTFT) `1.36×–1.52×`** (`32K → 256K`) by skipping Loop Pass 3 and Visit-47 attention/MoE on the cold prefix. Both `4×1536` and `4×1024` tiers are packaged in a **single unified checkpoint** (`+46 MiB` delta, runtime-selectable via `VLLM_INKLING_COLD_DIM=1536|1024`) with bit-exact compatibility for official `Inkling-2-Mini-DFlash2` speculative decoding (`2.64×` faster long-context decode).

Across comprehensive paired evaluations, `Inkling-2-Mini-CED` achieves:
- **Zero short-context drift (`0.00000` bit difference on `L ≤ 2048`)**: **`85.74%`** weighted micro-average vs. Base `85.10%` (`+0.64 pp`) and **`83.74%`** macro-average vs. `82.57%` across 7 reasoning/coding/tool-use benchmarks (`668` problems; strictly greedy 6-suite micro: `85.74%` vs. `85.11%`);
- **100% ultra-long retrieval & multi-hop tracking all the way to 1M tokens**: **`100.00%` (`117/117`)** across all 8 lengths (`8K, 16K, 32K, 64K, 128K, 256K, 512K, 1,048,576`) × 3 RULER tasks (`S-NIAH`, `MK-NIAH`, 4-hop `VT`);
- **Near-lossless cold-prefix hard reasoning**: **`86.0%`** vs. `85.0%` on `Cold-MATH500 @ 32K`, **`93.0%`** vs. `92.0%` on `Cold-HumanEvalFix @ 32K` (`94.0%` in `4×1024`), and **`54.08%`** vs. `55.07%` (`-0.99 pp`, `1.15×` faster) on **all 503 official `LongBench-v2` CoT items** (`Short`: `69.4%` vs. `65.0%`, `Long 100K–128K`: `42.6%` vs. `38.9%`); compact `4×1024` retains **`52.49%`** overall (`Short`: `65.0%`, `Long`: `38.9%`). Because we perform pure redundancy compression and KL self-distillation from the frozen base model, small positive deltas reflect normal evaluation variance rather than capability gains over Base.

---

## 1. Introduction & Problem Formulation

`Inkling-2-Mini` is a 26.4B-parameter (≈3B active) looped hybrid-attention MoE transformer with 24 physical layers (`L0..L23`). Its middle 12 layers (`L6..L17`) execute for **3 recurrent passes**, unrolling into **48 logical visits** (`V0..V47`):
- **40 local sliding-window attention (SWA)** visits (`w = 1024`, constant `0.16 GiB` total KV cache at any context length `≥ 1K`), and
- **8 global full-attention** visits (`V5` at `L5`; `V11, V23, V35` sharing `L11`; `V17, V29, V41` sharing `L17`; and `V47` at `L23`), each using pure **NoPE** (no rotary position embeddings) with `8` KV heads × `128` head dim (`2048` scalar elements/token across K+V).

When quantized to 3.3 bpw (EXL3), the model weights occupy ≈11.4 GiB (≈12.3 GB), leaving only ≈3.5–4.0 GiB of headroom on a 16 GB consumer GPU. At 1M tokens (`1,048,576` tokens), the 8 global Grouped-Query Attention (GQA) caches require:

$$\text{KV}_{\text{BF16}} = 8 \times 2048 \times 2\text{ B} \times 2^{20} = 32.00\text{ GiB}, \qquad \text{KV}_{\text{NVFP4}} = 8 \times 2048 \times \frac{4.5}{8}\text{ B} \times 2^{20} = 9.00\text{ GiB}.$$

Even with NVFP4 KV quantization, a 1M context exceeds remaining VRAM by nearly `3×`, and every cold prompt token must traverse all 48 MoE/attention visits (including 8 quadratic $O(n^2)$ global attention layers).

### Core Design Philosophy
Rather than chasing headline compression ratios via lossy 2-bit quantization or token eviction—which confound architectural efficiency with quantization noise—we evaluate every modification strictly at **uniform NVFP4 precision** and ask: **how far can pure post-hoc architectural compression push KV memory and prefill compute on a pretrained looped MoE with minimal LoRA data (≈45M tokens)?**

Our solution decomposes cleanly into four orthogonal stages:
1. **Absorbed NoPE-MLA**: Convert the 8 NoPE GQA global layers into absorbed NoPE-MLA (`2048d → 1536d`, **`1.33×`** KV reduction + `8×` Multi-Query Attention [MQA] decode reuse).
2. **Looped-CED (Causal Encoder-Decoder)**: Exploit the 3-pass recurrent depth on the cold prefix `[0 .. L - 2048)` to run only **2 loop passes** (`48v → 36v`), halving stored global KV slots (`8 → 4`, **`2.67×`** total KV reduction) while saving **`27.1%` MoE FLOPs** and **`37.5%` $O(n^2)$ global attention** as a direct compute bonus.
3. **Tiered Cold/Hot KV Cache**: Keep the trailing `W_replay = 2048` prompt tokens plus all generated decode tokens (`O(1)` space, `< 0.08 GiB`) at full 48-visit, 8-source exact `1536d` FP8 precision, with Phase A 100% frozen during Phase-B cold training—guaranteeing zero short-context degradation and native `DFlash 2` compatibility.
4. **Compact Cold KV**: Append a `+46 MiB` block-orthogonal SVD head compressing the 4 cold latents from `1536d → 1024d` (**`4.00×`** pure-NVFP4 reduction, `2.25 GiB/1M`), bundled in the same checkpoint for single-flag runtime selection.

---

## 2. Four-Stage Pure-Architectural Pipeline

### 2.1 Stage 1 — Absorbed NoPE-MLA (`2048d → 1536d`)

Because all 8 global layers in `Inkling-2-Mini` are strictly **NoPE** (positional bias enters solely through a separate 16-dim relative-logit state, never rotating `K`), Multi-Head Latent Attention (MLA) matrix absorption is **100% algebraically exact without any `k_rope` side cache**. For concatenated key-value vector $u_t = [\mathrm{vec}(k_t); \mathrm{vec}(v_t)] \in \mathbb{R}^{2048}$:

$$c_t = u_t W_{\text{down}} \in \mathbb{R}^{r}, \qquad \hat{k}_t = c_t W_{\text{up}}^{K}, \qquad \hat{v}_t = c_t W_{\text{up}}^{V}, \qquad (r = 1536).$$

During decode, $W_{\text{up}}^{K}$ is absorbed into query projections $q_t^{\text{abs}} = q_t (W_{\text{up}}^{K})^\top$, upgrading memory reuse from GQA 3:1 to **MQA 24:1 (`8×` KV reuse)** while shrinking per-visit KV width by `2048 / 1536 = 1.33×`.

**Balanced Joint Loop-Pass SVD Initialization.** Physical layers `L11` (`V11, V23, V35`) and `L17` (`V17, V29, V41`) share weights across all three loop passes. We collect calibration K/V activations across passes, normalize K and V sub-blocks to equal Frobenius energy so neither dominates singular values, and compute the exact top-$1536$ eigenspace $V_{1536}$—retaining **`99.14%–99.55%` total variance at 0-shot**. We then permanently fold a block-128 random-signed orthogonal Walsh-Hadamard matrix $R$ into the projections ($W_{\text{down}} \leftarrow V_{1536} R$, $W_{\text{up}} \leftarrow R^\top V_{1536}^\top$), flattening channel outliers at **zero runtime FLOPs** so FP8 and NVFP4 operate cleanly without outlier clipping.

---

### 2.2 Stage 2 — Looped-CED (`48v → 36v`: `8 → 4` Shared KV + Bonus Prefill Savings)

![CED + MLA Architecture](../figures/fig1a_ced_arch.png)

In non-looped transformers, encoder-decoder KV sharing (e.g., YOCO) must truncate computation mid-depth, discarding upper-layer specialization. **`Inkling-2-Mini`'s 3-pass looped structure provides a natural architectural axis for truncation**: on the long cold prefix $P = [0, L - W_{\text{replay}})$, we reduce the middle loop from **3 passes → 2 passes** and jump directly from Pass 2 (`V29`) into the real 6-layer Epilogue (`L18..L22` SWA + `L23` K/V projection only):

1. **Skip Pass 3 (`V30..V41`)**: Eliminates 12 full visits (10 SWA + 2 global full-attention layers `V35, V41` + 12 MoE blocks).
2. **Skip `V47` Attention & `L23` MoE**: Because prefix tokens in `[0, L - W_{\text{replay}})` never emit logits, `L23` only computes `K/V` projections + `c_47 = u_47 W_down[47]`, skipping `V47`'s quadratic global attention and final MoE block.
3. **Discard Shallow Pass-1 Global Caches (`c_11, c_17`)**: After Pass 2 finishes, `c_11` and `c_17` are immediately freed. The cold KV cache stores **strictly 4 compressed latents**:

$$\mathcal{C}_{\text{cold}} = \big\{c_0 = c_5,\; c_1 = c_{23},\; c_2 = c_{29},\; c_3 = c_{47}^{(2\text{p})}\big\} \in \mathbb{R}^{|P| \times 4 \times 1536}.$$

All 8 global visits attend to the cold prefix via lightweight rank-512 linear residual projections $\hat{c}_v = c_{s(v)} + c_{s(v)} A_v^\top B_v^\top$ (mapping $c_1 \to V_{11}, V_{35}$; $c_2 \to V_{17}, V_{41}$; $c_3 \to V_{47}$), which are strictly linear and absorbable into prefix queries/readouts at **zero extra KV cache bytes**.

| Cold-Prefix Compute Component | Official Base (`48v`, 3-Pass) | **Looped-CED Default (`36v`, 2-Pass)** | *Optional Fast Mode (`24v`, 1-Pass)* |
|---|---:|---:|---:|
| Recurrent Loop Passes (`L6..L17`) | 3 passes | **2 passes** (Pass 3 skipped) | *1 pass (Pass 2 & 3 skipped)* |
| MoE / MLP Layers (`O(n)`) | 48 (100%) | **35 (`-27.1%`)** | *23 (`-52.1%`)* |
| Local SWA Layers (`w = 1024`) | 40 (100%) | **30 (`-25.0%`)** | *20 (`-50.0%`)* |
| **Global Full Attention (`O(n²)`)** | **8 (100%)** | **5 (`-37.5%`: skips `V35, V41, V47`)** | *3 (`-62.5%`)* |
| Stored Cold Global KV Sources | 8 × `2048d` | **4 × `1536d` (`2.67×` smaller)** | *4 × `1536d`* |
| Measured Cold Prefill TTFT (`32K / 64K / 128K / 256K`) | `1.51 / 3.51 / 9.47 / 29.51s` | **`1.11 / 2.46 / 6.42 / 19.45s` (`1.36×–1.52×`)** | *`0.71 / 1.54 / 3.94s` (`2.13×–2.40×`)* |

Because global attention scales as $O(n^2)$ while MoE/SWA scale as $O(n)$, the observed speedup grows monotonically with sequence length—from `1.36×` at `32K` to **`1.52×` at `256K`**, asymptotically approaching $8/5 = 1.60\times$ at `512K–1M`. *(An optional 1-Pass `24v` mode via `VLLM_INKLING_COLD_PASSES=1` reaches `2.13×–2.40×` prefill speedup with `96.7%` RULER and `91.0%` Cold-HEFix @ 32K.)*

---

### 2.3 Stage 3 — Tiered Cold/Hot KV Cache (`W_replay = 2048` + Decode) & Native DFlash 2

![Tiered Cold / Hot KV Cache](../figures/fig1b_cold_hot_kv.png)

Uniformly compressing all tokens degrades multi-step math, code, and tool-use reasoning. We exploit an exact $O(n)$ vs. $O(1)$ complexity separation:
- **Cold Prefix `[0, L - W_replay)` ($O(n)$ space, `99.8%` of 1M)**: Uses 4-source Looped-CED NVFP4 KV (`3.38 GiB/1M` at `4×1536`, or `2.25 GiB/1M` at `4×1024`).
- **Hot Zone `[L - W_replay, L + T_gen)` ($O(1)$ space, `< 0.08 GiB`)**: Because the trailing `W_replay = 2048` prompt tokens and all newly generated tokens already execute all 48 visits, every global visit writes its own exact `r = 1536` FP8 latent directly into the same orthonormal MLA basis. Attention seamlessly computes a single unified softmax over `[Cold 4-Src || Hot 8-Src]`.

This yields two critical guarantees:
1. **Zero Short-Context Degradation**: Any prompt with `L ≤ 2048` has an empty cold prefix and runs 100% in the 8-source exact hot zone.
2. **Bit-Exact `DFlash 2` Speculative Decoding**: Visits `0..4` (`L0..L4`) remain bit-exact frozen, and `W_replay = 2048` fills 100% of `Inkling-2-Mini-DFlash2`'s `2047`-token SWA draft context window with zero retraining of the draft model.

---

### 2.4 Stage 4 — Compact Cold KV (`4×1536 → 4×1024`) & Unified Two-Tier Bundle

To fit a full **1M-token NVFP4 context directly on 16 GB GPUs** alongside ≈12 GiB 3.3 bpw weights without dropping to lossy 2-bit quantization, we introduce a lightweight **Compact Cold KV** projection head that compresses each of the 4 stored cold latents from `1536d → 1024d` before NVFP4 storage:

$$z_s = c_s W_{\text{down}}^{(s)} \in \mathbb{R}^{1024}, \qquad \hat{c}_v = \mathrm{NVFP4}(z_{s(v)}) W_{\text{up}}^{(v)} \in \mathbb{R}^{1536}, \qquad s \in \{0,1,2,3\}.$$

Initialized via exact closed-form block-orthogonal RHT-SVD (`97.8%–98.6%` variance retained on `c_5, c_23, c_29`; `95.0%` on `c_47`) and fine-tuned on native 10K–124K CoT trajectories, this cuts 1M cold KV memory and ultra-long decode read bandwidth by another **`33.3%`** (`3.38 → 2.25 GiB/1M`, **`4.00×`** pure-NVFP4 compression vs. Base).

Because both `4×1536` (`dual_epilogue.*`) and `4×1024` (`mrl36_cold.*`, **`24.18M` params = `46 MiB` BF16**) share 100% bit-identical base weights, MoE LoRAs, and Phase-A MLA/Attention LoRAs, **both modes ship inside one single release bundle** (`1.69 GiB` LoRA / `329 MiB` EXL3 `ced_extras.safetensors`) and toggle cleanly at runtime via `VLLM_INKLING_COLD_DIM=1536|1024`.

---

## 3. Decoupled Two-Phase Pure-KL LoRA Self-Distillation (≈45M Tokens)

All weights are adapted on frozen base parameters using **pure online full-vocabulary KL distillation** ($\mathcal{L} = \mathrm{KL}(p_{\text{Base}} \| p_{\text{CED}})$, `ce_weight = 0.0`, plus light `0.05` prefix KV MSE regularization):

- **Phase A — Hot-Zone 8-Source Recovery (`23M` tokens, `t_replay = 0`)**: Trains MLA projections, pass-specific Attention LoRAs (`r = 128`, `L5..L23`), MoE LoRAs (`r = 32`, `L5..L23`), and loop MessageGates on general reasoning/code/math trajectories, converging to held-out `val_asst_kl = 0.0045` (`Top-1 = 98.0%`).
- **Phase B — Cold-Prefix Adaptation (`22M` tokens, Phase A 100% Frozen)**: Freezes every single Phase-A parameter (guaranteeing **strictly `0.00000` bit drift** on short contexts!) and trains only the `~13M–24M` cold-prefix adapter parameters across a balanced, **strictly zero-leakage** long-context curriculum (`0` matches across 6,165 evaluation n-gram fingerprints):
  - **45%** native `10K–46K` Base on-policy `<|content_thinking|>` CoT (`959` trajectories),
  - **40%** native `64K–124K` Base on-policy CoT (`207` trajectories covering synthetic **Many-Shot In-Context Learning** with 150–400 demonstrations, full-book NarrativeQA, and stitched multi-document QA; 30% augmented with `pos_offset ∈ [0, 384K]`),
  - **15%** `64K` stitched code repositories + multi-hop variable-tracking tasks with random `pos_offset ∈ [0, 958K]` to ensure clean extrapolation up to **`1,048,576` tokens**.

---

## 4. KV Memory Scaling & Inference Throughput

![Pure Architectural KV Compression Ladder](../figures/fig2_kv_scaling_and_compression.png)

### 4.1 Pure-Architectural 1M KV Memory Scaling (Uniform NVFP4)

| Architectural Stage (Uniform NVFP4) | `32K` | `128K` | `256K` | `512K` | **`1M` Global (`+0.16` SWA)** | vs. Base NVFP4 | vs. Base BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base BF16** (`8×2048d` GQA) | `1.00 GiB` | `4.00 GiB` | `8.00 GiB` | `16.00 GiB` | `32.00 GiB` (`32.16`) | — | `1.0×` |
| **Base NVFP4** (`8×2048d` GQA) | `0.28 GiB` | `1.13 GiB` | `2.25 GiB` | `4.50 GiB` | `9.00 GiB` (`9.16`) | `1.00×` | `3.6×` |
| **+ MLA NVFP4** (`8×1536d`) | `0.21 GiB` | `0.84 GiB` | `1.69 GiB` | `3.38 GiB` | `6.75 GiB` (`6.91`) | **`1.33×`** | `4.7×` |
| **+ CED NVFP4 (`4×1536d`, Default)** | `0.11 GiB` | `0.42 GiB` | `0.84 GiB` | `1.69 GiB` | **`3.38 GiB`** (`3.53`) | **`2.67×`** | **`9.5×`** |
| **+ Compact Cold NVFP4 (`4×1024d`)** | **`0.07 GiB`** | **`0.28 GiB`** | **`0.56 GiB`** | **`1.13 GiB`** | **`2.25 GiB`** (`2.41`) | **`4.00×`** | **`14.2×`** |

### 4.2 End-to-End Prefill & Speculative Decode Throughput (Zero-Fork vLLM Plugin)

| Benchmark (`B = 1`, FULL CUDA Graph) | Official Base (`48v`) | **`Inkling-2-Mini-CED` (`36v`)** | Speedup |
|---|---:|---:|---:|
| Cold Prefill TTFT (`32K / 64K / 128K / 256K`) | `1.51 / 3.51 / 9.47 / 29.51s` | **`1.11 / 2.46 / 6.42 / 19.45s`** | **`1.36× / 1.42× / 1.47× / 1.52×`** |
| Decode + Official DFlash 2 (Code) | `433.3 tok/s` (`τ = 7.56`) | **`421.8 tok/s`** (`τ = 7.30`) | `0.97×` (`96.5%` acceptance) |
| Decode + Official DFlash 2 (Math) | `284.9 tok/s` (`τ = 5.19`) | **`290.0 tok/s`** (`τ = 5.29`) | **`1.02×`** (on par) |
| Decode + Official DFlash 2 (`8K–32K` Long) | `204.2 tok/s` (`τ = 2.79`) | **`538.8 tok/s`** (`τ = 2.99`) | **`2.64×`** |

---

## 5. Comprehensive Paired Evaluation

![End-to-End Speed & Paired Benchmarks](../figures/fig3_e2e_results.png)

### 5.1 Short / Medium Hot-Zone Reasoning (`668` Hard Problems)

Because Phase A is 100% frozen during Phase-B cold training, both `4×1536` and `4×1024` tiers produce **bit-identical** results on all short/medium benchmarks:

| Benchmark (`n`) | Official Base (`48v`) | **`CED 36v`** | Delta | Paired (`+W / -L`) |
|---|---:|---:|---:|---:|
| `LiveCodeBench v6` (`60`) | `65.00%` (`39/60`) | **`65.00%`** (`Hard 30% vs 20%`) | **`0.00 pp`** | `+3 / -3` |
| `AIME 2024` (`30`) | `80.00%` (`24/30`) | **`83.33%`** (`25/30`) | **`+3.33 pp`** | `+4 / -3` |
| `AIME 2025` (`30`, `avg@4 @ 28K`*) | `85.00%` (`25.5/30`) | **`85.83%`** (`25.75/30`, `cons@4: 90.0%`) | **`+0.83 pp`** | — |
| `BFCL Tool Calling` (`120`) | `82.50%` (`99/120`) | **`83.33%`** (`100/120`) | **`+0.83 pp`** | `+3 / -2` |
| `HumanEval+ Direct` (`164`) | `85.37%` (`140/164`) | **`85.37%`** (`140/164`) | **`0.00 pp`** | `+5 / -5` |
| `HumanEvalFix Think` (`164`) | `95.12%` (`156/164`) | `93.29%` (`153/164`) | `-1.83 pp` | `+2 / -5` |
| `MATH-500` (`100`, 16K) | `85.00%` (`85/100`) | **`90.00%`** (`90/100`, `-25%` tok) | **`+5.00 pp`** | `+7 / -2` |
| **6-Suite Strict Greedy Micro (`638`, `T=0.0`)** | `85.11%` (`543/638`) | **`85.74%`** (`547/638`) | **`+0.63 pp`** | — |
| **7-Suite Macro Average** | `82.57%` | **`83.74%`** | **`+1.17 pp`** | — |
| **7-Suite Weighted Micro (`668`)** | `85.10%` (`568.5/668`) | **`85.74%`** (`572.75/668`) | **`+0.64 pp`** | — |

*\*All suites except `AIME 2025` use strict greedy (`T=0.0`) decoding; `AIME 2025` uses `avg@4` (`T=0.6`, 28K budget) to curb single-sample variance. Under 1-shot 16K greedy (`T=0.0`) on `AIME 2025` (`76.67%` vs. `70.00%`), all-7 greedy micro/macro averages are `85.03% (568/668)` vs. `84.73% (566/668)` and `81.47%` vs. `81.38%`.*

### 5.2 Ultra-Long Exact Retrieval & Multi-Hop Tracking (`8K → 1M` RULER)

Every test places needles and 4-hop variable-tracking chains strictly inside the compressed cold prefix (`75%–99.8%` cold). Up to `128K` we run standard vLLM generation (`90` cases across `8K, 16K, 32K, 64K, 128K`); at `256K`, `512K`, and `1M` (`1,048,576` tokens), we evaluate exact 64-bit tiled greedy decoding (`27` cases: 3 tasks × 3 seeds per length):

| Context Length (`S-NIAH + MK-NIAH + 4-hop VT`) | Official Base (`48v`) | **`CED 4×1536` NVFP4 (`3.38G/1M`)** | **`Compact Cold 4×1024` NVFP4 (`2.25G/1M`)** |
|---|---:|---:|---:|
| `8K / 16K / 32K / 64K / 128K` (`90` cases) | `100.0%` | **`100.0%`** | **`100.0%`** |
| `256K` (`262,028` tok, `9` cases) | `100.0%` | **`100.0%`** | **`100.0%`** |
| `512K` (`524,172` tok, `9` cases) | `100.0%` | **`100.0%`** | **`100.0%`** |
| **`1M`** (`1,048,460` tok, `9` cases) | `100.0%` | **`100.0%`** | **`100.0%`** |
| **Total `8K → 1M` (`117` cases)** | **`100.0%` (`117/117`)** | **`100.0%` (`117/117`)** | **`100.0%` (`117/117`)** |

### 5.3 Cold-Prefix Hard Reasoning & Full-503 Official `LongBench-v2`

To eliminate the large sampling variance of small subsets (where `n = 30` Long questions has $\sigma \approx 9.1\%$), we evaluate **all 503 official `LongBench-v2` questions** (`180 Short + 215 Medium + 108 Long`, `effort = low`, `temp = 0.6, top_p = 0.95, seed = 2026`), alongside 32K forced-cold coding (`Cold-HumanEvalFix`) and math (`Cold-MATH500`) where the problem/buggy file is buried 24K tokens deep inside real multi-file repository distractors:

| Benchmark (`n`) | Official Base (`9.00G`) | **`CED 4×1536` Default (`3.38G`, `2.67×`)** | **`Compact Cold 4×1024` (`2.25G`, `4.00×`)** |
|---|---:|---:|---:|
| `Cold-MATH500 @ 32K` (`100`) | `85.00%` | **`86.00%`** (`+1.00 pp`) | **`86.00%`** (`+1.00 pp`) |
| `Cold-HumanEvalFix @ 32K` (`100`) | `92.00%` | **`93.00%`** (`+1.00 pp`) | **`94.00%`** (`+2.00 pp`) |
| **Full-503 `LongBench-v2` CoT Overall (`503`)** | **`55.07%`** (`1720s`) | **`54.08%`** (`-0.99 pp`, `1496s` **`1.15×` faster**) | **`52.49%`** (`-2.58 pp`, `1564s`) |
| — `Short < 32K` (`180`) | `65.00%` | **`69.44%`** (`+4.44 pp`) | **`65.00%`** (`0.00 pp`) |
| — `Medium 32K–100K` (`215`) | `54.88%` | `46.98%` (`-7.90 pp`) | `48.84%` (`-6.04 pp`) |
| — **`Long 100K–128K` (`108`)** | `38.89%` | **`42.59%`** (`+3.70 pp`) | **`38.89%`** (`0.00 pp`) |
| — `Single-Document QA` (`175`) | `50.86%` | **`56.00%`** (`+5.14 pp`) | `49.71%` (`-1.15 pp`) |
| — `Multi-Document QA` (`125`) | `56.80%` | `55.20%` (`-1.60 pp`) | **`59.20%`** (`+2.40 pp`) |
| — `Long In-Context Learning` (`81`) | `62.96%` | `56.79%` (`-6.17 pp`) | `54.32%` (`-8.64 pp`) |
| Full-503 `LongBench-v2` Direct (`effort = none`) | `46.92%` (`Long 47.2%`) | `42.94%` (`Long 43.5%`, `1.31×` faster) | `38.17%` (`Long 40.7%`) |

---

## 6. Deep-Dive Analysis & Scientific Ablations

### 6.1 Compact Cold KV Scaling Law (`1536 → 1024 → 768 → 512`)

![Compact Cold KV Scaling & Full-503 Comparison](../figures/fig4_compact_cold_scaling.png)

| Cold Tier (Uniform NVFP4) | 1M KV (vs NVFP4 / BF16) | `RULER 8K–128K` | `Cold-MATH @32K` | `Cold-HEFix @32K` | Full-503 `LB2` CoT | Strat-126 `LB2` CoT | `LB2` Direct (`503`) | Shipped? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Base (`8×2048`) | `9.00G` (`1.00× / 3.6×`) | `100.0%` | `85.0%` | `92.0%` | `55.07%` | `60.32%` | `46.92%` | Baseline |
| **`CED 4×1536`** | **`3.38G`** (`2.67× / 9.5×`) | **`100.0%`** *(1M)* | **`86.0%`** | **`93.0%`** | **`54.08%`** | `57.14%` | **`42.94%`** | **Default** |
| **`Compact Cold 4×1024`** | **`2.25G`** (`4.00× / 14.2×`) | **`100.0%`** *(1M)* | **`86.0%`** | **`94.0%`** | **`52.49%`** | `57.94%` | `38.17%` | **Compact** |
| `4×768` | `1.69G` (`5.33× / 19.0×`) | `100.0%` | `86.0%` | `93.0%` | — | `54.76%` | `39.76%` | Cliff study |
| `4×512` | `1.13G` (`8.00× / 28.4×`) | `100.0%` | `87.0%` | `85.0%` | — | `42.86%` | `37.57%` | Cliff study |

Pure retrieval (`RULER`) and isolated math (`Cold-MATH500`) remain 100% resilient even down to `4×512` (`1.13 GiB/1M`). However, complex long-document synthesis (`LongBench-v2`) exhibits a clear **degradation cliff at `r ≤ 768`** (`57.9% → 54.8% → 42.9%`, with `Cold-HEFix` dropping `-8 pp` at `4×512`). Accordingly, our unified release strictly ships **`4×1536` + `4×1024`**.

### 6.2 Per-Visit KL Attribution on Held-Out 128K In-Context Learning

To pinpoint the exact origin of the remaining `~0.047` KL gap between `CED 36v` and Official Base `48v` on 128K Many-Shot ICL, we perform exact single-visit and group oracle swaps on a `n=6` held-out 128K-ICL diagnostic subset (replacing one or more cold visits with exact 48-visit Base teacher KV while leaving all other visits compressed):

| Configuration / Oracle Swap on `CED 4×1536` (`n=6` subset) | Held-Out 128K-ICL KL | Top-1 Agreement | Δ KL vs. `CED 4×1536` NVFP4 | Attribution |
|---|---:|---:|---:|---|
| Exact 48v Teacher KV (all 8 visits) | `0.00609` | `98.29%` | `-0.04057` | Phase-A MLA ceiling |
| `CED 4×1536` **BF16** (no NVFP4) | `0.04729` | `94.00%` | `+0.00063` | **NVFP4 adds ~`0.000` KL!** |
| `CED 4×1536` **NVFP4** (reference) | `0.04666` | `94.29%` | `0.00000` | — |
| Swap `V5` / `V11` / `V17` / `V23` / `V29` (individually) | `0.0445–0.0477` | `93.8–94.4%` | `-0.0021 to +0.0010` | **Pass 1 & 2 visits are ≈99% exact!** |
| Swap `V35` alone | `0.03661` | `95.03%` | **`-0.01004`** | **25% of residual error** |
| Swap `V41` alone | `0.03949` | `94.29%` | **`-0.00717`** | **18% of residual error** |
| Swap `V47` alone | `0.03837` | `94.46%` | **`-0.00828`** | **21% of residual error** |
| **Swap `(V35, V41, V47)` jointly** | **`0.01544`** | **`96.29%`** | **`-0.03122`** | **`77%` of all error is skipped Pass 3!** |

This attribution establishes two clean facts:
1. **NVFP4 quantization error is negligible** (`0.04666` vs. BF16 `0.04729`; even at `4×1024`, NVFP4 adds only `+0.0003` KL over BF16).
2. **Retroactive reuse (`c_23 → V11`, `c_29 → V17`) is nearly lossless** (`≤ 0.002` KL). Exactly **`77%`** of the remaining discrepancy stems from predicting skipped Pass-3 representations (`V35, V41, V47`) forward from Pass 2—the fundamental compute-vs-fidelity trade-off of `36v` Looped-CED.

### 6.3 Curriculum Impact & Generalization Lesson (Held-Out KL vs. Full-503 OOD Accuracy)

| Phase-B Variant (`4×1536`, identical frozen Phase A) | Full `n=8` Val KL | **Full-503 `LB2` CoT** | `Long ICL` (`81`) | `Long 100–128K` (`108`) | `Cold-HEFix` |
|---|---:|---:|---:|---:|---:|
| Base `48v` (`9.00G`) | `0.0000` | `55.07%` | `62.96%` | `38.89%` | `92.0%` |
| `46K`-Only Cold CoT (no 128K ICL data) | `0.0554` | `49.70%` | `44.44%` | `37.96%` | `92.0%` |
| **Balanced `46K + 128K ICL` (`lr=4e-5`, low-rank only — Shipped)** | `0.0501` | **`54.08%` (`+4.38 pp`)** | **`56.79%` (`+12.35 pp`)** | **`42.59%`** | **`93.0%`** |
| + Nonlinear Depth-35 SwiGLU Enrichment Heads (`+15.7M` params*) | **`0.0474`** *(lowest!)* | `52.29%` (`-1.79 pp`) | `50.62%` | `41.67%` | `90.0%` |

*\*Section 6.2 measures exact oracle swaps on a `n=6` held-out 128K-ICL diagnostic subset (`0.04666`), whereas Section 6.3 reports the full `n=8` validation set (`0.0501`). The `+15.7M` enrichment ablation comprises `12.6M` SwiGLU parameters (`c1/c2_enrich_2p`) plus `3.1M` auxiliary `p2_proj[23,29]` parameters.*

Two critical post-hoc training lessons emerge:
1. **Native 128K Many-Shot ICL supervision is decisive**: Adding just 207 native 64K–124K Many-Shot ICL / full-book trajectories in a balanced `45/40/15` mix lifted Full-503 `LongBench-v2` by **`+4.38 pp`** (`49.70% → 54.08%`) and `Long ICL` by **`+12.35 pp`**.
2. **Low-rank inductive bias beats extra nonlinear capacity at 45M-token scale**: Adding `15.7M` nonlinear SwiGLU enrichment parameters (`12.6M` SwiGLU + `3.1M` `p2_proj`) feeding `L22` features into `c_1/c_2` achieved our lowest held-out validation KL (`0.0474`), yet **overfit the synthetic ICL distribution and dropped `-1.79 pp` on Full-503 `LongBench-v2`** (`54.08% → 52.29%`). Keeping the cold adapter strictly low-rank (`13.17M` params) with conservative `lr = 4e-5` delivered dramatically superior out-of-distribution generalization.

---

## 7. Deployment Notes & Limitations

- **Residual Limitations**: On Full-503 `LongBench-v2`, `CED 4×1536` still trails Base on the `Medium` (`32K–100K`) bucket (`47.0%` vs. `54.9%`) and `Direct` non-thinking mode (`42.94%` vs. `46.92%`), primarily due to skipped Pass-3 depth on dense multi-hop synthesis (`trunc = 69` vs. Base `51`).
- **vLLM Plugin vs. Local Packed-KV Engines**: Our reference `vllm_inkling` plugin dequantizes backbone weights to BF16 (`~53 GiB`, targeting 80 GB+ GPUs for reproducible evaluation and throughput benchmarking) and uses simulated NVFP4 quantization inside the 1536d KV buffer. Real 16 GB consumer GPU VRAM savings (`≈11.4 GiB` weights + `2.25–3.38 GiB` packed 1M NVFP4 KV) come from pairing the EXL3 3.3 bpw checkpoint with a natively packed NVFP4 KV engine (e.g., `flint-5080`).
- **Optional 2-Bit Quantization**: Native Randomized Hadamard Transform (RHT) 2-bit QAT is supported in the released weights (retaining `100.0%` RULER up to `1M` at `1.69 GiB/1M`), but incurs noticeable degradation on complex long-document CoT (`~52–53%`), so we recommend pure-NVFP4 (`4×1536` or `4×1024`) for production quality.
- **Ultra-Long Decode Serving Recommendation**: When deploying at `512K–1M` contexts, we recommend pairing our unified pure-NVFP4 checkpoint with training-free **`NoPE Quest + c_mean`** sparse attention in the inference engine to further reduce per-token decode KV read bandwidth.

---

## 8. Open-Source Release & Citation

Both unified checkpoints (`1536` Default + `1024` Compact in one bundle) and our zero-fork vLLM plugin are released under Apache 2.0:
- **LoRA Bundle (`1.69 GiB`)**: `Inkling-2-Mini-CED-LoRA` (`ced_adapter.safetensors` [`529 MiB`] + `moe_lora.safetensors` [`1.17 GiB`] + `ced_config.json` + standalone `merge_to_base.py`)
- **Quantized Local Bundle (`≈11.4 GiB` / `12.3 GB`)**: `Inkling-2-Mini-CED-EXL3-3.3bpw` (3.3 bpw EXL3 weights [`11.1 GiB`] + `ced_extras.safetensors` [`329 MiB`])

```bibtex
@misc{bai2026inkling2ced,
  title  = {Inkling-2-Mini-CED},
  author = {Yan Bai},
  year   = {2026},
  howpublished = {\url{https://github.com/ISEEKYAN/Inkling-2-Mini-CED}}
}
```
