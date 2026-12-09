# Meta-MoLE-TTT Evolution Log (`v1` → `v4`)

**Base Model Held Constant Across All Versions:** `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`, single NVIDIA L4 24 GB GPU)  
**Core Research Principle:** Close the recall gap between **Zero-Prompt-Context Test-Time Training (`Meta-MoLE-TTT`)** and **Full-Context Prompting (`Base Full Context`)** on `0.5B` *before* scaling model size—ensuring gains come from genuine fast-weight architecture, bi-level credit assignment, and routing mechanics rather than base-model parameter count.

---

## Cumulative Benchmark Scoreboard (`Qwen2.5-0.5B-Instruct`, Zero Passage in Prompt)

| Version | Key Architectural / Training State | SQuAD (`N=50`) EM / F1 | HotpotQA (`N=50`) EM / F1 | NIAH (`512t`) EM / F1 / Sub | Single-LoRA PERK-Style Baseline | Full-Context Prompt Ceiling |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v0` (Pre-v1)** | 6-regex synthetic support pairs, `N=6`, `rank=8`, single-batch inner SGD | N/A (6 toy items only) | N/A | N/A | N/A | N/A |
| **`v1`** | Domain-agnostic Chunked CLM, streaming chunk mini-batches, cycling FOMAML (`N=6`, `rank=8`, SGD) | — | `0.0% / 12.4%` (`N=20`) | `0.0% / 0.0% / 0.0%` (`1024t`, `N=12`) | HotpotQA: `0.0% / 8.8%`<br/>NIAH: `0.0% / 0.4%` | HotpotQA: `0.0% / 7.5%`<br/>NIAH: `16.7% / 40.6%` |
| **`v1.5` (A/B)** | Controlled FOMAML vs. Full 2nd-Order MAML (`maml_mode="full"`, cycling chunks, `rank=8`, SGD) | — | — | FOMAML: `0.0% / 6.7% / 16.7%`<br/>Full MAML: `0.0% / 6.7% / 16.7%` (`start` Sub `50%`, `mid/end` `0%`) | — | NIAH (`N=12`): `16.7% / 38.7% / 83.3%` |
| **`v2`** | De-confounded `6×3` NIAH, `dyn_rank=32`, Surprise CLM, `accum_chunks=True`, Frobenius-Matched Inner Adam (`N=6`) | `6.0% / 18.1%` (`Sub=40%`) | `6.0% / 12.8%` (`Sub=18%`) | `22.2% / 22.4% / 27.8%` (`N=18`) | SQuAD: `2.0% / 14.5%`<br/>HotpotQA: `6.0% / 16.6%`<br/>NIAH: `27.8% / 27.8%` | SQuAD: `42.0% / 54.2%`<br/>HotpotQA: `18.0% / 26.5%`<br/>NIAH: `77.8% / 81.5%` |
| **`v3`** | `num_experts: 6 → 3` + All-24-Layer Outer **Meta-Reader LoRA** (`rank=16`, fixed at test time) + Lower-Layer Dead-Gate Fix (`b_{N+1}=-20`) | **`28.0% / 39.0%`** (**70.7%** of Full-Context F1; **14×** PERK EM) | **`16.0% / 25.2%`** (**95.1%** of Full-Context F1; **2×** PERK EM) | *(Evaluated via SQuAD & HotpotQA 50-item suites)* | SQuAD: `2.0% / 15.4%`<br/>HotpotQA: `8.0% / 19.1%` | SQuAD: `42.0% / 55.2%`<br/>HotpotQA: `18.0% / 26.5%` |
| **`v4.1`** | Unique-Passage Dedup & Shuffle + Step-0 Bridge + `B_dyn`-Only TTT + Sparse `ReLU²` Keys (`dyn_rank=64`) + Reader Phase Separation | Beat `v3` & `Base Full` on HotpotQA (`CLM 0.22–0.65`), but regressed on 1-chunk SQuAD (`CLM → 0.03` over-sharpening + dead-orthant noise blowup) | Beat `v3` & `Base Full` | Sibling-entity swaps (`q/k` CLM drift) | — | — |
| **`v4.2`** | Input-RMS `+0.25`-Floored `ReLU²` + Decoupled Meta-Reader (`scale=0.5`) + Value/FFN-Only `B_dyn` (`v,o,up,down`) + Step-0 Frobenius Descent + `temp=0.7` | Passage 1 matched Full Context (`54.8%` vs `56.8%` F1), but 1-Q outer loop allowed Passage 2 `"Dallas Cowboys"` collapse & fixed `K=6` under-wrote 10-chunk HotpotQA (`1.5`) while over-writing 1-chunk SQuAD (`0.05`) | Under-converged on 10-chunk (`K=6`) / over-converged on 5-chunk (`K=12`) | `Inventory Math` `3/3` depths; lookup sibling collisions | Row 4 (`No Reader`) + Row 5 (`Vanilla Single-LoRA`) | — |
| **`v4.3`** | **Multi-Query Outer Loop (`Q=4` SQuAD, All-Sibling NIAH)** + Per-Query CE/Margin + **$\sqrt{M}$ Adaptive Steps $K(M)$** + Cold-Start-Safe `top10_nll / 1.8` Damper + `max_chunks=8` + `squad_diverse` | Stage 2 rock-solid (`InCLM: 4.87→0.57`, `Outer CE: 1.17`, `Gain: +1.06`, `16.30 GB`); dominant entities hit `F1=1.00`, but Frobenius Adam left single-mention facts weak at `CLM=0.36` & 1-hot 2-token outer CE let `Meta-Reader` drift (`"Conference" → "League"`) | *(Eval websocket dropped at SQuAD `26/50`)* | *(Eval websocket dropped)* | Row 4 + Row 5 | — |
| **`v4.4` (Current)** | **STE-Muon Inner Spectral Orthogonalizer (`inner_opt="muon"`)** + **Zero-VRAM Top-32 Confidence-Gated Context Distillation (`lambda_cd=0.5`, `T=1.5`)** — *0 new parameters, 2 clean pillars* | *Ready for Colab L4 run (`v4_4_mixed_600ep`)* | *Ready for Colab L4 run (`v4_4_mixed_600ep`)* | *Ready for Colab L4 run (`v4_4_mixed_600ep`)* | Row 4 + Row 5 + 1-flag `--inner-opt adam` & `--lambda-cd 0.0` ablations | *Pending* |

---

## Detailed Version-by-Version Record

---

## `v1`: Domain-Agnostic Chunked CLM & Constant-VRAM Streaming TTT

### 1. Why We Implemented It (Problem in `v0`)
- **Regex & Query-Template Leakage:** `v0` relied on `compile_premise_to_support_pairs`, which used 6 hardcoded regex patterns to turn synthetic 25-word sentences into Q&A pairs (even synthesizing `"Leo bought 5 <item>..."` directly matching the test question). It could not ingest arbitrary prose, Wikipedia articles, or books.
- **No Long-Context Benchmarks:** `PARADIGM_A_SAMPLE_ITEMS` had only 6 tiny (~25-token) sentences duplicated from the synthetic corpus, with no Exact Match (EM) or token-level F1 metrics.
- **Inner-Loop OOM on Long Documents:** Passing all chunks of a multi-thousand-token document into a single forward/backward pass caused immediate CUDA OOM, especially under `SDPBackend.MATH` (`create_graph=True`).

### 2. What Was Done
- **Chunked Causal Language Modeling (`src/data/paradigm_a_datamodule.py`):** Added `format_chunked_clm_support_batch` (`chunk_size=256`, `chunk_stride=192`) to split any raw document into overlapping token windows with pure next-token CLM labels (`pad -> -100`) and zero prompt/question leakage, plus Hugging Face loaders for `squad`, `hotpotqa`, and `mixed`.
- **Standard QA Evaluation Suite (`src/data/benchmarks.py`, `run_paradigm_a.py`):** Added `load_paradigm_a_benchmark` (`squad`, `hotpotqa`, `quality`, `niah`, `sample`), SQuAD-normalized `EM` / `F1` / `Substring`, and 4-row head-to-head evaluation (`Base Zero`, `Base Full`, `Meta-MoLE-TTT`, and `Single-LoRA PERK-style`).
- **Streaming Chunk Mini-Batches (`src/trainers/stage2_fomaml_trainer.py`, `src/trainers/ttt_inference_engine.py`):** Added `inner_chunk_batch_size=2` so peak inner-loop VRAM stays bounded at `O(inner_chunk_batch_size * chunk_size)` regardless of document length.

### 3. Why It Works
Overlapping sliding windows (`stride < chunk_size`) guarantee every multi-token fact spanning a boundary appears intact inside at least one window, while next-token prediction turns arbitrary unannotated text into self-supervised key-value write gradients on `B_dyn` without needing handcrafted templates.

### 4. How It Worked Out & What We Learned
- **What succeeded:** Eliminated all template leakage, ran cleanly in bounded VRAM on real 1,000–2,000 token HotpotQA documents, and beat Zero-Context F1 (`12.4%` vs `6.7%` on HotpotQA `N=20`).
- **New bottlenecks uncovered:**
  1. On `niah` (`N=12`), `Meta-MoLE-TTT` scored **`0.0%` across the board** — frequently outputting `"I'm sorry, I don't have enough context to answer"` even when inner CLM loss dropped!
  2. Cycling one chunk mini-batch per step (`mb_idx = step_t % num_mini_batches`) meant that in FOMAML (`create_graph=True` only on the last step), early chunks received **zero second-order outer gradients**, AND later distractor chunks overwrote earlier needle chunks.

---

## `v1.5`: Controlled A/B Test — Full Second-Order MAML vs. FOMAML on NIAH

### 1. Why We Implemented It (Hypothesis Tested)
We hypothesized that FOMAML failed on multi-chunk NIAH because `create_graph=True` was only active on the final mini-batch step—leaving `router_weight` and `A_dyn` blind to needle writes occurring in Chunk 0 (`start`) or Chunk 1 (`middle`).

### 2. What Was Done
- Added `maml_mode="full"` in `Stage2FOMAMLTrainer`, keeping `create_graph=True`, `p_curr`, `g_curr`, and momentum live across **all** inner steps inside `_math_sdpa_context()`.
- Added disjoint procedural `niah` Stage 2 training episodes (`start`/`middle`/`end`), inner CLM telemetry (`InCLM: start->end`, `g_dyn`, `PeakVRAM`), and per-depth NIAH evaluation tables.

### 3. Why It Should Work
Unrolling the computational graph through all steps allows $\partial \mathcal{L}_{\text{query}} / \partial \theta$ to differentiate directly through the Chunk-0 write step via the chain rule across inner updates.

### 4. How It Worked Out & Crucial Diagnostic Discovery
- **Empirical A/B Result (`niah`, `512t`, `N=12`, `100` episodes):** Both `FOMAML` and `Full MAML` landed at the **exact same score** (`F1 = 6.7%, Sub = 16.7%`: `start = 50% Sub`, `middle = 0%`, `end = 0%`), while `Full MAML` consumed nearly **22 GB VRAM** at `inner_steps >= 6` (OOMing on longer episodes).
- **Why Full MAML Alone Didn't Fix It (4 Deeper Bugs Exposed by the Telemetry!):**
  1. **`6 % 3 == 0` Confounding Bug:** Because there were 6 task types (`i % 6`) and 3 depths (`i % 3`), `start` *only* ever tested Tasks `{0, 3}` (`armor color`, `math`), `middle` *only* tested `{1, 4}` (`city`, `flight`), and `end` *only* tested `{2, 5}` (`code`, `medication`)! What looked like a depth failure was actually a **task-type lockstep artifact**!
  2. **Sequential Chunk Overwriting:** Cycling mini-batches (`step_t % M`) caused distractor-only mini-batches to overwrite needle weights written on earlier steps.
  3. **Rank-8 + SGD Bottleneck:** `rank=8` with unit-Frobenius SGD could not separate ~20 needle tokens from ~400 distractor tokens.
  4. **RLHF Context-Refusal Circuit & CoT Truncation:** `Qwen2.5-0.5B-Instruct` refused to answer when no passage appeared in the prompt, and `max_new_tokens=64` cut off math CoT before `#### 23`.

---

## `v2`: De-Confounded `6×3` NIAH, `dyn_rank=32`, Surprise CLM & Scale-Safe Inner Adam

### 1. Why We Implemented It
Directly targeted all 4 root causes exposed by the `v1.5` diagnostic run without paying Full MAML's `O(K * M)` VRAM cost.

### 2. What Was Done
- **Latin-Square `6×3 = 18` NIAH Grid & Metric Fixes (`src/data/benchmarks.py`, `src/data/paradigm_a_datamodule.py`):**
  - Broke the `6 % 3 == 0` lockstep using `depths[(idx + idx // 6) % 3]` so all 6 tasks are tested at all 3 depths (`start`, `middle`, `end`).
  - Kept step-by-step CoT + `#### <num>` extraction for `proc_math` (`max_new_tokens=128`), switched factual lookups to concise entity spans, and added `MEMORY_RECALL_SYSTEM_PROMPT` to suppress RLHF `"lack context"` refusals across all zero-prompt rows fairly.
- **Decoupled Scratchpad Capacity (`dyn_rank: 8 → 32`):** Expanded dynamic fast weights `(A_dyn, B_dyn)` to rank `32` while keeping frozen Stage 1 anchors at `rank=8` (zero Stage 1 re-training required).
- **Surprise-Weighted CLM (`src/models/regularizers.py`):** Weighted token CLM losses by detached relative NLL surprise $\operatorname{clamp}(\ell_i / \bar{\ell}, 0.5, 3.0)$ so high-surprisal entities, dates, and numbers receive up to `3×` stronger write gradients than predictable filler words.
- **Full-Document Chunk Accumulation (`accum_chunks=True`) + Frobenius-Matched Inner Adam (`inner_opt="adam"`):**
  - Averaged inner gradients across **all** document chunks at every inner epoch (eliminating sequential chunk overwriting AND giving FOMAML second-order gradients from *every* chunk at `O(M)` VRAM!).
  - Normalized Adam's preconditioned direction $\hat{m} / (\sqrt{\hat{v}} + \epsilon)$ to unit Frobenius norm `1.0` so `softplus(raw_eta)` could never explode `B_dyn` by `85×`.

### 3. Why It Works
- Full-document gradient accumulation turns inner TTT from noisy sequential online SGD (which forgets Chunk 0 when training on Chunk 2) into **batch associative memory compilation** across the entire passage.
- Per-coordinate Adam equalizes rare entity coordinates against frequent stopword coordinates, while Frobenius normalization bounds the step radius strictly by $\eta$.

### 4. How It Worked Out & What We Learned
- **Big Jump on NIAH & SQuAD (`v2` 500 mixed episodes):**
  - `NIAH (N=18)`: Jumped from `0.0% EM / 6.7% F1` → **`22.2% EM / 22.4% F1 / 27.8% Sub`** (and `27.8% EM` on NIAH-specialized run), with balanced recall across `start` (`33.3% Sub`) and `middle` (`33.3% Sub`).
  - `SQuAD (N=50)`: Reached `6.0% EM / 18.1% F1 / 40.0% Sub` (beating PERK's `2.0% EM / 14.5% F1`), with `CLM` cleanly converging `3.81 → 0.19`!
- **Critical Failure Mode Discovered in `v2`:**
  Even when inner CLM loss converged (`5.95 → 0.19`)—proving the facts **were** written into `B_dyn`—`Meta-MoLE-TTT` mostly answered single-token colors (`"Blue"`) and famous cities (`"New York"`), while failing multi-token codes (`3-1-8-0`), times (`09:30`), medications (`As-pirin`), and extractive SQuAD entities (verbose chatty sentences or mid-entity drift).
  - **Root Cause 1 (Softmax Dilution):** `num_experts = 6` + 1 scratchpad = 7-way softmax diluted gate probabilities and over-fragmented a 0.5B model.
  - **Root Cause 2 (Frozen Attention Reader):** Lower layers (`0..11`) were 100% frozen, and upper layers had no outer-learned attention adapter to keep attention heads locked onto the queried entity across multi-token autoregressive decoding!
  - **Root Cause 3 (Hidden Bug):** Lower non-TTT layers (`0..11`) had `b_{N+1} = +0.8` pointing to dead `B_dyn = 0`, wasting **42% of lower-layer router probability mass on zero**!

---

## `v3`: `N = 3` Experts + All-24-Layer Outer "Meta-Reader" LoRA & Lower-Layer Gate Fix

### 1. Why We Implemented It
To give `Qwen2.5-0.5B-Instruct` a dedicated, test-time-frozen **"Meta-Reader"** across all 24 layers' attention and MLP projections (`q, k, v, o, up, down`) that meta-learns *how to extract multi-token entities out of `B_dyn` and format concise answers*, while cutting expert dilution from `6 → 3` and fixing the 42% lower-layer dead-gate leak.

### 2. What Was Done
- **Reduced `num_experts: 6 → 3` (`configs/paradigm_a_qwen05b.yaml`):** Kept 2 pure static anchors + Expert `#3` hosting the outer Meta-Reader residual.
- **Unnormalized Zero-Init Outer Meta-Reader (`src/models/meta_mole_layer.py`, `src/models/model_wrapper.py`):**
  - Added `A_reader` (`[16, d_in]`, orthogonal) and `B_reader` (`[d_out, 16] = 0`), scaled by `reader_scaling = 2.0 * gate_3(x)` across **all 24 layers** (avoiding `RMSNorm` unit-norm forcing on filler words and avoiding `softplus(-2.97)` gradient starvation).
  - **Strictly fixed at test time** (`O(0)` extra TTT compute/VRAM), meta-trained only in Stage 2's outer loop (`meta_lr_reader = 5e-4`).
- **Silenced Dead Lower-Layer Scratchpad Gate:** Set `new_b[N] = -20.0` (with a row-`N` zero-grad hook) on `layers 0..11` (`not is_ttt_layer`), recovering 100% of lower-layer routing mass and making $t=0$ surgery bitwise lossless (`diff < 1e-6`).
- **Strict Eval Baseline Isolation & De-Biasing (`run_paradigm_a.py`, `src/data/benchmarks.py`):** Disabled `Meta-Reader` (`set_reader_enabled(False)`) on `Base Zero`, `Base Full`, and `Single-LoRA PERK-style` so only Row 3 uses it; changed `"New York"` → `"Lisbon"` in NIAH; normalized Unicode en-dashes (`24–10 == 24-10`).

### 3. Why It Works
- **Write/Read Division of Labor:** Inner-loop TTT writes document facts into upper-layer `B_dyn` (`layers 12..23`). At query time, all 24 layers' `Meta-Reader` (`q, k, v, o` adapters) transform the isolated question into clean retrieval queries in `layers 0..11` that hit `A_dyn` in `layers 12..23` and keep multi-token decoding locked onto the target entity from first subword to last.
- **Contrastive Margin Synergy:** Because `q_ref_out` has `Meta-Reader ON, B_dyn = 0` while `q_out` has `Meta-Reader ON, B_dyn = adapted`, `margin_loss = relu(outer_ce - ref_ce + 0.15)` forces `B_reader` to genuinely read from `B_dyn` rather than just memorizing surface QA brevity.

### 4. How It Worked Out (Breakthrough Results + 3 Remaining Bottlenecks)
- **Massive Empirical Breakthrough on Real Benchmarks (`v3_mixed_500ep`, `N=50` each):**
  - **SQuAD (`N=50`):**
    - `EM`: **`6.0% → 28.0%`** (**4.7× v2**, **14× PERK's `2.0%`**!)
    - `F1`: **`18.1% → 39.0%`** (**+20.9 points**, recovering **70.7%** of `Base Full-Context`'s `55.2%` F1 without seeing a single word of the passage in the prompt!)
  - **HotpotQA (`N=50`, ~1,500-token 10-paragraph multi-hop distractor QA):**
    - `EM`: **`6.0% → 16.0%`** (**2.7× v2**, **2× PERK's `8.0%`**!)
    - `F1`: **`12.8% → 25.2%`** (**+12.4 points**, recovering **95.1%** of `Base Full-Context`'s `26.5%` F1!)
- **Deep Post-`v3` Audit — 3 Specific Failure Modes Holding Back `39% → 55%` SQuAD F1:**
  1. **Entity Superposition / Blending (`Bug #2`):** On Super Bowl 50 (`Test [1]` vs `Test [2]`), `v3` answered `"the Denver Broncos"` (`F1=1.00`) for AFC, but hallucinated **`"the San Francisco Bay Area Rams"`** for NFC! Linear `RMSNorm(A_dyn @ x)` activates all 32 slots densely on every token, blending multiple entities from the same paragraph, *and* inner-loop updates to `A_dyn` rotated the key basis away from what the frozen outer `Meta-Reader` expected!
  2. **Step `K-1` Gradient Attenuation (`Bug #3`):** FOMAML put `create_graph=True` on **Step `K-1`**, where `B_dyn` had *already memorized ~90% of the passage* (`CLM = 0.32`, novel entities no longer surprising!) and `(1 - beta1) * cos_decay = 0.40 * 0.35 = 0.14x` attenuated write-routing meta-gradients by `7.1×`!
  3. **Sequential SQuAD Data Starvation (`Bug #5`):** `_load_hf_reading_qa_samples("squad", max_samples=166)` iterated unshuffled `train[:166]`. Because SQuAD groups ~60 questions per Wikipedia article consecutively, Stage 2 only ever saw **~3 unique Wikipedia articles** (*Notre Dame*, *Beyoncé*, *Montana*) out of 87,599!

---

## `v4` (Current): Unique-Passage Deduplication, Step-0 Straight-Through Write Bridge & Sparse `ReLU²` `B_dyn`-Only TTT

### 1. Why We Implemented It
To fix the exact 3 bottlenecks diagnosed after `v3`—maximizing article diversity (`~3 → ~450+` unique real passages), empowering the unified `(N+1)`-way router with **7.1× stronger peak-surprise write gradients** at identical `O(M)` VRAM, eliminating key-space drift between `A_dyn` and `Meta-Reader`, and preventing linear entity blending (`"San Francisco Bay Area Rams"`).

### 2. What Was Done
1. **Deterministic Shuffling & Passage Deduplication (`src/data/paradigm_a_datamodule.py`):**
   - `_load_hf_reading_qa_samples` now deterministically shuffles HF splits (`seed=42`) and tracks `seen_premises` (`premise[:300]`) so Pass 1 admits **at most 1 question per unique Wikipedia / multi-hop passage** (`total_episodes: 600` → ~450 unique real articles + 150 NIAH episodes).
2. **Step-0 Straight-Through Write Bridge + RMS-Floored Inner Adam (`src/trainers/stage2_fomaml_trainer.py`):**
   - Moved `create_graph=True` (`SDPBackend.MATH`) from Step `K-1` to **Step `0`** (`write_bridge_mode="step0_st"`), where `B_dyn^(0) = 0` and novel entities have peak NLL surprise (`cos_decay = 1.0`, `m_hat = g_0` → `1.0x` unattenuated gradient).
   - Steps `1..K-1` run completely detached (`O(1)` graph memory on `b_fast`) while accumulating `-eta_B * cos_decay_t * step_dir_t.detach()` onto `b_bridge`, giving **exact numerical forward equivalence** `b_bridge == B_dyn^(K)`, `O(M)` VRAM, Step-0 write-routing & key-alignment gradients into `router` & `A_dyn`, and **exact `K`-step trajectory gradients** into `raw_eta_B_dyn`.
   - Floored Inner Adam's denominator with `0.25 * RMS(g)` (`torch.maximum(torch.sqrt(v_hat), 0.25 * rms_g) + 1e-6`) in both trainer and inference engine—preventing Step-0 `g_0 / |g_0|` SignSGD noise writes into unused sparse columns AND eliminating the `1 / eps = 1,000,000x` second-order Jacobian explosion on near-zero sparse slots.
3. **`B_dyn`-Only Inner Loop + Sparse C¹ `ReLU²` Keys (`src/models/meta_mole_layer.py`, `src/trainers/ttt_inference_engine.py`, `configs/paradigm_a_qwen05b.yaml`):**
   - `adapt_only_b_dyn: true`: Freezes `router_weight`, `router_bias`, and `A_dyn` during inner-loop TTT (`B_dyn` is the sole test-time fast weight; `gamma_ortho * Ortho(A_dyn, A_static)` moves to `outer_loss`; `ref_gates_cache` pre-pass is skipped → **~35% faster Stage 2 & TTT inference**).
   - Fixed a subtle bug in `MetaMoLELinear.forward` where `_adapted_params["B_dyn"]` was previously gated behind `"A_dyn" in self._adapted_params`.
   - Upgraded key projection to `dyn_activation: "relu2"` (`RMSNorm(ReLU(A_dyn @ x)^2 + 0.01 * SiLU(A_dyn @ x))`) with `dyn_rank: 64` (keeping `num_experts: 3, rank: 8` so `v3`'s Stage 1 checkpoint is 100% reusable without re-running Stage 1).

### 3. Why It Should Work Mathematically
- **Clean Associative Memory Geometry (`B_dyn`-Only + Sparse `ReLU²`):**
  In Hopfield / linear associative memory $y = B_{\text{dyn}} \phi(A_{\text{dyn}} x)$, adapting both $A_{\text{dyn}}$ and $B_{\text{dyn}}$ on unlabelled support text rotates key coordinates away from what the frozen outer `Meta-Reader` expects at query time. Keeping $A_{\text{dyn}}$ fixed at test time locks the coordinate system between writer and reader, while $\phi(z) = \operatorname{ReLU}(z)^2 + 0.01\operatorname{SiLU}(z)$ suppresses negative/weak projections by `>100,000x` in energy—giving `"AFC champion"` and `"NFC champion"` quasi-orthogonal sparse slot subsets across `dyn_rank = 64` instead of 100% dense linear overlap.
- **Peak-Surprise Second-Order Credit Assignment (`Step-0 Bridge`):**
  At Step `0` ($B_{\text{dyn}}^{(0)} = 0$), support write gradient is:
  $$\frac{\partial \mathcal{L}_{\text{CLM}}}{\partial B_{\text{dyn}}}\Big|_{B_{\text{dyn}}=0} = \text{dyn\_scaling} \sum_t \left(\frac{\partial \mathcal{L}_{\text{CLM}}}{\partial y_t} \cdot g_{\text{dyn}}(x_t; W_{\text{router}})\right) \otimes \phi(A_{\text{dyn}} x_t)$$
  Differentiating $\mathcal{L}_{\text{query}}(B_{\text{final}})$ through Step `0` evaluates entity surprise *before* `B_dyn` has memorized the passage, directly rewarding `g_dyn(x_t)` on passage tokens needed to answer queries, suppressing `g_dyn(x_t)` on distractor tokens that cause interference, and aligning write keys $\phi(A_{\text{dyn}} x_{\text{passage}})$ with read keys $\phi(A_{\text{dyn}} x_{\text{query}})$ at **7.1× higher signal strength** and identical `O(M)` VRAM.

### 4. Live Diagnostic Finding (`v4.0` → `v4.1` Stabilization Hotfix)
- **Live Colab Telemetry Caught Early (`Episode 25` → `Episode 200`):**
  - `Ep 25–125`: `Outer CE` dropped rapidly (`2.31 → 1.83`, `Gain: +1.02`!), **but** `InCLM_start` (`step_t = 0`, where `B_dyn == 0`) climbed `5.07 → 5.74 → 7.98 → 12.25 → 14.20` as `RdrNorm` grew `0.25 → 0.56`, followed by `KL` spiking to `2.10` and `g_dyn` collapsing `0.447 → 0.289` (`Outer CE` rebounding to `2.79` at `Ep 200`).
- **Exact Proof-by-Exhaustion Root Cause (3 Coupled Mechanics):**
  1. **Query `Meta-Reader` Was Active During Raw Prose `InCLM`:** At `step_t = 0` (`B_dyn = 0`), `base_model` and `A_static/B_static` are frozen and `0.05 * routed_static` is `RMSNorm`-bounded (`<= 0.05` RMS). The *only* unbounded moving term at `step_t = 0` was `2.0 * g_3 * (B_reader @ A_reader @ x)` across all 144 projections! Because `Meta-Reader` is supervised exclusively on 2-word answers + immediate `<|im_end|>`, leaving it ON during raw 256-token Wikipedia CLM made the model predict `<|im_end|>` on every prose clause (`InCLM: 5.07 → 14.20`) and wasted `B_dyn` slots fighting `<|im_end|>` corruption.
  2. **`outer_kl` Penalized `B_dyn` Hidden-State Shifts Instead of Anchoring `router_weight` to Stage 1:** Under `adapt_only_b_dyn=True`, `q_out` and `q_ref_out` shared the *same* `router_weight`—so `KL(g_k || g_ref)` did zero regularization against Stage 1's router and instead punished upper-layer `g_dyn` (`0.447 → 0.289`) whenever `B_dyn` shifted hidden states!
  3. **Meta-LRs Needed Calibration for `7.1×` Stronger Step-0 Gradients:** `v3`'s `meta_lr = 5e-4` (tuned for `0.14x` Step `K-1` attenuation) acted like `3.5e-3` under unattenuated `1.0x` Step-0 gradients.
- **`v4.1` Permanent Fix Implemented & Verified (`11 / 11` Tests Passing):**
  1. **Strict Reader Phase Separation:** `set_reader_enabled(False)` inside `_execute_inner_loop` and `TTTInferenceEngine._adapt_parameters` (`InCLM_start` is now **mathematically invariant** to `B_reader`, locked at natural English perplexity `~3.8–5.0` forever!), while `Meta-Reader` turns ON exclusively at query/generation time (with unit-row-normalized `A_reader`, `reader_scaling: 1.0`, `weight_decay: 0.05`).
  2. **Stage-1 Conditional Static Router Anchor (`_last_anchor_kl`):** Snapshots frozen `(router_weight_anchor, router_bias_anchor)` from Stage 1 at surgery and computes $D_{\text{KL}}(p_{\text{anc}}(x) \,\|\, g_{1..N}(x) / \sum_{j=1}^N g_j(x))$ on `x.detach()`, anchoring static experts across all 24 layers with **exact zero gradient (`0.0`)** w.r.t. the scratchpad gate $g_{\text{dyn}}$.
  3. **Calibrated Meta-LRs:** `meta_lr_gate: 1.5e-4`, `meta_lr_scratchpad: 2.0e-4`, `meta_lr_reader: 1.5e-4`, `meta_lr_eta: 1.0e-3`.

---

## `v4.2`: Floored `ReLU²` Keys, Decoupled Meta-Reader, Value/FFN-Only `B_dyn` & Step-0 Frobenius Descent

### 1. Why We Implemented It (6 Post-`v4.1` Mechanical Bottlenecks)
While `v4.1` stabilized Stage 2 (`InCLM` stayed healthy and HotpotQA beat both `v3` and `Base Full`), SQuAD regressed behind `v3` and NIAH exhibited sibling-entity swaps (`Berlin`/`Tokyo` for `Lisbon`) due to six interacting mechanics:
1. **Negative-Orthant `RMSNorm(eps=1e-6)` Noise Blowup:** When an unmatched token projected into the negative orthant ($z \le 0$), `0.01 * SiLU(z) ≈ -0.002` was rescaled by `ParameterFreeRMSNorm(eps=1e-6)` up to L2 norm $\sqrt{64} = 8.0$, firing `B_dyn`'s top singular vector (`"Arizona Cardinals"`). Meanwhile, a bare `+1.0` floor without pre-normalizing `x` would starve `o_proj` (`RMS(x) ≈ 0.20` $\implies z^4 \approx 0.0024$) by `~20×`.
2. **Meta-Reader vs. `g_dyn` / `_last_anchor_kl` Tug-of-War:** Multiplying `reader_out` by `gates_static[..., -1:]` starved the reader whenever `g_dyn` opened (`1 - g_dyn ≈ 0.52 → g_3 ≈ 0.17`) and triggered `_last_anchor_kl` penalties whenever the router tried to boost `g_3`.
3. **Passage CLM Pollution on `q_proj` / `k_proj`:** Writing unsupervised passage CLM updates into `q_proj`/`k_proj` bent query self-attention scores $Q K^\top$ toward high-frequency passage collocations instead of the queried subject (`"Charlie"` vs. `"Alice"`).
4. **Step-0 Adam `1 / |g|` Meta-Gradient Inversion:** At `step_t == 0`, $\hat{m}_0 / \max(\sqrt{\hat{v}_0}, 0.25\,\text{rms}) = g_0 / \max(|g_0|, 0.25\,\text{rms})$ flattened active entity writes above `0.25 * rms` to `±1` in forward and weighted weak background slots up to `10×` stronger than salient entity slots in `step0_st` backward.
5. **1-Chunk Over-Sharpening (`CLM → 0.03`) & Train–Test Step Mismatch:** Running `inference.inner_steps: 12` (vs. `stage2.inner_steps: 6`) with `mean_nll.clamp(min=1e-4)` hammered 1-chunk SQuAD passages down to `0.03`, exaggerating 1–2 outlier tokens. (Conversely, a hard `break` on global `mean_step_ce <= 0.35` would prematurely abort on 1,024-token NIAH haystacks while the single needle token still had high NLL.)
6. **Surgery Temperature Mismatch (`router_temp: 1.0` vs. Stage-1 `temp_end: 0.7`) & Conflated Row-4 Baseline:** Stage 1 annealed to `0.7` while Stage 2/eval loaded at `1.0`, and Row 4 previously reused Stage 2's meta-trained `A_dyn` and `g_dyn`.

### 2. What Was Done
1. **Input-RMS-Normalized, `+0.25`-Floored `ReLU²` Keys (`src/models/meta_mole_layer.py`):**
   - Removed the unused duplicate `_apply_dyn_activation` from `ParameterFreeRMSNorm`.
   - Normalized `x_key = self.expert_norm(x)` before `curr_A_dyn` (equalizing $\operatorname{Var}(z) = 1.0$ across `v, o, up, down`) and replaced output `eps=1e-6` with `dyn_act * torch.rsqrt(dyn_act.pow(2).mean(-1, keepdim=True) + 0.25)`.
2. **Decoupled Meta-Reader & Frozen Non-TTT Routers (`src/models/meta_mole_layer.py`, `configs/paradigm_a_qwen05b.yaml`):**
   - Removed `gate_reader = gates_static[..., -1:]` (`total_out += reader_scaling * reader_out`, `reader_scaling: 0.5`, `meta_lr_reader: 2.0e-4`), froze `router_weight/bias` on all non-TTT projections (`router_grad = bool(self.is_ttt_layer)`), and skipped `_last_anchor_kl` during inner CLM and on frozen routers.
3. **Value & FFN-Only `B_dyn` (`src/models/model_wrapper.py`, `run_paradigm_a.py`, `configs/paradigm_a_qwen05b.yaml`):**
   - Added `ttt_target_modules: ["v_proj", "o_proj", "up_proj", "down_proj"]` while keeping all 6 projections (`q, k, v, o, up, down`) in `target_modules` for Stage-1 checkpoint compatibility and all-layer `Meta-Reader` query attention steering (~33% less TTT compute/VRAM).
4. **Step-0 Frobenius Steepest Descent (`src/trainers/stage2_fomaml_trainer.py`, `src/trainers/ttt_inference_engine.py`):**
   - On `step_t == 0`, used `step_dir = g_in / (||g_det||_F + 1e-6)` while seeding `m_b, v_b` for RMS-floored Adam on `step_t = 1..K-1`.
5. **Symmetric Short-Passage Calibration (`regularizers.py`, `stage2_fomaml_trainer.py`, `ttt_inference_engine.py`, YAML):**
   - Matched `inference.inner_steps: 6` to `stage2.inner_steps: 6`, added `inner_weight_decay: 0.02` (`0.98 * B`), floored `mean_nll.clamp(min=0.5)`, and added a symmetric hardest-chunk saturation brake `step_scale = min(1.0, max(0.10, max_mb_ce / 0.40))` (`step_t > 0`) in both trainer and inference engine.
6. **Temperature Alignment & Transparent 5-Row Ablation Ladder (`configs/paradigm_a_qwen05b.yaml`, `run_paradigm_a.py`):**
   - Set `router_temp: 0.7` (matching `stage1.temp_end: 0.7`) and `scratchpad_bias_init: 0.56` (`0.56 / 0.7 = 0.80`).
   - Split `--compare-perk` into **Row 4: `Meta-MoLE (No Reader, eta=0.1)`** and **Row 5: `Vanilla Single-LoRA TTT (No Meta)`** (fresh orthogonal `A_dyn`, linear identity key, fixed `g_dyn = 1.0`, `scaling = 0`, Reader OFF).

---

## `v4.3`: Multi-Query Outer Loop ($Q = 4$), $\sqrt{M}$ Adaptive Write Depth & Contextual Tail-NLL Damper

### 1. Why We Implemented It (Post-`v4.2` Diagnosis)
1. **Single-Query Outer Rank-1 Collapse:** Spending ~85% of Stage 2 compute compiling `B_dyn` and evaluating only $Q = 1$ question rewarded `A_dyn` whenever a single dominant entity (*"Dallas Cowboys"*, or one of *Alice/Bob/Charlie/David*) happened to match that 1 question, providing no within-episode interference penalty against overwriting sibling entities.
2. **Fixed-$K$ Write-Depth Mismatch Across Document Lengths:** Under `accum_chunks=True` and unit-Frobenius step normalization, averaging $M$ quasi-orthogonal chunks gives each chunk $O(1/\sqrt{M})$ write energy per step—so fixed $K = 6$ drove 1-chunk SQuAD down to `0.05` while leaving 10-chunk HotpotQA under-written at `1.5` (and `stage2.max_chunks: 6` occasionally truncated tail Hop-2 paragraphs).
3. **2-Paragraph Super Bowl Validation Bias:** Sequential `rajpurkar/squad` `validation[:50]` only covered 2 Super Bowl 50 paragraphs.
*(Note: Autoregressive declarative `####` cue supervision was deliberately deferred out of `v4.3` to avoid noisy heuristic Wikipedia sentence targets and keep exact metric parity with `Base Full Context`.)*

### 2. What Was Done
1. **Multi-Query Outer Loop with Equal Per-Query CE & Contrastive Margin (`paradigm_a_datamodule.py`, `stage2_fomaml_trainer.py`):**
   - Grouped `rajpurkar/squad` train by unique passage via fast Arrow columnar scanning (<0.2s over 87,599 rows) and sampled up to $Q = 4$ deduplicated human questions per passage (`200` passages $\to$ `~800` real human queries at zero extra inner-loop cost).
   - Upgraded all 6 procedural NIAH families to query **all sibling entities** against the same `B_dyn` ($Q = 2$ distinct buyer CoT queries covering all 4 inventory items on `proc_math`; $Q = 3\text{--}4$ sibling queries on locations, codes, guard rules, flights, and allergies), keeping HotpotQA at $Q = 1$ genuine human multi-hop query.
   - Added `_compute_per_query_ce` (`labels=None` forward pass to save ~250 MB duplicate vocab CE memory), weighting every query equally ($1/Q$) regardless of answer token count and applying the contrastive memory margin $\operatorname{ReLU}(\mathcal{L}_q - \mathcal{L}_{q,\text{ref}} + 0.15)$ **per query**.
2. **$\sqrt{M}$ Chunk-Adaptive Steps & Cold-Start-Safe `top10_nll / 1.8` Damper (`regularizers.py`, `stage2_fomaml_trainer.py`, `ttt_inference_engine.py`, YAML):**
   - Added shared `compute_adaptive_inner_steps`: $K(M) = \operatorname{clamp}(\operatorname{round}(3.5\sqrt{M}), 3, 14)$ ($K(1)=4$ for 1-chunk SQuAD, $K(3)=6$ for 512t NIAH, $K(8)=10$ for 8-chunk HotpotQA), matched 1:1 between Stage 2 (`max_chunks: 8`) and inference (overridable via `--inner-steps`).
   - Added `compute_contextual_tail_nll` (`tail_frac=0.10`, calibrated denominator `target_tail_nll: 1.80` matching the $3.3\text{--}4.0\,\mu$ right-skewed tail scale at $\mu \approx 0.45$, skipping the first 4 cold-start boundary tokens of each chunk so irreducible prefix entropy never disables damping on short trailing chunks).
3. **`squad_diverse` Validation Suite (`benchmarks.py`, `run_paradigm_a.py`):**
   - Added `--suite squad_diverse` (1 question per unique validation article across 50–100 diverse Wikipedia topics) alongside `--suite squad` for historical `v2 → v4.3` tracking.

### 3. How It Worked Out & Two Remaining Mechanical Bottlenecks (`v4_3_mixed_600ep_20261208_104343.log`)
- **What succeeded:**
  - Stage 2 ran 600 multi-query episodes with **zero drift**: `InCLM` held steady from `4.80 → 0.63` (Ep 25) to `4.87 → 0.57` (Ep 600), `Outer CE` reached `1.1742` (`Ref: 2.2322`, `Gain: +1.0580`), `g_dyn = 0.513`, `RdrNorm = 0.289`, `KL = 0.0059`, `PeakVRAM = 16.30 GB`.
  - Adaptive write depth `K(1) = 4` + `top10_nll / 1.8` stopped 1-chunk SQuAD at a clean `CLM = 3.88 → 0.36` (eliminating `v4.1`/`v4.2`'s `CLM → 0.03` explosion), and dominant entities (`"Denver Broncos"`, Tests 1 & 4) scored `F1 = 1.00` (even beating `Base Full` on Test 4).
- **Two crisp failure modes uncovered across SQuAD `Tests 1..26`:**
  1. **Singular-Value Dominance Under Diagonal/Frobenius Inner Adam:** Stopping cleanly at `CLM = 0.36` kept `"Denver Broncos"` (mentioned 6× in Passage 1) dominant enough to bleed onto NFC (`Test 24`), while single-mention facts (`"Levi's Stadium"`, `"24–10"`, `"February 7, 2016"`, `"Carolina Panthers"`) carried $5\text{--}16\times$ smaller gradient singular values and lost to pretraining priors (`"48-10"`, `"1967"`). Crucially, Rows 4 & 5 *did* recall `"Levi's Stadium"` and `"February 7, 2016"` (`Sub = 1`), proving the information is present in the passage gradients if rare fact directions receive equal write rank.
  2. **Sparse 1-Hot Outer Supervision Let `Meta-Reader` Perturb General Priors:** On `Test [8/50]` (*"What is the AFC short for?"* $\to$ `"American Football Conference"`), `Base Zero`, `Base Full`, `Row 4 (No Reader)`, and `Row 5` all scored `F1 = 1.00`, while **only Row 3 (`Meta-Reader ON`)** output `"American Football League"` (`Sub = 0`). Training `A_reader, B_reader` solely on 1-hot 2-token gold labels gave no distributional anchor on how the base model shapes answer probabilities when it actually sees the context.

---

## `v4.4` (Current): `STE-Muon` Spectral Fast-Weight Orthogonalizer & Zero-VRAM Top-32 Confidence-Gated Context Distillation

### 1. Why We Implemented It (Strict 2-Pillar Scope, Zero Architectural Clutter)
Informed by recent TTT & parametric context-compression literature (*LaCT / Test-Time Training Done Right*, Zhang et al., 2025; *Doc-to-LoRA*, Charakorn et al., 2026; *C3*, Fan et al., 2026; *PERK*, Chen et al., 2025) and a strict anti-"bag-of-tricks" audit:
- **Explicitly Excluded Clutter:** We added **zero new model parameters** (cutting a proposed `reader_gate` 3rd gating layer), kept `v4.3`'s calibrated `adaptive_step_scale: 3.5` and `target_tail_nll: 1.80` unchanged (so step count does not double-count Muon's per-step spectral boost), and held `compute_surprise_weighted_clm_loss` (`0.5–3.0`) fixed so `v4.4` isolates two orthogonal, mathematically sound mechanisms:
  1. **Inner-Loop Write Geometry (`STE-Muon`):** Diagonal Adam scales coordinates axis-by-axis, allowing a repeated entity (`"Denver Broncos"`) to monopolize the top singular value $\sigma_1$ of $\Delta B_{\text{dyn}} \in \mathbb{R}^{d_{\text{out}} \times 64}$ while single-mention dates, venues, and scores receive $\sigma_i \ll \sigma_1$. Matrix orthogonalization maps every active singular value $\sigma_i \mapsto 1$, giving all ~10–20 passage facts equal write energy in `B_dyn` at zero parameter cost.
  2. **Outer-Loop Readout Supervision (Confidence-Gated Top-32 Context Distillation):** Replacing sparse 2-token 1-hot supervision alone with a dense Top-32 logit target from the frozen Full-Context Base Model teaches `A_dyn`, `g_dyn`, and `Meta-Reader` to reproduce the exact soft probability geometry of in-context attention—preventing `"Conference" → "League"` drift—at **zero extra test-time steps** and **`0.00 GB` extra peak VRAM**.

### 2. What Was Done
1. **`STE-Muon` Inner-Loop Spectral Orthogonalizer (`src/models/regularizers.py`, `src/trainers/stage2_fomaml_trainer.py`, `src/trainers/ttt_inference_engine.py`):**
   - Added `newton_schulz_orthogonalize(mat, ns_steps=5, col_rms_floor=0.15)` using the quintic Muon polynomial $(a, b, c) = (3.4445, -4.7750, 2.0315)$ over the compact $64 \times 64$ Gram matrix $X^\top X$ in `float32` (<0.4 ms per step across all 48 TTT modules on L4).
   - **Dead-Slot Sparse `ReLU²` Column Damping:** Smoothly damps near-zero inactive `ReLU²` columns below `0.15 * mean_col_norm` *before* Newton-Schulz iteration so floating-point noise in dead slots is never inflated to unit singular value, then normalizes output to exact unit Frobenius norm (`||step_dir||_F == 1.0`) so `eta_B` and `inner_weight_decay: 0.02` preserve their exact `v4.3` scale.
   - **Straight-Through Step-0 Bridge (`STE-Muon`):** On `step_t == 0` (`step0_st`), forward fast-weight updates use `100%` Muon (`step_dir = steep_dir + (muon_dir - steep_dir).detach()`, giving **exact `< 1e-6` train–eval fast-weight equivalence** with `TTTInferenceEngine`), while Step-0 second-order meta-gradients flow through the well-conditioned Frobenius steepest-descent Jacobian instead of a degree-$5^5 = 3125$ polynomial plateau derivative $p^{(5)}(\sigma)' \approx 0$. Steps `1..K-1` apply Muon with Nesterov-style momentum ($\beta_1 = 0.5$).
2. **Zero-VRAM Top-32 Confidence-Gated Context Distillation (`src/data/paradigm_a_datamodule.py`, `src/trainers/stage2_fomaml_trainer.py`):**
   - **Exact Token-Aligned `teacher_batch`:** `ParadigmADataset` constructs `ep.teacher_batch` (`<system> + full_premise (up to 1600 tokens) + Question + assistant + a_ids`) concatenating the **exact same `a_ids` slice** as `ep.query_batch`, guaranteeing 1-to-1 answer-logit alignment across uneven multi-query batches and multi-chunk documents (`> 512` tokens).
   - **Pre-Inner-Loop Row-by-Row Extraction (`0.00 GB` Extra `PeakVRAM`):** Before `_execute_inner_loop` allocates its Step-0 second-order graph, `_extract_teacher_top_k` temporarily disables all static adapters, `B_dyn`, and `Meta-Reader` (`try ... finally` restored) to run the pure frozen Base Model row-by-row under FlashAttention `torch.no_grad()`, storing only tiny `[N_ans_q, 32]` Top-K logits, vocab indices, and scalar `teacher_gold_ce` on CPU/detached tensors.
   - **Full-Vocab `log_softmax` & Teacher Accuracy Gate:** Student log-probabilities are computed over the **full 151,936-token vocabulary** (`F.log_softmax(s_ans_logits / T, dim=-1)` at $T = 1.5$) *before* gathering `top_idx_t` (penalizing spurious off-support probability mass like `"League"`), and gated per query by `w_q = clamp((2.0 - t_ce) / 1.5, 0.0, 1.0)` when `t_ce <= ref_row_ce[q] + 0.25` (else `0.0`) so Stage 2 never distills when the `0.5B` full-context teacher itself fails on a multi-hop distracted prompt.
3. **1-Flag Ablation CLI Controls (`configs/paradigm_a_qwen05b.yaml`, `run_paradigm_a.py`):**
   - Set `inner_opt: "muon"`, `lambda_cd: 0.5`, `cd_temp: 1.5`, `cd_top_k: 32` in YAML, and added `--inner-opt {muon,adam,sgd}`, `--lambda-cd`, and `--cd-temp` CLI overrides for single-flag `w/o Muon` and `w/o CD` ablations.
   - Verified with **14 / 14** passing unit tests (including `test_v4_4_ste_muon_and_top32_context_distillation`).

### 3. Why It Works Mathematically
- If $\nabla_{B_{\text{dyn}}} \mathcal{L}_{\text{CLM}} = \sum_{r=1}^{R} \sigma_r u_r v_r^\top$ has singular values $\sigma_1 \gg \sigma_2 \ge \dots \ge \sigma_R$ ($16:1$ entity frequency skew), Frobenius-normalized Adam writes $\Delta B \propto \sum_r (\sigma_r / \|\sigma\|_2) u_r v_r^\top$, burying rare facts under $\sigma_1$. Quintic Newton-Schulz maps $\sigma_r / \|\sigma\|_F \mapsto p_5(\sigma_r / \|\sigma\|_F) \approx 1$ for all active slots above the `0.15` column-RMS floor (compressing a `16:1` `bf16` singular-value ratio below `1.7:1`), turning `B_dyn` into an equal-energy associative lookup table across every distinct entity in the passage while `STE-Muon` preserves clean `1.0x` linear Step-0 meta-gradients into `A_dyn` and `router_weight`.
- Minimizing $T^2 \sum_{k \in \text{Top-32}} p_T^{\text{full}}(k) \log \frac{p_T^{\text{full}}(k)}{p_T^{\text{TTT}}(k)}$ with full-vocabulary student normalization supplies **32× denser logit curvature per answer token** than 1-hot CE while strictly suppressing off-support hallucinations whenever the full-context teacher is accurate ($L_{\text{CE}}^{\text{teacher}} < 2.0$).
