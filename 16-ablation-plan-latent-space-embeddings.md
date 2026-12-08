# 16. Ablation Plan: Turning Frozen LLM Latent Spaces Into High-Performing Embeddings (`Pathway 0`)

> **Status:** **DESIGNED — NOT YET RUN.**
> **Purpose:** Evaluate whether a frozen LLM's *already-computed* prefill hidden states can be transformed—via zero-backprop geometric post-processing or lightweight contrastive heads—into SOTA retrieval embeddings (`Pathway 0 / Dual-Use Prefill`), and determine cleanly when it beats versus loses to dedicated `< 1W` ANE encoders (`all-MiniLM`, `EmbeddingGemma`, `nomic-embed`) paired with our Pathway 1 GPA Portable Hub.

---

## 1. Motivation & Economic Framing (`Dual-Use Prefill`)

Dedicated small text encoders (`all-MiniLM-L6-v2`, `EmbeddingGemma-300M`, `nomic-embed-text-v1.5`) cost `< 1¢ / 1M` tokens and run on Apple Silicon ANE at `< 1W` in `< 1.5 ms`. Running a 4B–9B generative LLM *solely* to embed cold documents is therefore economically irrational.

**Where `Pathway 0` becomes genuinely compelling is Dual-Use Prefill:**
When the main LLM (`Gemma 4 E4B`, `Qwen3.5-9B`, `Llama-3.1-8B`, `Inkling-2-Mini`) is **already prefilling** active conversation turns or ingested document chunks in the L1 window, its hidden states $H^{(\ell)} \in \mathbb{R}^{T \times D}$ already reside in GPU SRAM for **zero extra forward-pass FLOPs**. If a `< 50 µs` geometric projection (e.g., `nl_bos` sink protection + mid-layer pooling + centering/whitening or Polar-Geodesic $T(\gamma=0.5)$ + `1-bit` binarization) converts those free hidden states into competitive retrieval vectors, `butter` and `iron` can index evicted L1 chunks into L2/L4 semantic memory **without invoking a second encoder model at all**.

---

## 2. Strict Anti-Overfitting Guardrails (Lessons From `jxmorris12` Gist Audit)

To avoid every benchmark-overfitting trap identified in our audit of dataset-specific IR scripts (`jxmorris12`):
1. **Strict Zero-Shot / Disjoint Calibration:** Fit all centering means $\mu$, covariance/PCA whitening bases, top-PC removals, Polar-Geodesic $T(\gamma)$ maps, GPA Hubs $Z^*$, and optional contrastive heads strictly on **disjoint training/calibration corpora** (WikiText-2 / MS-MARCO train / disjoint RepoCode split)—never on eval queries or eval corpora.
2. **Zero Transductive Shortcuts:** Every method MUST encode **brand-new unseen queries independently at inference time** (no precomputed test-query lookup tables, no external citation leakage, no per-dataset magic rank weights).
3. **Honest Dedicated-Encoder Baselines:** Benchmark every `Pathway 0` arm head-to-head against `BM25+Char4gram`, `all-MiniLM-L6-v2` (`fp32` & `1-bit 384D`), `EmbeddingGemma-300M` / `nomic-embed-text-v1.5`, and `Hybrid (BM25 + 1-bit MiniLM)`.

---

## 3. Four-Axis Factorial Ablation Matrix

**Backbone LLMs tested (covering Dense, SWA, Gated DeltaNet, and Looped MoE):**
- `Gemma 4 E4B` (SWA + KV-sharing), `Qwen3.5-9B` (Gated DeltaNet, BOS-less), `Llama-3.1-8B` (Dense GQA), `Inkling-2-Mini` (Looped MoE).

| Axis | Factor Levels | Scientific Question Answered |
|---|---|---|
| **1. Sink & Prompt Hygiene** | (a) Raw `no_bos`<br>(b) **`nl_bos` (`"\n"`)** *(passive prefill, zero extra content tokens)*<br>(c) **`PromptEOL`** (`This text: "[x]" means in one word:`)<br>(d) **`Echo` repetition** (`[x] [x]`, pool 2nd copy) | How much does position-0 attention-sink collision (`nl_bos`) vs causal-masking asymmetry (`Echo`/`PromptEOL`) hurt raw LLM embeddings—and is passive `nl_bos` prefill strong enough to avoid extra prompt tokens? |
| **2. Extraction Depth & Pooling** | Layers `ℓ ∈ {25%, 50%, 65%, 75%, 90%, 100%}` (plus pre-loop `L5` on `Inkling-2-Mini`) × `{last-token, mean-pool (excl. pos 0..3 sinks), attention-norm weighted mean}` | Verifies whether mid-stack (`50%–75%`) consistently outperforms the next-token-specialized final layer (`100%`) across all 4 architectures. |
| **3. Zero-Backprop Geometric Post-Processing** | (a) Raw L2-normalized<br>(b) Mean-centered ($h - \mu$)<br>(c) **All-but-the-Top** (strip top-$k \in \{1, 3, 5\}$ dominant anisotropic PCs)<br>(d) **Whitened PCA** ($\alpha \in \{0.25, 0.5, 1.0\}$, intrinsic rank $D^\star \in \{128, 256, 384, 512\}$)<br>(e) **Global Polar-Geodesic $T(\gamma=0.5)$ → Dedicated Teacher Geometry** (`nomic` / `EmbeddingGemma`)<br>(f) **Multi-Model GPA Canonical Hub $Z^*$** *(denoising across 2–4 models)* | Separates unsupervised isotropy restoration (b–d) from closed-form supervised alignment to a strong embedding manifold (e–f)—all **100% zero-backprop**. |
| **4. Bit-Width Compression & Optional Learned Head** | (a) `fp16` full dim<br>(b) **`1-bit` SimHash (`384D` = `48 B/doc` vs `512D` = `64 B/doc` vs `1024D` = `128 B/doc`)**<br>(c) **Lightweight `< 1M`-param Linear / `R-GDN` InfoNCE Head** (frozen LLM, disjoint MS-MARCO/NLI pairs, `< 2 min` train) | Measures whether binarized dual-use prefill vectors hit our `48–64 B/doc` Plane-2 budget, and quantifies the exact quality gap between zero-backprop geometry vs lightweight contrastive tuning. |

---

## 4. Evaluation Suites & Economic Scorecard

1. **Zero-Overlap Paraphrases & Evicted Prose (`S5_v2` + 16-doc zero-overlap + `10M` hierarchical chapters):** Directly measures Plane-2 `.hcube` routing recall (`R@1`, `R@2`).
2. **Messy / Typoed Code & Ops Query Routing (`24`-query + expanded `100`-query RepoCode/Ops suite):** Measures `R@1`, `R@5`, and `S3b_v2` off-task FPR (`must == 0.0%` at calibrated threshold).
3. **Standard Zero-Shot Out-of-Domain Retrieval (BEIR subsets: `SciFact`, `NFCorpus`, `FiQA`, `ArguAna`):** `nDCG@10` apples-to-apples against `BM25`, `all-MiniLM`, `nomic-embed`, and `EmbeddingGemma`.
4. **Cross-Provider Portability Check (Pathway 1 Integration):** Measure retrieval retention when mapping `Pathway 0` LLM embeddings into our **GPA Canonical Hub $Z^*$** alongside dedicated encoders (`MiniLM`, `nomic`, `EmbeddingGemma`)—verifying whether a vault indexed during `Gemma 4` prefill can be queried seamlessly later by `Qwen3.5` or `EmbeddingGemma`!
5. **Hardware & Power Cost Accounting (`butter` Apple Silicon & `iron` Server):** Marginal latency (`µs/chunk` on top of existing prefill), storage (`B/doc`), and power (`W`) vs running `MiniLM`/`EmbeddingGemma` on ANE.

---

## 5. Pass / Fail Decision Thresholds

| Outcome | Production Decision for `butter` & `iron` |
|---|---|
| **Passive `nl_bos` mid-layer (`50%–75%`) + zero-backprop post-processing (`1-bit 384D–512D`) reaches $\ge 95\%$ of `1-bit MiniLM` `R@1` on `S5_v2` & zero-overlap paraphrases AND within `2 nDCG@10` points on zero-shot BEIR at `< 50 µs/chunk` marginal cost** | **SHIP `Pathway 0` DUAL-USE PREFILL** for live L1→L2/L4 eviction indexing (zero extra embedder model needed during active sessions!). Keep ANE `EmbeddingGemma`/`MiniLM` only for cold offline bulk ingestion. |
| **Zero-backprop falls short, but the `< 1M` frozen-LLM InfoNCE head (Axis 4c) matches/beats `MiniLM`/`EmbeddingGemma` on `S5_v2` + BEIR** | **SHIP LIGHTWEIGHT PREFILL PROJECTION HEAD** (~2 MB adapter stored inside `zsd_profile.json` per onboarded checkpoint). |
| **Dedicated `< 1W` ANE encoders (`EmbeddingGemma` / `MiniLM`) still beat passive LLM hidden states by `> 5 nDCG@10` points** | **KEEP DEDICATED ANE ENCODER + PATHWAY 1 GPA PORTABLE HUB** as the clean Plane-2 semantic standard (zero interference with main LLM, `< 1W` always-on, `< 1¢ / 1M` tokens), paired with deterministic programmatic domain compilers (AST + alias tables + `128-bit` link graphs + BM25). |
