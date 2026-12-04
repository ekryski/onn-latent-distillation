# Pathway 1: Procrustes Geometric Bridge & Cross-Modal Alignment

**Related Audit:** [00-critical-review-and-fixes.md](./00-critical-review-and-fixes.md) (Flaws **F9, F16, F17, F18**)  
**Prior-Art Integrations:** [02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md) (RoPE-free subspace diagnostic, counterfactual IIA), [03-oscillator-models-and-prior-evidence.md](./03-oscillator-models-and-prior-evidence.md) (Paper 2 free-amplitude evidence)  
**Lean 4 Proof Gate:** **Gate L2** — [Procrustes.lean](./lean/ONNGeometry/Procrustes.lean) ([Formal Verification Plan](./01-lean4-formal-verification-plan.md))  
**Source Note Scope:** Lines 324–484, 818–825, 868–870, 940–949 of [ONN latent geometry.md](./ONN%20latent%20geometry.md)

---

## 1. Core Hypothesis & Why This Must Be Isolated First

The source note conflates two fundamentally different operations under "Pathways 1–2":
1. **Pathway 1 (This Document):** Aligning an *already-structured* latent space (another model or a trained ONN) to a frozen LLM's residual stream via a closed-form orthogonal transformation (**Orthogonal Procrustes / "Plato's Key"**) and testing bidirectional state injection.
2. **Pathway 2 ([pathway-2-latent-space-distillation.md](./pathway-2-latent-space-distillation.md)):** Training a *fresh* ONN from scratch/initialization to acquire semantic geometry via AsymEP latent distillation.

**Why test Pathway 1 independently before Pathways 2–4:**
Every downstream pathway assumes that an orthogonal Procrustes bridge $(R, s)$ can faithfully move hidden states between a frozen LLM (`Qwen3-0.6B` / `Qwen3.5-0.8B`) and an oscillatory state space without catastrophic loss of causal semantics. Yet `Plato's Key` (Hazy Research, Nov 2026) was validated only on **1.5B–27B** LLMs at **entity-recall token positions** (achieving 41% median swap accuracy vs. a 55% self-swap ceiling). Before building complex online coprocessors at 0.6B–0.8B scale, we must directly measure the **geometric alignment ceiling** and **injection fidelity** of `Qwen3-0.6B` and `Qwen3.5-0.8B`.

---

## 2. Pathway-Specific Flaws Identified & Exact Fixes

| Flaw | What the Source Note Did | Why It Breaks | Corrected Design |
|---|---|---|---|
| **F9a: Inverse Regression Scale Blowup** | Fit $s_{\text{fwd}} = \frac{\sum \sigma_k}{\|X_c\|_F^2}$ and inverted with $1 / s_{\text{fwd}}$ (L453, L949, L977). | $s_{\text{fwd}} \approx \rho \frac{\|H_c\|_F}{\|X_c\|_F}$ shrinks with alignment noise ($1-\rho$); inverting by $1/s_{\text{fwd}}$ amplifies states by $1/\rho \to \infty$! | Use **isometric norm-preserving scale** $s_{\text{iso}} = \frac{\|H_c\|_F}{\|X_c\|_F}$ for bidirectional bridges, or fit separate forward $s_{\text{fwd}}$ and reverse $s_{\text{rev}} = \frac{\sum \sigma_k}{\|H_c\|_F^2}$ scalars. |
| **F9b: Zero-Padding Null Space** | Zero-padded $X \in \mathbb{R}^{M \times 2N}$ to $D > 2N$ before SVD (L401–453). | Bottom $D-2N$ rows of $X_{\text{pad}}^T H$ are identically zero, injecting arbitrary orthogonal noise into $R$. | Use **Semi-Orthogonal (Stiefel) Procrustes** directly on thin SVD of $X_c^T H_c \in \mathbb{R}^{2N \times D}$ ($R = UV^T \in \mathbb{R}^{2N \times D}, RR^T = I_{2N}$) or project $H_c$ onto its top-$2N$ PCA subspace first. |
| **F9c: Shared Bridge Across Different Layers** | Used one `(R, s, H_mean)` for both Layer $L/2$ (`h_mid`) and Layer $L-2$ (`h_late`) (L977–988). | Different Transformer layers live in rotated, differently scaled subspaces. | Maintain **strictly separate** bridge parameters per layer tap $(R_l, s_l, \bar{H}_l, \bar{X}_l)$. |
| **F9d: Anisotropy & Massive Activations** | Computed Procrustes & raw cosine on raw residual states including BOS/sink outliers (L940–949). | 1–5 outlier dimensions carry >50% variance in small LLMs; uncentered cosine is ~0.7 even for random tokens. | Exclude BOS / first 4 tokens when fitting Procrustes; compare **raw centered**, **outlier-clipped (99.5th pct)**, and **PCA-whitened** fits; report **centered cosine, linear/RBF CKA, kNN@10, and causal logit-KL**. |
| **F16: Toroidal `atan2` vs Cartesian Contradiction** | L406–463 retracted to unit circle $(S^1)^N$ via `atan2`, while L870–978 used continuous Cartesian Stuart-Landau $\mathbb{C}^N$. | Unit-circle retraction destroys radial magnitude information ($r_i$) that encodes feature activation/norm in LLMs. | Default to **Cartesian Stuart-Landau** ($z = u + iv \in \mathbb{C}^N$); treat `atan2` phase-only retraction and amplitude-weighted forcing as explicit ablation arms. |
| **F17: Naive Cross-Modal Audio Procrustes** | L818–825 claimed direct Procrustes to Whisper/HuBERT and EnCodec/Mimi/DAC. | Audio frames (12.5–86 Hz) don't align 1-to-1 with BPE subwords; EnCodec/DAC are acoustic waveform codecs, not semantic spaces. | **Defer audio to Phase 3+** only after text alignment passes; require forced/word-level temporal pooling and target **semantic** encoders (Whisper/HuBERT late layers; Mimi RVQ-1 semantic stream), never raw acoustic codecs. |

---

## 3. Corrected Bridge Mathematics

Given $M$ paired calibration samples $X \in \mathbb{R}^{M \times d_x}$ ($d_x = 2N$) and $H \in \mathbb{R}^{M \times D}$ captured at a **single specified layer $l$** (pre-RMSNorm residual stream, excluding BOS/first-4 sink tokens):

1. **Centering:**
   $$\bar{X} = \frac{1}{M}\sum_{m=1}^M X_m, \qquad \bar{H} = \frac{1}{M}\sum_{m=1}^M H_m, \qquad X_c = X - \bar{X}, \qquad H_c = H - \bar{H}.$$
2. **Stiefel / Orthogonal Procrustes ($d_x \le D$):**
   $$U, \Sigma, V^T = \operatorname{SVD}_{\text{thin}}(X_c^T H_c), \qquad R = U V^T \in \mathbb{R}^{d_x \times D} \quad (R R^T = I_{d_x}).$$
   *(Optionally enforce proper rotation $\det(R) = +1$ when $d_x = D$ via flipping the last singular vector if $\det(UV^T) < 0$ to preserve complex phase chirality.)*
3. **Scaling Modes (Ablated Explicitly):**
   - **Isometric (default for bidirectional bridges):** $s_{\text{iso}} = \frac{\|H_c\|_F}{\|X_c\|_F + \epsilon}$, forward $s_{\text{iso}}$, inverse $1 / s_{\text{iso}}$.
   - **Asymmetric Optimal Regression:** forward $s_{\text{fwd}} = \frac{\sum \sigma_k}{\|X_c\|_F^2 + \epsilon}$, reverse $s_{\text{rev}} = \frac{\sum \sigma_k}{\|H_c\|_F^2 + \epsilon}$.
4. **Bidirectional Maps:**
   $$\hat{H}(x) = s_{\text{fwd}} (x - \bar{X}) R + \bar{H}, \qquad \hat{x}(h) = s_{\text{rev}} (h - \bar{H}) R^T + \bar{X}.$$
   *(When $d_x = D$, check exact round-trip identity $\hat{H}(\hat{x}(h)) = h$ under isometric scaling.)*

---

## 4. Staged Validation Test Plan

### Phase 0: Geometry & Self-Swap Diagnostics (Synthetic + Backbone Baseline)
Before aligning any ONN, establish the exact geometric ceiling of the frozen backbones themselves.

1. **Unit Test — Procrustes Math & Round-Trip Identity:**
   - Generate synthetic $X \in \mathbb{R}^{2000 \times 2N}$ and $H = s^* X R^* + \epsilon$ for $2N \in \{256, 512, 1024\}$ and $D = 1024$.
   - Verify exact recovery of $R^*$ ($< 10^{-6}$ Frobenius error at $\epsilon=0$), verify **no blowup** of $s_{\text{rev}}$ vs $1/s_{\text{fwd}}$ at high noise ($\rho = 0.2$), and verify Stiefel $R R^T = I_{2N}$ when $2N < D$.
2. **Backbone Residual Geometry Audit (`Qwen3-0.6B` & `Qwen3.5-0.8B`):**
   - Run 2,000 diverse WikiText-103 / FineWeb tokens (seq len 256) through each frozen model.
   - Log per-layer: (a) **anisotropy** (mean pairwise uncentered cosine), (b) **massive-activation ratio** ($\max_j |h_j| / \operatorname{median}_j |h_j|$), (c) **effective rank** ($\exp(H_{\text{Shannon}}(\sigma^2 / \sum \sigma^2))$ — how many PCs capture 90% / 95% / 99% variance), (d) **pre-RMSNorm vs. post-RMSNorm** norm stability across positions $t \in [1, 256]$.
   - **Purpose:** Determines whether $N = 128, 256,$ or $512$ oscillators have enough dimensionality to avoid bottlenecking the semantic manifold, and whether outlier clipping / whitening is mandatory.

---

### Phase 1: `Qwen/Qwen3-0.6B` Validation (`28 layers, D = 1024, N = 512`)

#### Experiment 1.1: Self-Swap & Cross-Layer Ceiling on `Qwen3-0.6B`
- **Dataset:** 5,000 factual recall triples (e.g., CounterFact / LAMA / ParaRel subset filtered to facts `Qwen3-0.6B` answers correctly with top-1 probability $> 0.5$ — target $\ge 1,000$ clean facts, split 80% fit / 20% held-out test).
- **Method:**
  1. **Self-swap ceiling:** Swap the hidden state of subject $A$ (e.g., *"France"*) into prompt $B$ (*"The capital of [Germany] is"*) at each layer $l \in \{4, 8, 12, 14, 16, 20, 24\}$. Measure top-1 factual swap accuracy (target: *"Paris"*) to find the **optimal causal tap layer $l^*$** for `Qwen3-0.6B`.
  2. **Round-trip bottleneck test ($2N \in \{128, 256, 512, 1024\}$):** Project $h_{l^*}$ through the Stiefel Procrustes bridge down to $2N$ dims and back to $D=1024$, then splice into frozen `Qwen3-0.6B`. Measure:
     - Next-token **KL divergence** $D_{\text{KL}}(p_{\text{orig}} \| p_{\text{roundtrip}})$ on held-out WikiText-103.
     - **Perplexity delta** $\Delta\text{PPL}$.
     - **Factual swap retention** relative to the unprojected self-swap ceiling.
  3. **Manifold Retraction Ablation (Cartesian vs. Toroidal `atan2`):**
     - Arm A: Full Cartesian Stuart-Landau projection $z = u + iv$ (keeps both phase $\theta_i$ and amplitude $r_i$).
     - Arm B: Toroidal unit-circle retraction (`atan2`, setting $r_i = 1$).
     - Arm C: Amplitude-weighted forcing (passing `theta_init` + confidence $r_i$ into a damped oscillator settling loop).
     - Arm D: **Amplitude-only vs. Phase-only readout probe** (directly porting `oscillator-research` Paper 2 App. D.2's finding that $|z|$ alone carries the bulk of Stuart–Landau's robustness as a local coherence meter!).
     - **Hypothesis:** Arm A will vastly outperform Arm B in logit-KL and PPL because LLM residual norms/amplitudes carry essential salience information.

#### Experiment 1.2: Cross-Model Platonic Bridge Test (`Qwen3-0.6B` $\leftrightarrow$ `Qwen3.5-0.8B` & Pretrained Proxy ONN)
- Fit Orthogonal Procrustes between `Qwen3-0.6B` at $l_1^*$ and:
  1. `Qwen3.5-0.8B` at $l_2^*$ (testing whether Plato's Key works *at all* at 0.6B–0.8B scale across dense vs. DeltaNet hybrid architectures!).
  2. A **trained/distilled proxy Stuart-Landau ONN** (from Pathway 2) vs. a **randomly initialized ONN** (negative control — confirms the source note's L497 claim that Procrustes cannot rescue an untrained ONN).
- **Metrics:** Held-out centered cosine, linear & RBF CKA, kNN@10 retrieval accuracy, **causal factual swap accuracy** (donor → recipient), and **unsupervised general-token logit-KL**.
- **Controls:**
  - Random orthogonal matrix $R_{\text{rand}} \in O(D)$ (floor).
  - Unconstrained Ridge linear map $W_{\text{ridge}} \in \mathbb{R}^{2N \times D}$ (tests how much is lost by restricting to orthogonal $R$ vs general affine!).

---

### Phase 2: `Qwen/Qwen3.5-0.8B` Validation (`24 layers: 18 DeltaNet + 6 Gated Attn, D = 1024`)

`Qwen3.5-0.8B` introduces a critical architectural variable absent in `Qwen3-0.6B`: **heterogeneous layer types** (`6 × [3 Gated DeltaNet + 1 Gated Full Attention]`, with Full Attention at indices `3, 7, 11, 15, 19, 23`).

#### Experiment 2.1: Layer-Type Sensitivity Audit (DeltaNet vs. Gated Full Attention)
- Repeat the Phase 1 self-swap, effective-rank, and round-trip bottleneck sweep across **both** layer types:
  - Post-DeltaNet taps: layers `6, 10, 12, 14, 18`
  - Post-Full-Attention taps: layers `7, 11, 15, 19`
- **Specific Question Tested:** The source note (L1022) claims tapping right after a Gated DeltaNet block aligns cleanest with an ONN. Test empirically whether causal factual representations and lowest-rank Procrustes alignment peak right after a **Full-Attention consolidation layer** (e.g., Layer 11 or 15) or after a **DeltaNet layer** (e.g., Layer 10 or 12).
- **RoPE-Free Subspace Diagnostic (`batter` Family 325):** Because `Qwen3.5-0.8B`'s 6 Full-Attention layers use partial RoPE, measure whether Procrustes alignment energy concentrates disproportionately in the **unrotated RoPE-free dimensions** (position-invariant memory channels) vs. RoPE-rotated dimensions!
- **Implementation Note:** Access the text backbone via `model.model.language_model.layers` (or HuggingFace's verified text submodule for `Qwen3.5-0.8B`), capturing pre-`input_layernorm` residual states.

#### Experiment 2.2: Bidirectional Cross-Architecture Swap (`Qwen3-0.6B` $\leftrightarrow$ `Qwen3.5-0.8B`)
- Measure both directions (`0.6B → 0.8B` and `0.8B → 0.6B`) on shared known facts (filtering to facts both models recall at $> 0.5$ probability).
- Compare:
  - Raw centered Procrustes vs. outlier-clipped Procrustes vs. top-$k$ PCA Procrustes ($k \in \{128, 256, 512, 1024\}$).
  - Orthogonal Procrustes vs. unconstrained Ridge map (checking whether DeltaNet introduces non-orthogonal shearing relative to dense attention).

---

### Phase 3: Expansion Model Matrix (Only If Phases 1–2 Pass)

Because `Plato's Key` observed Platonic convergence sharpening with scale ($\ge 1.5\text{B}$), if Phases 1–2 show promising but scale-limited signal at `0.6B/0.8B`, expand systematically along **scale** and **model family**:

| Tier | Model Candidates | Width $D$ | Oscillator $N$ | Purpose of Expansion |
|---|---|---|---|---|
| **3A: Same-Family Scaling** | `Qwen3-1.7B` ($D=2048$), `Qwen3-4B` ($D=2560$) | $2048, 2560$ | $512$ (Stiefel) & $D/2$ | Measure whether Procrustes factual swap & CKA improve sharply above 1.5B. |
| **3B: Cross-Family Dense** | `Llama-3.2-1B` ($D=2048$), `Llama-3.2-3B` ($D=3072$), `Gemma-3-1B` | $1152\text{–}3072$ | $512$ (Stiefel) | Test true tokenizer-independent / family-independent Platonic alignment. |
| **3C: Cross-Modal (Optional)** | `Whisper-small` / `HuBERT-base` encoder + `Mimi` RVQ-1 | $768 / 512$ | $384\text{–}512$ | Only attempt after 3A–3B pass; use word-level forced alignment (LibriSpeech) and semantic-only audio layers. |

---

## 5. Quantitative Go / No-Go Gates

| Gate | Metric | Pass Threshold (Proceed) | Caution / Pivot Trigger | Kill Trigger |
|---|---|---|---|---|
| **G1.0 (Math)** | Synthetic Procrustes recovery & Stiefel $RR^T = I$ | Error $< 10^{-6}$; zero inverse blowup at $\rho=0.2$ | — | Any numerical failure |
| **G1.1 (Self-Swap)** | `Qwen3-0.6B` & `Qwen3.5-0.8B` optimal-layer self-swap acc | $\ge 35\%$ top-1 swap accuracy | $20\text{–}35\%$ (model too small; test `Qwen3-1.7B` early) | $< 15\%$ (model lacks localized mid-layer factual routing) |
| **G1.2 (Round-Trip)** | $N=512$ ($2N=1024$) Cartesian round-trip $\Delta\text{PPL}$ & logit-KL | $\Delta\text{PPL} < 0.05$, $\text{KL} < 0.01$ | $N=256$ Stiefel $\Delta\text{PPL} > 1.0$ → must use $N=512$ | Toroidal `atan2` drops PPL $< 50\%$ worse? (Expected: confirms Cartesian is mandatory) |
| **G1.3 (Cross-Model)** | `Qwen3-0.6B` $\leftrightarrow$ `Qwen3.5-0.8B` Procrustes swap & linear CKA | Swap $\ge 20\%$ ($\ge 50\%$ of self-swap ceiling) AND linear CKA $\ge 0.65$ | Ridge beats Orthogonal by $> 20$ abs pts → replace orthogonal $R$ with low-rank/affine adapter in Pathways 2 & 4 | Swap $< 5\%$ AND CKA $< 0.35$ across all layers (even on `Qwen3-1.7B`) → abandon pure Procrustes bridge |
