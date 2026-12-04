# Pathway 3: Analytical Weight-to-Coupling Conversion & Hybrid Readout

**Related Audit:** [00-critical-review-and-fixes.md](./00-critical-review-and-fixes.md) (Flaws **F5, F6, F8, F11, F13, F14**)  
**Prior-Art Integrations:** [02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md) (`wbatter` universal $\tau_{\text{death}}$ 3-species ZSD anatomy, `HookPoint::PreGate` bypass, transmission conservation unit-probe), [03-oscillator-models-and-prior-evidence.md](./03-oscillator-models-and-prior-evidence.md) (Higher-Order 3-body Tanaka–Aoyagi/Bipartite SwiGLU equivalence)  
**Lean 4 Proof Gates:** **Gates L1, L2** — [WidelyLinear.lean](./lean/ONNGeometry/WidelyLinear.lean), [SwiGLUAndResolvent.lean](./lean/ONNGeometry/SwiGLUAndResolvent.lean) ([Formal Verification Plan](./01-lean4-formal-verification-plan.md))  
**Source Note Scope:** Lines 507–518, 571–648, 757–845, 883, 1031–1155 of [ONN latent geometry.md](./ONN%20latent%20geometry.md)

---

## 1. Core Hypothesis

Can pretrained Transformer weights (SwiGLU MLPs, GQA Attention `W_V W_O`, and `Qwen3.5` Gated DeltaNet blocks) be **analytically converted** into Complex Stuart-Landau coupling matrices $(A_0, B_0)$ (equivalently $W_{\mathbb{R},0}$) to achieve:
1. A strong **zero-shot / few-shot initialization** that measurably outperforms random initialization in single-layer and multi-layer distillation (Pathway 2), and
2. Viable **1-to-1 layer replacement** (and eventually hybrid generation reusing frozen `embed_tokens` + `RMSNorm` + tied `lm_head`) after minimal AsymEP calibration?

---

## 2. Pathway-Specific Flaws Identified & Exact Fixes

| Flaw | What the Source Note Did | Why It Breaks | Corrected Design |
|---|---|---|---|
| **F5a: Zero-Data SwiGLU Calculus Error** | `W_eff = 0.5 * (W_down @ W_up)` claiming $\operatorname{SiLU}(u) \approx 0.5 u$ at $x=0$ (L1040–1042, L1102). | $\operatorname{SiLU}(0) = 0$ (not $0.5$!); $J_{\text{MLP}}(0) \equiv 0$ identically! Drops `W_gate` (1/3 of all MLP params) and destroys content gating. | **Two honest modes:** (a) **Lossless Bipartite Stuart-Landau MLP** ($N_{\text{vis}}=D/2, N_{\text{hid}}=D_{\text{ffn}}/2$) preserving `W_gate, W_up, W_down`, and (b) **Ridge-Optimal Folded $D \times D$ Warm-Start** $W_{\text{eff}} = (Y^T X)(X^T X + \lambda I)^{-1}$ on calibration tokens. |
| **F5b: Expectation-of-Product Bug** | Multiplied `up_act.mean(0) * dsilu.mean(0)` in `init_from_qwen_mlp` (L1092–1099). | $\mathbb{E}[u \odot \operatorname{SiLU}'(g)] \neq \mathbb{E}[u]\odot\mathbb{E}[\operatorname{SiLU}'(g)]$; erases the gating covariance term! | Compute the product **inside** the sample mean: `((h @ W_up.T) * dsilu_samples).mean(dim=0)`. |
| **F6a: Resolvent Inverse Mismatch** | Placed $W_{\text{eff}}$ directly into a DEQ ($\dot{z} = \dots + W_{\text{eff}}\phi(z) + z_{\text{drive}} = 0$) and rescaled by `0.85 / sigma_max` (L1044–1124). | A Transformer residual layer computes $y = x + W_{\text{eff}} x$. A leaky DEQ computes the **resolvent** $(I - W_{\text{DEQ}})^{-1} x \neq (I + W_{\text{eff}})x$! | Either run **1-step explicit readout** $x + \text{scale} \cdot W_{\text{eff}}\phi(x)$ OR apply the exact **resolvent inversion** $W_{\text{DEQ}} = I - (I + W_{\text{eff}})^{-1} = W_{\text{eff}}(I + W_{\text{eff}})^{-1}$ (checked for $\alpha(W_{\text{DEQ}}) < 1$), with $\omega_i = 0$! |
| **F6b: Arbitrary $(i, i+N)$ Pairing & Additive Layer Sum** | Paired channel $i$ with $i+512$ into $r_i = \sqrt{u_i^2 + v_i^2}$; summed `W_eff_l` across layers 12–16 (L1109, L1149). | Couples unrelated Transformer coordinates inside radial saturation; sequential residual blocks compose multiplicatively ($\prod(I+F_l)$), not additively, and ignore interleaved Attention/RMSNorm. | Use **RoPE pairs** for attention projections and **Real Schur decomposition / PCA pairs** for MLP residual channels; fit multi-layer `W_span` directly from $h_l \to h_{l+k} - h_l$ via Ridge rather than summing individual layer matrices. |
| **F11: Qwen3 & Qwen3.5 Shape Mismatches** | Assumed standard square $W_Q, W_K, W_V, W_O \in \mathbb{R}^{D \times D}$ and 1-to-1 DeltaNet $\to N=512$ map (L799–806). | `Qwen3-0.6B` has $16 \times 128 = 2048 = 2D$ (GQA 2:1 + QK-Norm); `Qwen3.5-0.8B` has $8 \times 256 = 2048$ Gated Attention (4:1 GQA), `intermediate_size=3584`, and 18 DeltaNet layers with **4.72M** state floats + `conv1d`. | Expand GQA KV heads explicitly before forming per-head $W_{OV}^{(h)} = W_O^{(h)} W_V^{(g(h))} \in \mathbb{R}^{D \times D}$; handle `Qwen3.5` DeltaNet per-layer/per-head instead of assuming a single $N=512$ matrix holds 18 layers of $16\times128\times128$ states. |
| **F13: Bogus Sink Oscillators & RoPE via $\omega_i$** | Proposed 1–2 clamped $\theta_{\text{sink}}=0$ oscillators (L784) and claimed $\omega_i$ encodes RoPE (L770). | Stuart-Landau has no softmax simplex constraint—subcritical $\tilde{\mu}_i < 0$ already gives amplitude death; clamped sinks inject DC bias. Conjugate coupling $B\bar{z}$ breaks $U(1)$ equivariance, preventing RoPE emulation. | Remove sink oscillators; retain 4 StreamingLLM sink tokens in any hybrid sliding-window attention layer; keep real RoPE in the attention scaffold. |
| **F14: Classical vs. Modern Hopfield Myth** | Claimed pairwise $W_{ij} = \sum_\mu \cos(\xi_i^\mu - \xi_j^\mu)$ implements Modern Hopfield capacity (L514–516). | Pairwise cosine coupling is classical XY Hopfield (capacity $\approx 0.04N\text{–}0.14N$), not exponential Modern Hopfield. | Achieve high capacity via the **bipartite visible–hidden architecture** ($N_{\text{hid}} = D_{\text{ffn}}/2$) with nonlinear hidden oscillators (Krotov–Hopfield equivalence). |

---

## 3. Two Corrected Analytical Conversion Formulations

### Formulation 3A: Compressed $D \times D$ ($N = D/2 = 512$) Analytical Warm-Start
Use when replacing a layer or initializing a single shared oscillator bank of width $N = 512$:
1. Collect calibration inputs $X \in \mathbb{R}^{M \times D}$ (`post-RMSNorm` MLP inputs) and outputs $Y = \text{MLP}(X) \in \mathbb{R}^{M \times D}$ ($M \approx 8{,}192$ tokens, excluding BOS).
2. Compare three analytical folding methods:
   - **Ridge-Optimal Operator (Recommended):**
     $$W_{\text{eff}}^{\text{ridge}} = Y^T X (X^T X + \lambda I)^{-1}$$
   - **Exact Mean Jacobian (Bug-Fixed):**
     $$W_{\text{eff}}^{\text{jac}} = \frac{1}{M} \sum_{m=1}^M \Big[ W_{\text{down}} \operatorname{diag}\big(\operatorname{SiLU}(g_m)\big) W_{\text{up}} + W_{\text{down}} \operatorname{diag}\big(u_m \odot \operatorname{SiLU}'(g_m)\big) W_{\text{gate}} \Big]$$
   - **Original Note Zero-Data Control:** $W_{\text{eff}}^{\text{orig}} = 0.5 W_{\text{down}} W_{\text{up}}$ (ablation control to quantify F5).
3. **Exact Resolvent-Matched DEQ Coupling (Fixing F6a):**
   - If the target residual map is $y = x + W_{\text{eff}} x$ and the leaky ONN solves $-\gamma_{\text{leak}} s + W_{\text{DEQ}} \phi(s) + \gamma_{\text{leak}} x = 0$:
     In the near-linear regime ($\phi(s) \approx s$, $\gamma_{\text{leak}} = 1.0$, $\omega = 0$, $\mu = 0$), matching $(I - W_{\text{DEQ}})^{-1} = I + W_{\text{eff}}$ requires:
     $$W_{\text{DEQ}} = I - (I + W_{\text{eff}})^{-1} = W_{\text{eff}}(I + W_{\text{eff}})^{-1}$$
     *(Compute via damped Tikhonov inverse $(I + W_{\text{eff}} + \epsilon I)^{-1}$ and verify $\alpha(W_{\text{DEQ}}) < 0.95$; compare directly against naive $W_{\text{DEQ}} = \text{rescale}(W_{\text{eff}})$!)*
4. **Coordinate Pairing & Complex Conversion:**
   - Benchmark raw $(i, i+N)$ split vs. **Real Schur basis** ($W_{\text{eff}} = Q T Q^T$, pairing $2 \times 2$ complex-conjugate Schur blocks into oscillators!).
   - Store directly as `W_real` (or extract exact $(A_0, B_0)$ via the 4-quadrant formula for analysis).

### Formulation 3B: Bipartite / Higher-Order 3-Body Stuart-Landau SwiGLU Conversion ($N_{\text{vis}} = D/2, N_{\text{hid}} = D_{\text{ffn}}/2$)
Because a single $D \times D$ matrix cannot exceed rank $D = 1024$ and is pairwise/linear, a **lossless** oscillatory MLP uses two coupled oscillator populations — directly instantiating **higher-order non-pairwise oscillator coupling** (Tanaka & Aoyagi 2011; Ashwin & Rodrigues 2016; Krotov & Hopfield 2021; see [03-oscillator-models-and-prior-evidence.md](./03-oscillator-models-and-prior-evidence.md)), where eliminating the hidden oscillators induces effective 3-body multiplicative interactions among the visible oscillators:
- **Visible bank** $s_{\text{vis}} \in \mathbb{R}^{D}$ ($N_{\text{vis}} = 512$ oscillators) and **Hidden bank** $s_{\text{hid}} \in \mathbb{R}^{D_{\text{ffn}}}$ ($N_{\text{hid}} = 1536$ for `Qwen3-0.6B`; $1792$ for `Qwen3.5-0.8B`):
  $$\dot{s}_{\text{hid}} = -s_{\text{hid}} + \operatorname{SiLU}(W_{\text{gate}} s_{\text{vis}}) \odot (W_{\text{up}} s_{\text{vis}}) \quad \text{(or damped Hopf bilinear coupling)}$$
  $$\dot{s}_{\text{vis}} = -s_{\text{vis}} + W_{\text{down}} s_{\text{hid}} + x_{\text{drive}}$$
- Notice that at equilibrium ($\dot{s}_{\text{hid}} = 0, \dot{s}_{\text{vis}} = 0$) in a feedforward (non-reciprocal) bipartite system, $s_{\text{vis}}^* = x_{\text{drive}} + \text{MLP}(s_{\text{vis}}^*)$ (or with $s_{\text{hid}}$ driven by $x_{\text{drive}}$, **exact 100.0% identity with Qwen's SwiGLU MLP** before turning on recurrent feedback/AsymEP calibration!). This gives an exact mathematical path to turn **any** SwiGLU layer into a dynamical oscillator block and then progressively compress or introduce recurrent coupling!

### Formulation 3C: Head Anatomy (`wbatter` Universal $\tau_{\text{death}}$ + Copy-Suppression Protection) & `PreGate` Bypass
Before converting, pruning, or grafting into any attention head $h \in \{1, \dots, H_Q\}$, **reuse `waffuruai/batter`'s verified zero-parameter head anatomy** ([02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md)) augmented with explicit Copy-Suppression detection:
1. Compute per-head residual coherence $\operatorname{coh}(h) = \frac{1}{T}\sum_t \cos(W_O^{(h)} x_{t,h},\, h_{\text{pre},t})$ against `batter`'s universal death threshold $\tau_{\text{death}}(d) = \frac{0.96025}{\sqrt{d}}$ (`0.0300078` at $d=1024$ for both `Qwen3-0.6B` and `Qwen3.5-0.8B`) and token-0 BOS / virtual sink mass $p_{\text{sink}}(h)$ ($\tau_{\text{bos}} = 0.85$ for standard causal models; $\tau_{\text{sink}} = 0.10$ for virtual-sink models).
2. Build the exact GQA-expanded OV circuit $W_{OV}^{(h)} = W_O^{(h)} W_V^{(g(h))} \in \mathbb{R}^{D \times D}$ (accounting for 2:1 GQA in `Qwen3-0.6B` and 4:1 GQA + sigmoid output gate in `Qwen3.5-0.8B`).
3. Classify every head across a 1,000-sequence calibration batch into **four disjoint operational buckets**:
   - **Zero-Sink-Dead (ZSD — Clean Empty Rooms):** $|\operatorname{coh}(h)| < \tau_{\text{death}}(d)$ AND $p_{\text{sink}}(h) < \tau_{\text{sink}}$ AND zero-ablation $\Delta\text{PPL} < 0.01$. *(Safe to prune OR reclaim as orthogonal sidecar bays for Pathway 4!)*
   - **Sink-Dead (Garbage Chutes — EXCLUDE):** $|\operatorname{coh}(h)| < \tau_{\text{death}}(d)$ AND $p_{\text{sink}}(h) \ge \tau_{\text{sink}}$. *(Never route ONN/adapter energy here—`batter` proved Sink-Dead heads act as black holes! Do not build fake sink oscillators; preserve BOS tokens in any sliding-window attention.)*
   - **Live Negative / Copy-Suppression Head (McDougall et al., 2023 — PROTECT):** $|\operatorname{coh}(h)| \ge \tau_{\text{death}}(d)$ with negative $\operatorname{coh}(h)$ / negative eigenvalues in $W_U W_{OV}^{(h)} W_E$, where zero-ablation increases repetition / miscalibration. *(PROTECT — never prune!)*
   - **Live Positive / Semantic / Induction Head (PROTECT):** $|\operatorname{coh}(h)| \ge \tau_{\text{death}}(d)$ with positive logit/residual contribution.
4. **Mandatory `HookPoint::PreGate` & Transmission Unit-Probe (`Qwen3.5-0.8B`):** On `Qwen3.5-0.8B`'s 6 gated full-attention layers (`3, 7, 11, 15, 19, 23`), frozen sigmoid gates choke ZSD heads by $3.5\times\text{–}23.8\times$. Any attention-side ONN splice or readout MUST hook **pre-gate** ($y = W_o(x \odot g) + \Delta y_{\text{ONN}}$) and pass `wbatter probe`'s deterministic linear transmission conservation check ($\|\Delta o_{\text{expected}}\|_2 = (1 - p_{\text{sink}})\|\delta v_{\text{proj}}\|_2$, $R^2 \ge 0.999$)!

---

## 4. Staged Validation Test Plan

### Phase 0: Linearization Ceiling & Exact Algebra Checks (Before ONN Training)
1. **Algebraic Identity Unit Tests:**
   - Verify $\| (A z + B \bar{z})_{\mathbb{R}} - W_{\text{eff}} x \|_\infty < 10^{-6}$ for arbitrary asymmetric $W_{\text{eff}} \in \mathbb{R}^{1024 \times 1024}$.
   - Verify exact resolvent match: for linear leaky ONN ($\beta=0, \phi(s)=s, \omega=0, \gamma_{\text{leak}}=1$), setting $W_{\text{DEQ}} = W_{\text{eff}}(I + W_{\text{eff}})^{-1}$ matches $(I + W_{\text{eff}}) x$ to $< 10^{-5}$, whereas naive $W_{\text{DEQ}} = W_{\text{eff}}$ has large error!
2. **SwiGLU Linearization Ceiling Diagnostic (`Qwen3-0.6B` & `Qwen3.5-0.8B`):**
   - Across all layers $l \in \{0, \dots, L-1\}$, measure the held-out explained variance $R^2$ and spliced $\Delta\text{PPL}$ of:
     - `W_eff_orig` ($0.5 W_{\text{down}} W_{\text{up}}$)
     - `W_eff_jac_buggy` (source note's product-of-means)
     - `W_eff_jac_fixed` (exact mean Jacobian)
     - `W_eff_ridge` (calibration Ridge optimal)
   - **Purpose:** Quantifies immediately how much of each SwiGLU layer is even linearly foldable into $D \times D$ ($N=512$), identifying which layers are most amenable to Pathway 3 folding vs. requiring Bipartite Formulation 3B!

---

### Phase 1: `Qwen/Qwen3-0.6B` Validation (`28 layers, D = 1024, D_ffn = 3072, 16Q/8KV, head_dim = 128`)

#### Experiment 1.1: Single-Layer MLP Replacement (Layer 14)
- Compare **5 initialization & architecture arms**, evaluated both **zero-shot (0 steps)** and after **50 / 200 / 1,000 steps of corrected AsymEP calibration** (Pathway 2):
  1. `Random-Init` ($N=512$ Stuart-Landau) — **key control: proves whether Pathway 3 init beats random init!**
  2. `Orig-ZeroData-Fold` ($0.5 W_{\text{down}} W_{\text{up}}$, naive DEQ) — reproduces source note.
  3. `Fixed-Ridge-Fold + Resolvent` ($N=512$, $\omega=0$, exact $W_{\text{DEQ}}$) — corrected compressed Pathway 3.
  4. `Fixed-Ridge-Fold + Schur Pairing` — tests coordinate-pairing fix.
  5. `Bipartite-SL-MLP` ($N_{\text{vis}}=512, N_{\text{hid}}=1536$) — lossless Pathway 3.
- **Metrics:** Spliced WikiText-103 $\Delta\text{PPL}$, top-1/top-5 token agreement with original `Qwen3-0.6B`, logit KL divergence, steps of AsymEP required to hit $\Delta\text{PPL} < 0.25$, and DEQ settling iterations.

#### Experiment 1.2: Head Taxonomy & Safe Pruning Audit (`Qwen3-0.6B`, 28 × 16 = 448 Heads)
- Run the 4-bucket head classifier across all 448 heads (accounting for 2:1 GQA + QK-RMSNorm).
- Verify:
  1. Pruning Dormant heads yields $\Delta\text{PPL} < 0.05$.
  2. Accidentally pruning Negative / Copy-Suppression heads causes measurable repetition-rate increase and NLL degradation on WikiText-103 / copy-suppression prompts (validating the protection rule).

#### Experiment 1.3: Multi-Layer Span & Hybrid Readout Test (`Qwen3-0.6B`)
- **Step A (4-Layer MLP Span, Layers 12–15):** Replace 4 consecutive MLPs with (i) 4 per-layer converted ONN blocks vs. (ii) 1 single $N=512$ bank initialized via multi-layer Ridge vs. source note's additive `sum(W_eff_l)`. Keep Qwen's Attention layers intact.
- **Step B (End-to-End Hybrid Readout Sanity — Testing L757–775):**
  - Keep **frozen `embed_tokens` + final `RMSNorm` + tied `lm_head`** plus a **4-layer sliding-window attention scaffold** (window = 128 + 4 sink tokens) interleaved with 4 converted macro-block ONNs (replacing 24 layers → 4 ONN macro-blocks + 4 attention layers) vs. **1 single ONN + 1 attention layer** (the extreme claim of L771).
  - Measure WikiText-103 PPL and generation coherence (n-gram repetition, distinct-2, qualitative coherence) after 0 steps vs. 500–2,000 AsymEP/distillation steps. *(Do NOT expect zero-shot coherence on a 220× compressed single bank — measure honestly where quality breaks!)*

---

### Phase 2: `Qwen/Qwen3.5-0.8B` Validation (`24 layers: 18 DeltaNet + 6 Gated Attn, D = 1024, D_ffn = 3584`)

#### Experiment 2.1: MLP Conversion on `Qwen3.5-0.8B` (`D_ffn = 3584`)
- Repeat Experiment 1.1 on Layer 10 (inside a DeltaNet block) and Layer 11 (inside a Gated Full-Attention block).
- Check whether `Qwen3.5-0.8B`'s wider MLP (`3584` vs `3072`) has lower $D \times D$ linear fold $R^2$ than `Qwen3-0.6B` and therefore relies even more strongly on Bipartite Formulation 3B.

#### Experiment 2.2: Gated DeltaNet vs. Stuart-Landau Coupling Equivalence Test
- **Specific Test of Source Note L800 & L806:**
  In `Qwen3.5-0.8B`, each Gated DeltaNet layer maintains 16 head states $S_t^{(h)} \in \mathbb{R}^{128 \times 128}$ updated via:
  $$S_t^{(h)} = \alpha_t^{(h)} S_{t-1}^{(h)} \big(I - \beta_t^{(h)} k_t^{(h)} (k_t^{(h)})^T\big) + \beta_t^{(h)} v_t^{(h)} (k_t^{(h)})^T$$
  after a short causal `conv1d` (kernel = 4).
- **Test Design (Honest 1-to-1 Head-Matched Mapping First!):**
  - Rather than falsely compressing 18 layers × 4.72M floats into one $N=512$ matrix, convert **one Gated DeltaNet layer** into **16 parallel $N_h = 64$ ($2N_h = 128$) Stuart-Landau oscillator sub-banks** whose coupling matrix $W_{\mathbb{R}}^{(h)}(t) \in \mathbb{R}^{128 \times 128}$ directly receives the DeltaNet fast-weight state $S_t^{(h)}$ (with `conv1d` preserved at input and SiLU output gate preserved at readout).
  - Evaluate:
    1. **Exactness at linear limit** ($\beta_{\text{cubic}}=0, \omega=0$, 1-step readout): should achieve $\Delta\text{PPL} \approx 0.0$ (exact equivalence sanity check!).
    2. **Effect of turning on Stuart-Landau nonlinear DEQ settling** ($\beta_{\text{cubic}} > 0$, multi-step relaxation) on `Qwen3.5-0.8B` perplexity and long-context retrieval vs. native 1-step linear DeltaNet!
    3. **Compression test:** Measure how rapidly quality degrades if you fold 16 heads ($16 \times 128 \times 128$) down to 4 heads or 1 shared $N=512$ bank.
- Keep `Qwen3.5-0.8B`'s **6 Gated Full-Attention layers** (`3, 7, 11, 15, 19, 23`, `head_dim = 256`, 8Q/2KV) untouched as the attention scaffold (and run the 4-bucket head taxonomy on those $6 \times 8 = 48$ full-attention heads).

---

### Phase 3: Expansion Model Matrix (Only If Phases 1–2 Pass)

| Tier | Model Candidates | Purpose |
|---|---|---|
| **3A: Larger Dense Qwen** | `Qwen3-1.7B` ($D=2048, D_{\text{ffn}}=6144$) | Check whether higher width improves $D \times D$ Ridge fold $R^2$ and multi-layer span conversion. |
| **3B: Cross-Family Dense** | `Llama-3.2-1B` ($D=2048$), `SmolLM3-3B` | Test SwiGLU folding & GQA head taxonomy outside Qwen. |
| **3C: Non-SwiGLU / Complex** | `Gemma-3-1B` (GeGLU + local/global attn), `Gemma-3n` (only last!) | Test GeGLU analytical folding and whether PLE/AltUp architectures can be handled via per-stream banks. |

---

## 5. Quantitative Go / No-Go Gates

| Gate | Metric | Pass Threshold (Proceed) | Caution / Pivot Trigger | Kill Trigger |
|---|---|---|---|---|
| **G3.0 (Ceiling)** | Ridge $D \times D$ linear fold $R^2$ on Layer 14 SwiGLU (`Qwen3-0.6B`) | $R^2 \ge 0.45$ AND beats `0.5 * W_down @ W_up` by $\ge +0.20$ $R^2$ | $R^2 \in [0.20, 0.45]$ → drop compressed $D \times D$ replacement and pivot to **Bipartite 3B** | Ridge $R^2 < 0.15$ (MLP too nonlinear for linear folding; Bipartite 3B only) |
| **G3.1 (Init Benefit)** | AsymEP steps to reach target MSE/$\Delta\text{PPL}$: Analytical Init vs. Random Init | $\ge 3\times$ fewer AsymEP steps OR $\ge 30\%$ lower zero-shot/50-step $\Delta\text{PPL}$ | $1.5\text{–}3\times$ speedup (useful warm-start, not standalone zero-shot) | Analytical init fails to beat random init after 50 steps → kill Pathway 3 folding |
| **G3.2 (Single Layer)** | 1-layer MLP drop-in spliced $\Delta\text{PPL}$ after $\le 200$ AsymEP steps | $\Delta\text{PPL} \le 0.30$ (compressed $N=512$) OR $\le 0.05$ (Bipartite 3B) | $\Delta\text{PPL} \in (0.30, 1.0]$ → inspect Schur pairing & resolvent damping | $\Delta\text{PPL} > 2.0$ even with Bipartite 3B |
| **G3.3 (Qwen3.5 DeltaNet)** | Head-matched DeltaNet $\to$ Stuart-Landau layer splice $\Delta\text{PPL}$ | Linear limit $\Delta\text{PPL} < 0.01$; nonlinear settling $\Delta\text{PPL} \le 0.25$ | Nonlinear settling hurts PPL $> 0.5$ → keep linear delta-rule state for fast layers and reserve ONN for Pathway 4 | Compression to 1 bank loses $> 5$ PPL → confirms per-layer/per-head capacity is non-negotiable |
