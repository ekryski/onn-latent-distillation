# Pathway 2: Offline Latent-Space Distillation via Corrected AsymEP

**Related Audit:** [00-critical-review-and-fixes.md](./00-critical-review-and-fixes.md) (Flaws **F1, F2, F3, F7, F8, F12**)  
**Prior-Art Integrations:** [03-oscillator-models-and-prior-evidence.md](./03-oscillator-models-and-prior-evidence.md) (5 mandatory attribution controls, 4-way injection ablation, sparsity/modularity sweep, exact Cardano split, `D-LinOSS`/`coRNN`/Higher-Order arms), [02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md) (Step-10 live tensor guards)  
**Lean 4 Proof Gates:** **Gates L1, L3, L4** — [WidelyLinear.lean](./lean/ONNGeometry/WidelyLinear.lean), [StuartLandauJacobian.lean](./lean/ONNGeometry/StuartLandauJacobian.lean), [AsymEP.lean](./lean/ONNGeometry/AsymEP.lean) ([Formal Verification Plan](./01-lean4-formal-verification-plan.md))  
**Source Note Scope:** Lines 240–322, 487–505, 548–595, 650–698, 884 of [ONN latent geometry.md](./ONN%20latent%20geometry.md)

---

## 1. Core Hypothesis

Can a **Complex Stuart-Landau Oscillatory Neural Network (ONN)** be trained **without backpropagation** — using corrected **Asymmetric Equilibrium Propagation (AsymEP)** — to distill the latent representation map of one or more frozen LLM layers ($h_l \to h_{l+k}$), matching both:
1. The exact gradient direction of Implicit Function Theorem (IFT) / Backprop-Through-Equilibrium training, and
2. The downstream functional utility of the replaced LLM layer(s) when spliced back into the frozen Transformer?

This pathway isolates **offline backprop-free training of ONN dynamics** from analytical weight conversion (Pathway 3) and live online episodic memory (Pathway 4).

---

## 2. Pathway-Specific Flaws Identified & Exact Fixes

| Flaw | What the Source Note Did | Why It Breaks | Corrected Design |
|---|---|---|---|
| **F1: Broken `curl_fix`** | Injected constant `-0.5 * phi(z_free) @ A_asym.T` in nudged phase (L997). | Non-zero update at zero loss; gives $J_{\text{sym}}^{-1}$ instead of $J^{-T}$; misses $i\omega$, $D_\phi$, $B-B^T$. | Exact state-dependent correction $(J(s^*)^T - J(s^*))(s - s^*)$ in real coordinates $\mathbb{R}^{2N}$, plus **centered ($\pm\beta$) nudging** (Scurria et al., 2026 + Laborieux et al., 2021). |
| **F2: Strictly Symmetric Weight Update** | `dA = pn @ pn^H - pf @ pf^H` and `dB = pn @ pn^T - pf @ pf^T` (L1006–1007). | `dA` is always Hermitian and `dB` always symmetric — mathematically impossible to learn asymmetric couplings! | True non-conservative adjoint rule: $\nabla_{W_{\mathbb{R}}} \mathcal{L} = -\frac{1}{B} \sum_b \hat{\lambda}^{(b)} \phi(s^{*(b)})^T$, where $\hat{\lambda} = \frac{s^{+\beta} - s^{-\beta}}{2\beta}$. |
| **F3: 20× Bifurcation Error** | $\mu = -0.05$ with no $-\gamma_{\text{leak}} z$ term; claimed critical edge at $\rho_c = 1 - \mu = 1.05$ (L905, L1159). | Continuous-time threshold is $\alpha(\Omega + W_{\mathbb{R}}) = -\mu = 0.05$; decay time $\tau = 20$ units! | Add explicit unit leak $\gamma_{\text{leak}} = 1.0$ ($\tilde{\mu}_i = \mu_i - 1.0 \approx -1.05$); monitor true spectral abscissa $\alpha(J) < 0$. |
| **F7: Momentum ≠ Anderson & Unconverged Free State** | 10 heavy-ball steps (`dt=0.15`), stopping far from $\dot{s}=0$ (L952–963). | Free-phase drift contaminates `s_nudged - s_free`; momentum destabilizes spirals. | True **Type-II Anderson Acceleration** ($m = 6$, scale-invariant Tikhonov ridge, 2 Euler warm-up steps, residual tol $< 10^{-5}$). Never reuse free Anderson buffer in nudged solve. |
| **F8: Limit Cycles from $\omega \in [-1, 1]$** | Wide natural frequencies `linspace(-1, 1, N)` with tiny damping (L906). | Drives network into rotating limit cycles where $\dot{z}=0$ does not exist, breaking EqProp. | Initialize $\omega_i \in [-0.1, 0.1]$ (with $\gamma_{\text{leak}} = 1.0$) and ablate $\omega = 0$ vs learnable $\omega$. |
| **F12: 2× Redundant Complex FLOPs** | Separate complex matmuls `A @ pz + B @ pz.conj()` (8 real matmuls). | 2× FLOPs + weak `complex32` Tensor Core support. | Use isomorphic real matrix $W_{\mathbb{R}} \in \mathbb{R}^{2N \times 2N}$ (4 real matmuls, native `bf16`/`fp32`, lossless $W_{\mathbb{R}} \leftrightarrow (A, B)$). |
| **Loss Function Blind Spot** | Raw uncentered cosine loss `1 - cos(P x, h)` (L502). | Ignores output norm (critical for residual stream!) and is artificially inflated by LLM anisotropy. | Use **Combined Norm + Direction Loss**: $\mathcal{L} = \frac{\|\hat{h} - h_{\text{tgt}}\|_2^2}{\|h_{\text{tgt}}\|_2^2 + \epsilon} + \lambda_{\text{cos}}(1 - \cos(\hat{h}_c, h_{\text{tgt}, c}))$, evaluated in residual-stream scale. |

---

## 3. Corrected Architecture & Training Formulation

### 3.1 Single-Layer and Multi-Layer Distillation Topology
Given frozen LLM hidden states at input tap $h_{\text{in}} = h_l \in \mathbb{R}^D$ and target tap $h_{\text{tgt}} = h_{l+k} \in \mathbb{R}^D$ ($k \in \{1, 2, 4\}$):
- **Residual Delta Parameterization (Crucial Fix):** Instead of forcing the ONN to reconstruct the entire identity skip connection $h_l$, distill the **layer transformation delta** $\Delta h_{\text{tgt}} = h_{l+k} - h_l$ (standardized by calibration RMS $\sigma_{\Delta}$):
  1. Drive input: $x_{\text{drive}} = P_{\text{in}} \big(\operatorname{RMSNorm}_{\text{cal}}(h_l)\big) \in \mathbb{R}^{2N}$ (where $P_{\text{in}} = I$ when $2N = D$, or a learned/Stiefel projection when $2N < D$).
  2. Free-phase DEQ settle: Solve $F(s^*; x_{\text{drive}}, W_{\mathbb{R}}, \mu, \omega) = 0$ via Type-II Anderson Acceleration until $\max |F(s^*)| < 10^{-5}$.
  3. Readout: $\widehat{\Delta h} = \sigma_{\Delta} \cdot P_{\text{out}} s^*$, and reconstructed state $\hat{h}_{l+k} = h_l + \widehat{\Delta h}$.
- **Why Residual Delta Distillation Works Far Better:** In Transformers, $h_{l+k}$ is ~90–97% correlated with $h_l$. Predicting $h_{l+k}$ directly achieves deceivingly high cosine similarity (~0.95) even for a zero-output dummy model! Predicting $\Delta h = h_{l+k} - h_l$ forces the ONN to learn the *actual computation* of layers $l \dots l+k-1$.

### 3.2 Three Gradient Engines (Head-to-Head Comparison)
To rigorously validate AsymEP without confounding optimizer bugs with architecture limits, implement all three gradient engines on the exact same `RealWidelyLinearStuartLandau` core ([00-critical-review-and-fixes.md §4](./00-critical-review-and-fixes.md)):
1. **Engine A — Centered Nonlinear AsymEP (Target Algorithm):**
   $\dot{s} = F(s) + (J(s^*)^T - J(s^*))(s - s^*) \mp \beta \nabla_s \mathcal{L}(s)$, $\hat{\lambda} = \frac{s^{+\beta} - s^{-\beta}}{2\beta}$, $\beta \in \{10^{-2}, 10^{-3}\}$.
2. **Engine B — Exact Linearized IFT Adjoint (GPU Oracle):**
   Solves $J(s^*)^T \lambda = \nabla_s \mathcal{L}(s^*)$ via Anderson/GMRES (the exact $\beta \to 0$ limit of AsymEP).
3. **Engine C — Unrolled Autograd BPTT (Control Baseline):**
   Standard PyTorch backprop through $K = 20$ fixed ODE steps (validates whether equilibrium modeling helps or hurts vs. fixed-depth recurrent ODE).

*(Note: For updating $W_{\mathbb{R}}$, apply AdamW to the AsymEP-computed gradients `grad_W, grad_mu, grad_omega` + soft spectral-abscissa regularization whenever $\alpha(J_{\text{lin}}) > -0.15$ to prevent bifurcation blowup during training.)*

---

## 4. Staged Validation Test Plan

### Phase 0: Mathematical & Gradient Oracle Verification (Mandatory Gate — No LLM Required)
Run on synthetic nonlinear target maps ($N \in \{32, 128, 512\}$, asymmetric random $W_{\mathbb{R}}$ scaled so $\alpha(J) \approx -0.3$, non-zero $\omega$):
1. **Zero-Loss Invariance Test:** Set `grad_L_s = 0`. Assert $\|\nabla_{W_{\mathbb{R}}}\mathcal{L}\|_\infty = 0$ identically. *(Verifies Bug F1 is dead.)*
2. **Asymmetry Learning Test:** Train on a purely **skew-symmetric / directed** synthetic teacher $y = W_{\text{skew}} x$ ($W_{\text{skew}} = -W_{\text{skew}}^T$). Verify that the corrected AsymEP drives loss $< 10^{-4}$ while the original note's Hermitian `pn @ pn^H - pf @ pf^H` completely fails ($\text{loss} \approx \text{init}$). *(Verifies Bug F2 is dead.)*
3. **Gradient Alignment Sweep ($\beta \in \{10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}\}$):**
   - Measure cosine similarity and relative L2 error between Engine A (Centered AsymEP), One-Sided AsymEP (control showing $\mathcal{O}(\beta)$ bias), Engine B (Exact IFT), and finite-difference / PyTorch autograd ground truth across `(W_real, mu, omega)`.
   - **Pass Gate:** Cosine similarity $> 0.9999$ and relative L2 error $< 10^{-3}$ at $\beta = 10^{-3}$.
4. **Anderson Convergence Profile:** Verify `anderson_solve` reaches $\max|F(s^*)| < 10^{-5}$ in $\le 15$ free iterations and $\le 8$ nudged iterations across $\alpha(J) \in \{-0.8, -0.4, -0.15\}$, and compare speed vs. explicit Euler / heavy-ball momentum.

---

### Phase 1: `Qwen/Qwen3-0.6B` Validation (`28 layers, D = 1024`)

#### Dataset & Setup
- **Training corpus:** 50,000–200,000 token activations cached from FineWeb-Edu / WikiText-103 (sequences of length 512, excluding BOS).
- **Held-out eval:** WikiText-103 validation split + Lambada / HellaSwag subset (measuring **end-to-end spliced model quality**, not just latent MSE!).

#### Experiment 1.1: Single-Layer MLP Distillation (Layer 14, Token-Independent Baseline)
- **Target:** Distill `layers[14].mlp` (`h_post_norm -> mlp_out`) with $N = 512$ ($2N = 1024 = D$).
- **Arms (Including Paper 1's 5 Mandatory Attribution Controls — `oscillator-research` §2.3.3):**
  1. `ONN-AsymEP` (Engine A, centered $\beta=10^{-3}$)
  2. `ONN-IFT` (Engine B, exact adjoint oracle)
  3. `ONN-BPTT` (Engine C, unrolled autograd + **Exact Operator-Split Cardano Integrator** arm from Paper 2 App. E!)
  4. **Frozen-ONN Twin (Control 1):** Freeze $W_{\mathbb{R}}, \mu, \omega$ at init; train ONLY `P_in, P_out` (prevents attributing readout/projection learning to oscillator dynamics).
  5. **Decoder-Only / `Linear-Ridge` (Control 2):** Closed-form $D \times D$ linear map + param-matched 2-layer MLP without ONN dynamics.
  6. **Uncoupled Control $W_{\text{off-diag}} = 0$ — BOTH Retrained AND Zeroed-at-Test (Control 3):** Isolates what inter-oscillator coupling actually contributes vs. readout mismatch (solving `AKOrN` Fig. 8's ambiguity).
  7. **Sparsity / Modularity + Randomized Twin (Control 4):** Compare dense $W_{\mathbb{R}}$ vs. `50%, 80%, 95%` block-modular sparse masks vs. **random sparse mask at identical nonzero count** (testing `Un-0`'s global-lock prevention claim).
  8. **State- & Budget-Matched Non-SL Controls (Control 5):** `Zero-Delta` lower bound, **Leaky-Integrator Bank**, **`D-LinOSS`** (diagonal 2nd-order linear oscillator), and **Higher-Order Triadic / Winfree** arms (only if pairwise Stuart–Landau stalls).
- **Mandatory Step-10 Live Tensor Health Guard (`batter-verify` Gate 1):** Abort immediately if any trainable tensor has dead gradients, zero updates, or NaN/Inf by step 10.
- **4-Way Input-Injection Ablation (`oscillator-research` Paper 1 §3.2 #5):** Holding the `N=512` bank and readout fixed on Layer 14, compare: (a) additive drive `+ κ x_drive`, (b) phase-coupled / exact-rotation forcing (`z ← z * exp(i dt d)`), (c) input-modulated frequencies `ω_i(x)`, and (d) input-gated coupling `S(x) ⊙ (W_real phi(s))`.
- **Frequency-Training Ablation (Paper 1 §3.1.2):** Compare fixed $\omega = 0$ vs. fixed log-spaced $\omega$ vs. Laplacian-eigenvector-seeded $\omega$ (Ahmadi 2026) vs. gradient-trained $\omega$ across 3 seeds.
- **Iso-Parameter Scaling Curve (Paper 1 §2.3.4):** Sweep $N \in \{64, 128, 256, 512, 1024\}$ against matched MLP / `D-LinOSS` / Leaky-Integrator baselines to measure scaling slope before committing to Phase 3!
- **Key Question:** Does coupled nonlinear Stuart–Landau (`ONN-AsymEP`) **beat `Linear-Ridge`, the Frozen-ONN Twin, the Retrained Uncoupled ($W=0$) Twin, AND the Leaky-Integrator/`D-LinOSS` controls** on `layers[14].mlp`?
- **Metrics:** Explained variance $R^2$ on $\Delta h$, centered cosine similarity, **end-to-end spliced WikiText-103 $\Delta\text{PPL}$**, logit KL divergence $D_{\text{KL}}(p_{\text{orig}} \| p_{\text{spliced}})$, % unconverged DEQ solves, mean DEQ iterations, and multi-seed mean $\pm$ std (3 seeds).

#### Experiment 1.2: Multi-Layer Span Distillation (Layers 12–15, $k = 4$ Layers)
- **Target:** Distill the combined residual delta of 4 layers (`h_12 -> h_16 - h_12`, **MLP-only span** first, then **full Attention+MLP span** with recurrent carry-over $z_{t-1}^* \to z_t^{(0)}$ across tokens).
- **Topology Ablation (Testing Source Note L650–693):**
  - Arm 1: **One weight-tied bank** ($N = 512$, and widened $N = 1024$ via Stiefel projection $P_{\text{in}}, P_{\text{out}}$).
  - Arm 2: **2-macro-block stacked ONN** (two $N = 512$ banks in series: Layers 12–13 and 14–15, testing whether AsymEP nudges suffer attenuation across 2 stacked equilibrium blocks as warned on L688).
- **Oscillator Count & Frequency Sweep:**
  - $N \in \{128, 256, 512, 1024\}$ (checking where attractor crowding starts).
  - $\omega = 0$ vs. learnable $\omega \in [-0.1, 0.1]$ vs. original note's $\omega \in [-1, 1]$ (confirming F8).

---

### Phase 2: `Qwen/Qwen3.5-0.8B` Validation (`24 layers: 18 DeltaNet + 6 Gated Attn, D = 1024`)

#### Experiment 2.1: Single-Layer MLP Distillation (Layer 12, `intermediate_size = 3584`)
- Same protocol as Phase 1.1 on `Qwen3.5-0.8B` (`MLP` is wider: $3.5\times D$ vs $3\times D$ in `Qwen3-0.6B`).

#### Experiment 2.2: Recurrent Gated DeltaNet Block Distillation (Layers 8–10 → Layer 11 Input)
- **Why Qwen3.5-0.8B is special here:** Layers `8, 9, 10` form a contiguous **3-layer Gated DeltaNet recurrent macro-block** right before Full Attention Layer 11 (`full_attention_interval = 4`).
- **Task:** Distill the sequential hidden-state evolution $(h_8(t))_{t=1}^T \mapsto (h_{11}(t) - h_8(t))_{t=1}^T$ using a **state-carrying Stuart-Landau ONN** (initializing token $t$'s DEQ solve from $s_{t-1}^*$, and optionally adding a gated temporal coupling $\alpha_{\text{mem}} s_{t-1}^*$ into `x_drive` so sequence information is explicitly retained at equilibrium!).
  - *Crucial dynamical subtlety:* In a pure contractive DEQ ($\alpha(J) < 0$), the fixed point $s_t^*$ is **unique and independent of initialization $s_{t-1}^*$**! Therefore, merely "initializing `z_t` from `z_{t-1}^*`" (as claimed on L872) gives **ZERO temporal hysteresis** in the contractive regime! To carry sequence state across tokens in a contractive DEQ, you **MUST** feed $s_{t-1}^*$ explicitly into the driving input (`x_drive_t = x_in_t + W_rec @ phi(s_{t-1}^*)`)! (Or run in a genuinely multistable supercritical regime, which breaks unique-fixed-point DEQ convergence.)
- **Comparison Baselines:**
  - Stateless ONN (only warm-started from $s_{t-1}^*$ — tests our critique above!).
  - Explicitly recurrent ONN (`x_drive_t = x_in_t + W_rec @ phi(s_{t-1}^*)`) + **Multi-Lag Delay-Coupled** ($\tau \in \{0, 1, 2, 4\}$) and **`coRNN` / `D-LinOSS`** ($\mathcal{O}(\log T)$ parallel scan) oscillator arms!
  - State-matched **Leaky-Integrator Bank**, **Echo State Network (ESN)**, and standard single-layer GRU / Linear DeltaNet matched for parameter count (~4M params).

---

### Phase 3: Expansion Model Matrix (Only If Phases 1–2 Pass)

| Tier | Model Candidates | Purpose |
|---|---|---|
| **3A: Width Scaling** | `Qwen3-1.7B` ($D=2048$), `Qwen3-4B` ($D=2560$) | Test whether $N=512$–$1024$ bottleneck distillation scales to larger widths and deeper MLPs (`intermediate_size = 6144–9728`). |
| **3B: Alternative Families** | `Llama-3.2-1B` ($D=2048$), `Gemma-3-1B` ($D=1152$) | Verify AsymEP distillation generalizes across GeGLU / SwiGLU and non-Qwen residual stream statistics. |

---

## 5. Quantitative Go / No-Go Gates

| Gate | Metric | Pass Threshold (Proceed) | Caution / Pivot Trigger | Kill Trigger |
|---|---|---|---|---|
| **G2.0 (Oracle)** | Centered AsymEP vs. Exact IFT gradient cosine & zero-loss invariance | Cosine $> 0.9999$, rel L2 $< 10^{-3}$, zero-loss grad $= 0$ | Needs $\beta = 10^{-4}$ in float64? Check fp32 precision floor | Cosine $< 0.99$ (bug in Jacobian or solver) |
| **G2.1 (Solver)** | Free & nudged DEQ convergence rate on `Qwen3-0.6B` batches | $\ge 99.5\%$ converge to $< 10^{-5}$ in $\le 20$ iters | $95\text{–}99.5\%$ → tighten spectral abscissa clamp to $\alpha \le -0.2$ | $< 90\%$ convergence or NaN divergence |
| **G2.2 (Single MLP)** | Spliced Layer 14 MLP: ONN-AsymEP vs Linear-Ridge & ONN-IFT | Beats `Linear-Ridge` by $\ge +0.05$ $R^2$ AND $\Delta\text{PPL} \le 0.5$ AND matches `ONN-IFT` within $5\%$ | Ties `Linear-Ridge` → cubic saturation too weak; test bipartite ONN or higher-order coupling | Worse than `Linear-Ridge` OR $\Delta\text{PPL} > 2.0$ on single MLP |
| **G2.3 (Qwen3.5 Block)** | 3-layer DeltaNet macro-block distillation spliced into `Qwen3.5-0.8B` | Explicit recurrent ONN beats stateless warm-start AND $\Delta\text{PPL} \le 1.5$ | Needs 2 stacked blocks instead of 1 bank | $\Delta\text{PPL} > 5.0$ or fails to beat zero-delta baseline |
