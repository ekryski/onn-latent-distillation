# 05 — Non-Abelian Oscillators (`SL-Lohe` / 4D Quaternions), Rotational GDN & Stability Calculus

This document specifies our next architectural frontier: moving beyond 2D commutative (Abelian) Stuart-Landau oscillators into **3D (`SL-Lohe`, $SO(3)$)** and **4D (Quaternionic, $SU(2)$)** non-Abelian oscillators, upgrading `Qwen3.5`'s Gated DeltaNet layers to **Oscillatory / Rotational GDN**, hardening control gates with discrete snapping, accelerating DEQ/oscillator math on GPUs, and enforcing the **Complete Crouzeix** stability guard.

---

## 1. Abelian vs. Non-Abelian Oscillators: What Changes Mathematically?

A common intuition is "Abelian = static knowledge, non-Abelian = neuron relationships." More precisely, **Abelian vs. non-Abelian is about whether the *order* of state updates matters**:

| Dimension | State Space & Rotation Group | Commutative? | Expressive Class | What It Can / Cannot Track in 1 Layer |
| --- | --- | :---: | --- | --- |
| **1D Real** *(standard GDN decay)* | $\mathbb{R}_{>0}$ | Yes | Monotone filtering | Exponential decay & selective outer-product writes; **cannot** rotate or count mod $N$. |
| **2D Complex** *(Stuart-Landau, D-LinOSS, RoPE)* | $\mathbb{C} \cong \mathbb{R}^2$, $SO(2) \cong U(1)$ | **Yes** ($R_A R_B = R_B R_A$) | **$TC^0$** (Abelian) | Modular counting (`mod N`), sums, periodic clocks, frequency-tagged binding. **Cannot** track non-commutative state ($S_5$, swaps, nested scopes). |
| **3D Vector** *(`SL-Lohe`)* | $\mathbb{R}^3$, $SO(3)$ | **No** ($R_A R_B \ne R_B R_A$) | **$NC^1$-complete** | Contains $A_5$ (icosahedral simple group); by **Barrington's Theorem**, input-selective $SO(3)$ products simulate *any* finite-state automaton in constant depth! |
| **4D Quaternion** *(Quaternionic SL)* | $\mathbb{H} \cong \mathbb{R}^4$, $SU(2)$ | **No** ($q_A q_B \ne q_B q_A$) | **$NC^1$-complete** | Universal double cover of $SO(3)$ + **normed division algebra** (Hurwitz's Theorem: only 1D, 2D, 4D, 8D exist — no 3D multiplication, no gimbal lock!). |

### Important Clarification on 4D Coordinates
In 4D quaternionic oscillators $q = w + xi + yj + zk \in \mathbb{H}$, the 4 coordinates are **not** `(x, y, z, time)`:
* A unit quaternion $u \in S^3 \cong SU(2)$ encodes a 3D rotation via **$w = \cos(\theta/2)$** (rotation angle) and **$(x, y, z) = \sin(\theta/2)\,\hat{\mathbf{n}}$** (rotation axis).
* An unnormalized 4D Stuart-Landau quaternion $z_i \in \mathbb{H} \cong \mathbb{R}^4$ has **1 radial amplitude** $r_i = \|z_i\|_2 \ge 0$ plus **3 rotational degrees of freedom** ($z_i / r_i \in SU(2)$).
* **Time / token order** remains the sequence index $t = 1, \dots, T$, encoded in the non-commutative product $u_T \cdots u_2 u_1$ — which is **still associative** ($(u_3 u_2) u_1 = u_3 (u_2 u_1)$), so $O(\log T)$ parallel prefix scan still works!

### Why 2D Stuart-Landau Still Beats 1D Kuramoto — and the Normalization Law
1D Kuramoto pins every state to the unit circle ($|z_i| = 1$, phase only), discarding radial magnitude. Our Tier-3 `atan2` round-trip ablation refuted phase-only projection (`104×–257×` worse KL on `Qwen3-0.6B` and `Qwen3.5-0.8B`). That yields a strict **two-part normalization law** for 3D/4D oscillators:

1. **Oscillator *State* $\mathbf{z}_i \in \mathbb{H} \cong \mathbb{R}^4$ MUST remain UNNORMALIZED (more expressive):**
   * Unnormalized state carries **both** radial amplitude $r_i = \|\mathbf{z}_i\|_2 \ge 0$ (feature salience / confidence / ability to turn off at $r_i = 0$) **and** 3D orientation $u_i = \mathbf{z}_i / r_i \in SU(2)$.
   * Bounding is handled *softly* by supercritical cubic saturation $-\gamma \|\mathbf{z}_i\|_2^2 \mathbf{z}_i$ — never by hard sphere projection $\|\mathbf{z}_i\| = 1$.
2. **Rotational *Transition Operator* $u_t \in SU(2)$ inside `R-GDN-4D` MUST be NORMALIZED ($\|u_t\|_2 = 1$), paired with a separate bounded scalar decay $\alpha_t \in (0, 1]$:**
   * Normalizing the quaternion generator $u_t = \tilde{u}_t / \|\tilde{u}_t\|_2$ guarantees $L(u_t)$ is an exact orthogonal rotation ($L(u_t)^\top L(u_t) = I_4$, zero singular-value drift across `32K+` tokens).
   * Separating $\alpha_t \in (0, 1]$ gives clean, decoupled Crouzeix stability control over *magnitude* without distorting *non-Abelian rotation*.

---

## 2. Equations of Motion & What Parameters We Actually Train

### General $d$-Dimensional Stuart-Landau-Lohe ($d \in \{2, 3, 4\}$)
For $N$ oscillators $\mathbf{z}_i \in \mathbb{R}^d$ ($D = d N$ total latent dims):

$$
\dot{\mathbf{z}}_i = \lambda_i \mathbf{z}_i - \gamma_i \|\mathbf{z}_i\|_2^2 \mathbf{z}_i + \Omega_i \mathbf{z}_i + \sum_{j=1}^N W_{ij} \mathbf{z}_j + \mathbf{u}_i
$$

where:
* $\lambda_i \in \mathbb{R}$: **Hopf bifurcation / damping threshold** (trainable, guarded).
* $\gamma_i > 0$: **supercritical cubic saturation** (smooth amplitude limiting).
* $\Omega_i \in \mathfrak{so}(d)$: **skew-symmetric intrinsic rotation generator** ($d=2$: scalar frequency $\omega_i$; $d=3$: cross-product axis $\boldsymbol{\Omega}_i \times \mathbf{z}_i$; $d=4$: quaternion imaginary generator $q \mapsto \omega_i \cdot q$).
* $W_{ij} \in \mathbb{R}^{d \times d}$: **widely-linear non-symmetric coupling blocks** ($W \ne W^\top$).
* **Eigenvalues are NOT separate free parameters** — they are the emergent spectrum of $J_{\text{lin}} = \text{blockdiag}(\lambda_i I_d + \Omega_i) + W$, shaped indirectly by training $(\lambda, \Omega, W)$ under spectral constraints.

### Why All Existing Lean 4 + AsymEP Proofs Carry Over
For *any* dimension $d \ge 2$, the cubic saturation Jacobian is:

$$
\frac{\partial}{\partial \mathbf{z}_i}\!\left(-\gamma_i \|\mathbf{z}_i\|_2^2 \mathbf{z}_i\right) = -\gamma_i \bigl(\|\mathbf{z}_i\|_2^2 I_d + 2 \mathbf{z}_i \mathbf{z}_i^\top\bigr) \preceq 0
$$

which remains negative semidefinite everywhere! Therefore, our Lean 4 theorems (`WidelyLinear`, `StuartLandauJacobian`, `AsymEP`, `OnlinePlasticity`) generalize cleanly from $\mathbb{R}^{2N}$ to $\mathbb{R}^{3N}$ and $\mathbb{R}^{4N}$.

---

## 3. Smooth vs. Discontinuous Oscillation Onset (SNR Analysis)

| Regime | Bifurcation Type | Behavior Near Threshold | SNR & Training Properties | Where to Use It |
| --- | --- | --- | --- | --- |
| **Smooth Onset** ($\gamma > 0$, supercritical Hopf) | Continuous ($r^* = \sqrt{\lambda/\gamma}$ for $\lambda > 0$, $0$ hysteresis) | Operates just *below* threshold ($\lambda + w(W) < 0$) as a **cochlea-like nonlinear resonant amplifier** | High continuous SNR, smooth gradients/AsymEP, compressive dynamic range, guaranteed unique fixed point | **Inside the oscillator dynamics** (DEQ layers, Rotational GDN, D-LinOSS) |
| **Discontinuous Onset** (subcritical Hopf / hard-snapped lattice gate) | Jump from $0 \to r_{\text{on}}$ with hysteresis / hard deadband | Immune to small filler noise; stays strictly `0` until threshold $\tau + \eta(x)$ is cleared | Zero gradient on flat regions; breaks DEQ continuity; **infinite hold horizon $L_{\text{hold}} = \infty$** | **Outer control switches only** (`DormantTriggerGate`, discrete write gates) |

**Rule:** *Smooth supercritical dynamics inside the memory/compute core; discontinuous hard-snapped gating (with Lemma A.1 deadband) on the outer write/dormancy switches.*

---

## 4. Complete Crouzeix Stability Guard (Constant `2` & Numerical Radius Cap)

From OpenAI Math Family 325 (used in `waffuruai/batter#22` and `waffuruai/egg` Theorem 6), for every bounded operator $A$ and every matrix polynomial $P$:

$$
\|P[A]\|_2 \le \mathbf{2} \sup_{z \in W(A)} \|P(z)\|_2, \qquad w(A) = \max_{\theta \in [0, 2\pi)} \lambda_{\max}\!\left(\frac{e^{i\theta} A + e^{-i\theta} A^*}{2}\right)
$$

* **Why `2` is the universal theorem constant:** It is sharp and dimension-independent. Setting $P(z) = z^k$ bounds ALL $k$ unrolled non-normal steps simultaneously: $\|(A')^k\|_2 \le 2\,w(A')^k$.
* **What we actually cap during training:** We cap the **numerical radius $w(A') \le r_0 < 1$** (not `2`!) via:
  * **Discrete-time streaming layers (Rotational GDN / D-LinOSS):** $r_0 \in [0.90, 0.99]$, penalty $\mathcal{L}_{\text{crouzeix}} = \lambda_{\text{crx}} \max(0, w(A') - r_0)^2$.
  * **Continuous-time DEQ Stuart-Landau layers:** require $w(W_{\text{real}}) \le r_0 |\lambda_{\min}|$ ($r_0 = 0.90$), strictly stronger than our current $\theta = 0$ symmetric check $\lambda_{\max}((W+W^\top)/2)$ and preventing transient non-normal overshoot.
  * **Stacked sidecar / ZSD reader audit:** certify $2\,w(M_{\text{zsd}}) \ll 1.0$ across all active injection layers.

---

## 5. Architecture Spec: Oscillatory / Rotational Gated DeltaNet (`R-GDN`)

Standard `Qwen3.5` Gated DeltaNet updates a matrix state $S_t \in \mathbb{R}^{d_k \times d_v}$ per head with scalar decay $\alpha_t \in (0, 1)$:

$$
S_t = \alpha_t S_{t-1}\bigl(I - \beta_t k_t k_t^\top\bigr) + \beta_t v_t k_t^\top
$$

We upgrade the scalar decay $\alpha_t I$ to a **block-structured oscillatory rotation $R_t$** (3 ablation variants, all $O(1)$ streaming state and $O(\log T)$ parallel scan / chunkwise GPU GEMM):

1. **`R-GDN-2D` (Abelian Complex $SO(2)$):** Replace $\alpha_t I$ with block-diagonal `2×2` damped rotations $\alpha_t \operatorname{diag}\!\bigl(R_{2\times 2}(\theta_{t,m})\bigr)$, where $\theta_{t,m} = \omega_m + \Delta\theta_m(x_t)$ (learned base frequency + input-selective phase step).
2. **`R-GDN-3D` (Non-Abelian `SL-Lohe` $SO(3)$):** Block-diagonal `3×3` Rodrigues rotations $\alpha_t \exp([\boldsymbol{\Omega}_{t,m}]_\times)$ with $\boldsymbol{\Omega}_{t,m} = \boldsymbol{\Omega}_{0,m} + f_m(x_t) \in \mathbb{R}^3$.
3. **`R-GDN-4D` (Non-Abelian Quaternion $SU(2)$):** Block-diagonal `4×4` left-Hamilton multiplication matrices $\alpha_t L(u_{t,m})$ for unit quaternion $u_{t,m} = \frac{q_0 + g_m(x_t)}{\|q_0 + g_m(x_t)\|_2} \in SU(2)$.

### Hard-Snapped Write Gating & Hybrid Discrete State Cube Option
* **Integrating Tom's Discrete Gating (`Family 148 / 251`):** Add an optional straight-through hard-snapped write gate $\beta_t^{\text{hard}} = \beta_t \cdot \mathbb{I}[\ell_t > \tau]$ (so distractor tokens execute exact $\beta_t = 0$, $R_t = I$, giving $L_{\text{hold}} = \infty$) + `DormantTriggerGate` with Lemma A.1 deadband for sidecar deployments.
* **Complementary Role of a Discrete 3D State Cube (`Scope × Key × Time` + `CellLogMonoid`):**
  * **`R-GDN-4D` (Neural Layer):** Differentiable, end-to-end, works on every token in unstructured language, handles fuzzy semantics + non-commutative syntax/state natively.
  * **Discrete 3D State Cube (Symbolic Sidecar):** Non-differentiable external container with exact `f64` paraboloid addressing and associative version-stack `REVERT` — unbeatable for exact `64K` verbatim recall and rollbacks. Test as both an upper-bound comparison arm and a hybrid partner!

---

## 6. Accelerating Iterative DEQ Stuart-Landau on Digital GPUs

When we *do* run iterative DEQ Stuart-Landau (Pathways 2 & 4 backprop-free AsymEP), five engineering optimizations close most of the GPU wall-clock gap:

1. **Block-Diagonal + Low-Rank Coupling ($W = \Lambda + U V^\top$, Woodbury Identity):** Cuts matvecs from $O(N^2)$ to $O(N r)$ and enables closed-form linear resolvent preconditioning via Sherman-Morrison-Woodbury in $O(r^3 + N r)$.
2. **Anderson Acceleration ($m = 4$ history window):** Cuts DEQ convergence from `20–35` fixed-point steps down to **`4–6` iterations**.
3. **Temporal Warm-Start ($z_t^{(0)} = z_{t-1}^*$):** Reuses the prior token's equilibrium, cutting iterations `2×–3×` on smooth text streams.
4. **Fused Custom Kernel (Triton / Metal):** Runs all `4–6` fixed-point iterations inside GPU shared memory / registers, eliminating `~80%` PyTorch per-iter kernel-launch overhead at `d_mem = 64..256`.
5. **Chunkwise Matrix Form for `R-GDN`:** Follows FlashLinearAttention (`WY` representation / `64`-token chunks) to execute `R-GDN-2D/3D/4D` on Tensor Cores at near-native GDN throughput.

---

## 7. Chat-Template Integration Spec

To run any `R-GDN` or Pathway 4 sidecar in real multi-turn chat (`Qwen3.5` ChatML `<|im_start|>role\n...<|im_end|>\n`):
1. **Strict Template Parity:** Wrap all training counterfactual pairs, distillation corpora, and negative anchor prompts with `tokenizer.apply_chat_template(..., add_generation_prompt=True)`.
2. **Role-Aware Write Masking:** Enable online writes *only* on `user` / `tool` content spans; **mask out** system boilerplate, `<|im_start|>`/`<|im_end|>` control tokens (preventing trailing-EOS BOS spikes), and the final query prompt.
3. **Turn-Boundary Injection Port:** Inject contextualized mid-stack memory vectors right before `<|im_start|>assistant\n` (avoiding position-0 BOS capture).
4. **Off-Task Chat Calibration:** Calibrate `DormantTriggerGate` against chat-formatted GSM8K, coding, and general chat negatives so normal conversations hit exact `0.000000` Dormant KL and low Forced-Open KL.

---

## 8. Phased Test Plan (Micro-Benchmark First, Then LLM Transplant)

### Phase 5.1 — Synthetic Expressivity Shootout (CPU/MPS, `< 15 min`)
Compare 5 matched-parameter (`~100K` params, `f32` control path, 3 seeds) single-layer sequence mixers:
* `Arm 0`: Real Gated DeltaNet (`1D` real decay)
* `Arm 1`: Vanilla `D-LinOSS` (`2D` time-invariant harmonic)
* `Arm 2`: `R-GDN-2D` (input-selective $SO(2)$ + delta rule)
* `Arm 3`: `R-GDN-3D` (input-selective `SL-Lohe` $SO(3)$ + delta rule)
* `Arm 4`: `R-GDN-4D` (input-selective Quaternion $SU(2)$ + delta rule)

**Tasks (trained at `L = 64–256`, tested at `L = 256, 1024, 4096`):**
1. **`mod-N` counting ($TC^0$ Abelian):** Expect `Arm 1–4 >> Arm 0`.
2. **`S_5` word problem & variable-swap tracking ($NC^1$ Non-Abelian):** Expect **`Arm 3 & Arm 4 >> Arm 2 >> Arm 0–1`** (the decisive mathematical separation!).
3. **`MQAR` (`K = 4, 16, 32`) with distractors:** Expect `Arm 2–4` (selective delta-rule) `>> Arm 1` (vanilla D-LinOSS), and hard-snapped gating `>>` soft gating at `L = 4096`.
4. **Complete Crouzeix Guard A/B:** Verify $w(A') \le r_0$ prevents `L = 4096` blowup and add `kb_crouzeix_non_normal_blowup` + `kb_bf16_decay_leak` to `phase0_verify.py` (`8/8` known-bad controls).

### Phase 5.1b — Mandatory 2×2 Bifurcation × Gating Factorial Ablation & Normalization Ablation
Never assume our onset or normalization design choices — verify both experimentally on identical parameter budgets (`3` seeds, `f32` control path, tested at `L = 256, 1024, 4096`):

#### A. 2×2 Core-Onset × Outer-Switch Factorial (`B1`–`B4`)

| Arm | Oscillator Core Onset | Outer Control Switch (Write / Dormant) | Metrics Logged | Predicted Outcome |
| --- | --- | --- | --- | --- |
| **`B1` (Proposed)** | **Smooth Supercritical Hopf** ($\gamma > 0$, $\lambda + w(W) < 0$) | **Discontinuous Hard-Snapped** (STE + Lemma A.1 deadband) | SNR (dB), DEQ `converged_pct`, `L_hold`, `S5`/`S6`/`S7` acc, `Dormant KL`, `Forced-Open KL` | **Winner:** highest continuous SNR, `100%` DEQ convergence, $L_{\text{hold}} = \infty$, `0.000000` Dormant KL |
| **`B2` (All-Smooth)** | Smooth Supercritical Hopf ($\gamma > 0$) | Smooth Soft Sigmoid ($\sigma(\ell_t)$) | Same | Matches `B1` at `L=256`, **degrades at `L=1024–4096`** from $\chi_{\text{closed}}$ filler leakage + non-zero Dormant KL |
| **`B3` (All-Discontinuous)** | Discontinuous Subcritical / Quintic Bistable ($+\gamma_3 r^2 - \gamma_5 r^4$, hysteresis) | Discontinuous Hard-Snapped | Same | **Fails continuous training / AsymEP** (hysteresis jumps, dead gradient plateaus, non-unique fixed points) |
| **`B4` (Inverted Control)** | Discontinuous Subcritical / Bistable Core | Smooth Soft Sigmoid Gate | Same | Worst of both: unstable core jumps + long-range filler drift |

#### B. 4D State vs. Operator Normalization Ablation (`N1`–`N3`)

| Arm | 4D State $\mathbf{z}_i$ | 4D Transition $u_t$ | Predicted Outcome |
| --- | --- | --- | --- |
| **`N1` (Proposed)** | **Unnormalized** ($\mathbf{z}_i \in \mathbb{H}$, soft cubic saturation) | **Normalized** ($u_t \in SU(2)$ + scalar $\alpha_t \in (0, 1]$) | **Winner:** preserves amplitude salience + exact norm-preserving $SU(2)$ rotations |
| **`N2` (Lohe Sphere)** | Unit-normalized ($\|\mathbf{z}_i\|_2 = 1$) | Normalized ($u_t \in SU(2)$) | Drops `R²` and worsens KL (cannot represent `r = 0` OFF state, mirroring 2D `atan2` refutation) |
| **`N3` (Unnorm. Operator)** | Unnormalized | Unnormalized ($u_t \notin SU(2)$) | Violates Crouzeix cap / norm explosion or vanishing at `L = 4096` |

*Pass bar:* `B1` must beat `B2` at `L = 4096` on both `L_hold` and `Dormant KL` (`0.000000` vs. `> 0`) and beat `B3`/`B4` on SNR & DEQ convergence (`100%`); `N1` must strictly beat `N2` on reconstruction `R²`/KL and beat `N3` on `L = 4096` stability.

### Phase 5.2 — Lean 4 Extensions
Add `lean/ONNGeometry/NonAbelianAndCrouzeix.lean`:
* Prove negative-semidefiniteness of the $d$-dimensional cubic saturation Jacobian for arbitrary $d$.
* Prove associativity + norm preservation of unit-quaternion $SU(2)$ prefix scans.
* Prove numerical-radius contraction implies uniform $k$-step operator bound under Crouzeix's constant `2`.

### Phase 5.3 — Hard-Snapped Gating & Hybrid `StateCube3D` Integration
Full protocol, 4-arm gating ablation, and 4-arm neural-vs-symbolic-vs-hybrid shootout are specified in [`08-hard-gating-and-hybrid-3d-memory-plan.md`](./08-hard-gating-and-hybrid-3d-memory-plan.md).

### Phase 5.4 — Promotion Gate to Full-Model `Qwen3.5` Roadmap
Promote the winning `R-GDN` variant (`2D` vs. `3D` vs. `4D`) into **Rung A** of [`06-full-model-onn-roadmap-rungs-a-b-c.md`](./06-full-model-onn-roadmap-rungs-a-b-c.md) ONLY if it beats `Arm 0` (standard GDN) by `>= +20 pp` on $S_5$ / `mod-N` at `4×` length extrapolation without degrading `MQAR` by more than `2 pp`, and clears Phase 5.1b (`B1 > B2..B4`, `N1 > N2..N3`).
