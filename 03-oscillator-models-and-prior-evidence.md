# Oscillator Physics Models & Evidence Audit Synthesis (`ekryski/oscillator-research`)

**Repository:** `ekryski/onn-latent-distillation`  
**Prior Research Audited:**
- Paper 1 (Evidence Audit Survey): `ekryski/oscillator-research` — `papers/01-evidence-audit/from-synchronization-physics-to-trained-dynamics.md`
- Paper 2 (Controlled Ablation Study): `ekryski/oscillator-research` — `papers/02-untrained-reservoirs/spoken-digit-recognition-without-training.md`

---

## 1. What Your Two Papers **Support** in Our Current Plan

| Finding from `oscillator-research` | Exact Evidence | How It Validates Our Plan |
|---|---|---|
| **1. Free Amplitude (Stuart–Landau) Is the #1 Oscillator Design Factor** | Paper 2 (§4.3, §4.5, App. D.2): Across 312 controlled configs, **Stuart–Landau beats Kuramoto by +2.1 to +3.8 pts** (and beats raw spectrogram input in noise by +1.1 to +2.3 pts), holding accuracy up to **8× input gain** (losing only 1.1–2.5 pts under exact-drive rotation vs. 15–19 pts for phase-only models). Fixing `|z| = 1` collapses Stuart–Landau right back to Kuramoto (within 0.1–0.3 pts). Reading **amplitude `|z|` alone** retains the entire lead—acting as a near-instantaneous **local coherence meter** in noisy channels! | Directly validates our **Pathway 1 Fix F16** (rejecting unit-circle `atan2` retraction and keeping full Cartesian amplitude + phase) and confirms Stuart–Landau is the right primary baseline over phase-only Kuramoto/Winfree. |
| **2. Dissipation + Stability Proofs Decide Trainable Horizon** | Paper 1 (§2.3.2 Fig. 12, §3.1.4): Every nonlinear oscillator system *without* a proved energy/gradient bound caps at **≤ 25 steps** (`Un-0`, `WONN`, `AKOrN`, `KomplexNet`). Systems reaching 5K–50K steps (`coRNN`, `LinOSS-IM`, `D-LinOSS`) explicitly rely on **dissipation / incremental stability** (`LinOSS-IM` dissipative beats `LinOSS-IMEX` conservative `95.0%` vs `80.0%` on EigenWorms; `UnICORNN` is the lone symplectic exception). | Directly validates our **Fix F3** (explicit unit leak $\gamma_{\text{leak}} = 1.0$) and our **Lean 4 stability gates** ([01-lean4-formal-verification-plan.md](./01-lean4-formal-verification-plan.md), Modules 2 & 6). |
| **3. Training Natural Frequencies $\omega_i$ Is a Known Landscape Hazard** | Paper 1 (§3.1.2, §3.1.4): Sinusoidal/frequency loss surfaces are severely non-convex (`Ahmadi 2026`: ~50% of randomly initialized Kuramoto frequency runs fail via multistability, rescued only by Laplacian eigenvector seeding; `Yu et al. 2025` / `Lostanlen et al. 2023`: gradient training barely moves frequency inits). Paper 2 (§4.4): random vs. identical vs. tonotopic frequencies move accuracy by `< 1 pt`. | Directly validates our **Fix F8** (do not scatter $\omega_i \in [-1, 1]$ and expect AsymEP to fix it; set $\omega_i = 0$ for Pathway 3, or use designed/frozen log-spaced bands or Laplacian-seeded $\omega_i$, and ablate frozen vs. trained $\omega_i$). |
| **4. Input Format & Injection Mechanism Dominate Network Details** | Paper 2 (§4.6): Switching from spectrogram to quadrature input collapsed accuracy by **55–66 pts** (near chance). Paper 1 (§2.3.1, §3.2 #5): Surveyed systems silently pick among **4 incompatible injection forms** (additive drive, phase-coupled forcing, frequency modulation, input-gated coupling) with zero controlled head-to-head ablations. | Explains why our Pathway 1 residual-stream preprocessing (outlier clipping, pre-RMSNorm vs. post-RMSNorm, centering) is critical—and exposes a **major missing ablation** we must add (see §2.4 below). |

---

## 2. What Your Two Papers **Challenge / Refute** in Our Plan (Mandatory Upgrades!)

### Challenge 1: The "Oscillation vs. Leaky Integration" Attribution Trap (Paper 1 §2.3.3 & §3.1.1; Paper 2 Findings 1–2)
- Paper 2 proved that on temporal order, a plain **state-matched leaky-integrator bank** hit **98.7%–99.9%** — beating Kuramoto by **+2.2 to +7.5 pts**. Most "oscillator memory" was plain **leaky integration**, not synchronization!
- Paper 1's controls audit showed only **16/65** applicable attribution controls have been reported across 18 published systems, and *every time missing controls were run, they changed conclusions* (e.g., `KomplexNet`'s fixed-Gaussian twin came within `< 1 pt` of its trained kernel in-distribution; `coRNN`/`UnICORNN` lost to a matched-budget LSTM on chaotic Lorenz-96).
- **Mandatory Addition to Pathways 2 & 4 — Paper 1's 5 Attribution Controls:**
  1. **Frozen-ONN Twin:** Freeze $W_{\mathbb{R}}, \mu, \omega$ at random/analytical init; train ONLY the interface projections/readout (`P_in, P_out, gate`).
  2. **Readout-Only / Decoder-Only Control:** Remove the ONN dynamics completely (`P_out(P_in(h_l))` or param-matched MLP/LoRA).
  3. **Single-Term Coupling Ablation ($W_{\text{off-diag}} = 0$) — BOTH Retrained AND Zeroed-at-Test:** Retrained measures what coupling actually contributes; zeroed-at-test separates genuine reliance from readout mismatch (fixing the exact ambiguity Paper 1 caught in `AKOrN` Fig. 8!).
  4. **Randomized-Structure Twin:** Whenever we test structured/modular/Schur/toroidal sparsity, compare against a random sparse mask at the exact same nonzero parameter count.
  5. **State- & Parameter-Matched Baselines:** Always run a **Leaky-Integrator Bank** ($x_t = (1-a)x_{t-1} + a\tanh(g u_t)$), **Echo State Network (ESN)**, and **Linear TTT / DeltaNet** alongside the ONN!

### Challenge 2: Dense All-to-All Coupling Collapses to Global Lock; Modular Sparsity May Win (Paper 1 §2.3.1, §3.1.3–3.1.4)
- Our current `RealWidelyLinearStuartLandau` uses a 100% dense $2N \times 2N$ matrix $W_{\mathbb{R}}$.
- Paper 1 notes `Un-0`'s sparsity finding (static masks removing **50%–98.4%** of couplings maintain or *improve* generative diversity/recall and tolerate higher learning rates by preventing catastrophic global synchronization lock) plus theoretical backing for **modular fabrics** natively generating **chimera states** and **metastable multi-timescale hierarchies**.
- **Mandatory Addition to Pathways 2 & 4:** Run a controlled **Sparsity & Modularity Sweep** (dense `0%`, `50%`, `80%`, `95%` block-modular vs. randomized sparse twins at matched nonzero budget).

### Challenge 3: Pairwise Coupling vs. Higher-Order (3-Body) Interactions (Paper 1 §3.1.5, §3.2 #3, App. B)
- Paper 1 highlights that ML oscillator papers remain stuck in the **1967–1992 pairwise window**, while modern physics (Tanaka & Aoyagi 2011; Ashwin & Rodrigues 2016; Skardal & Arenas 2019) proves that **higher-order (triadic / non-pairwise) coupling is what produces exponentially many coexisting cluster attractors for associative memory** (and emerges generically in Hopf phase reduction beyond leading order!).
- **Direct Bridge to Our Project:** SwiGLU's `W_down(SiLU(W_gate x) ⊙ (W_up x))` IS a **3-body multiplicative interaction**, and Modern Hopfield / Dense Associative Memory achieves exponential capacity precisely via super-quadratic / bipartite interactions! Adding a **low-rank triadic coupling** or **bipartite visible–hidden Stuart–Landau** directly closes Paper 1's #1 physics gap while solving our **Flaws F5 & F14**!

### Challenge 4: Input-Injection Form Is Currently Untested (Paper 1 §2.3.1, §3.2 #5)
- Classical entrainment theory (Adler 1946; Pikovsky et al. 2001) proves **additive drive** (`+ κ x_drive`), **phase-coupled / exact-rotation forcing** (`z ← z * exp(i dt d)` or AKOrN projected conditioning), **frequency modulation** (`ω_i(x)` as in WONN), and **input-gated coupling** (`K(x)` as in KomplexNet) are physically non-interchangeable.
- **Mandatory Addition to Pathways 2 & 4:** Run a controlled **4-Way Injection-Form Ablation** on `Qwen3-0.6B` Layer 14 holding the ONN bank and readout identical!

### Challenge 5: Lattice Gluing Barely Matters (`< 0.65 pts`), While Exact-Split Integrators Matter at High Gain (Paper 2 §4.4–4.5, App. E)
- Paper 2 tested **8 lattice geometries** (torus, cylinder, sheet, helix, cube, sphere, coil, cochlea) and proved boundary gluing changes accuracy by `< 0.65 pts`. **Action:** Stop over-investing in toroidal grid gluing from the original note; focus instead on **sparse/modular vs. dense connectivity**.
- Paper 2 §4.5 & App. E also caught a real **discretization artifact**: semi-implicit Euler distorted strong input drives by 7–24% (`2 arcsin(h/2)` instead of `h`), fixed by an **exact operator split** (exact Cardano cubic root for $\dot{r} = \alpha r - \beta r^3$ + exact rotation $e^{i\Delta t \omega}$). **Action:** Add an **Exact Operator-Split Cardano Integrator** arm in Pathways 2 & 4 (especially for supercritical/multistable regimes where Anderson DEQ struggles!).

### Challenge 6: Scaling Law Caution (Paper 1 §2.3.4, App. F #9)
- `Un-0`'s own authors observed coupled oscillator quality scaling *more slowly* than conventional models as parameter count grows.
- **Mandatory Addition:** Plot **iso-parameter and iso-state scaling curves** ($N \in \{64, 128, 256, 512, 1024\}$ vs. matched Linear TTT/DeltaNet & MLP/GRU controls) on `Qwen3-0.6B` before scaling to `1.7B–4B+`.

---

## 3. Alternative Oscillator Physics Models to Include in Experimentation

Drawing from Paper 1's Appendix B, Paper 2's results, and `batter`'s `Egg-Timer V13`, here are the **6 oscillator physics models** worth benchmarking — ranked by theoretical fit to LLM latent geometry — plus **3 models to explicitly skip**.

### Recommended 6-Model Experimental Matrix

| # | Physics Model | Canonical Equation | What It Unlocks Over Standard Stuart–Landau | Best Pathways | GPU Parallelizability | Lean 4 Tractability |
|---|---|---|---|---|---|---|
| **1** | **Widely-Linear Stuart–Landau** *(Anchor Baseline)* | $\dot{s} = F_{\text{int}}(s; \tilde{\mu}, \omega, \beta) + W_{\mathbb{R}} \phi(s) + \kappa x$ | Free amplitude acts as local coherence meter (Paper 2); amplitude death ($r_i \to 0$); exact $2\times$-faster real `W_real` isomorphism | **P1–P4** | Chunk-parallel DEQ / Exact Cardano split | **High** (Modules 1–3, 6) |
| **2** | **`D-LinOSS` (Damped Linear Oscillatory SSM)** *(Boyer et al. 2025; Rusch & Rus 2025)* | $\ddot{y} + \gamma \dot{y} + \omega^2 y = B u$ (diagonal / block-diagonal 2nd-order linear oscillators, eigenvalues inside unit disk) | **Only** oscillator family in Paper 1 beating Mamba on extreme-length sequences (`95.0%` vs `70.9%` at 18K steps); **$\mathcal{O}(\log T)$ parallel prefix scan** eliminates sequential prefill bottleneck! | **P2, P4** *(Fast-memory track & primary linear-oscillator control)* | **Exact $\mathcal{O}(\log T)$ parallel scan** (same speed class as Mamba/DeltaNet!) | **High** (Unit-disk eigenvalue stability proof) |
| **3** | **Higher-Order / Triadic / Bipartite Stuart–Landau** *(Tanaka–Aoyagi 2011; Skardal–Arenas 2019; Krotov–Hopfield 2021)* | Pairwise + low-rank 3-body term $\sum_k C_{ik} (U_k^\top \phi(s))(V_k^\top \phi(s))$ **or** Bipartite visible–hidden ($N_{\text{vis}}=D/2, N_{\text{hid}}=D_{\text{ffn}}/2$) | Breaks $\mathcal{O}(N)$ pairwise capacity ceiling (exponentially many cluster attractors); matches **SwiGLU's 3-body multiplicative gating** exactly! | **P3, P4** *(SwiGLU conversion + high-capacity MQAR)* | Fast GEMM (low-rank $r \ll D$ or bipartite) | **High** (Already in Module 5 for Bipartite SwiGLU!) |
| **4** | **Inertial / 2nd-Order Stuart–Landau & Coupled `coRNN`** *(Ermentrout 1991; Rusch & Mishra 2021a)* | $m \ddot{s} + \gamma \dot{s} = F_{\text{SL}}(s) + W_{\mathbb{R}}\phi(s) + \kappa x$ (or `coRNN`: $\ddot{y} = \sigma(Wy + \mathcal{W}\dot{y} + Vu) - \gamma y - \varepsilon \dot{y}$) | **Genuine physical hysteresis** (explosive/first-order locking holds episodic state after drive disappears — resolves Contractive Hysteresis Paradox **F7b** physically!); `coRNN` has proved energy/gradient bounds to 5K steps | **P2, P4** *(Slow episodic sub-bank)* | Unrolled symplectic / IMEX steps | **Medium–High** (Energy Lyapunov functional) |
| **5** | **Delay-Coupled / Frustrated Stuart–Landau** *(Sakaguchi–Kuramoto 1986; Schuster–Wagner 1989; FSN, Nunley 2026b)* | $\dot{s}(t) = F_{\text{int}}(s(t)) + \sum_{\tau \in \mathcal{T}} W_\tau \phi(s(t-\tau)) + \kappa x(t)$ ($\mathcal{T} = \{0, 1, 2, 4, 8\}$ token lags) | Explicit multi-lag delay creates **coexisting in-phase/anti-phase temporal memory branches** (Schuster–Wagner) and directly bridges `Qwen3.5`'s causal `conv1d` + multi-horizon recurrence | **P2, P4** *(Especially `Qwen3.5-0.8B` DeltaNet blocks)* | Parallelizable within chunks using lag buffer | **Medium** (Lyapunov–Krasovskii sufficient bound) |
| **6** | **Generalized Winfree / State-Gated Oscillators** *(Winfree 1967; WONN, Dai & Song 2026)* | $\dot{s}_i = F_{\text{int}}(s_i) + S_\theta(s_i, x_i) \odot (W_{\mathbb{R}} P_\theta(s))_i$ | Separates **sensitivity** $S$ (when oscillator listens — like Attention Q/gate) from **influence** $P$ (what oscillator emits — like Attention K/V); strong reasoning in `WONN` (Sudoku/Maze) | **P2, P3** *(Reasoning / attention-like layer distillation)* | Chunk-parallel GEMM | **Medium** (Bounded-gate Jacobian) |

*(Plus `batter`'s **Egg-Timer V13** complex affine oscillator as a specialized 156-byte exact modular/counting sidecar when periodic state tracking is needed!)*

### 3 Physics Models Explicitly **Deferred / Skipped** for LLM Latent Geometry
1. **Swarmalators (O'Keeffe & Bettstetter 2019):** Couple phase to 2D/3D spatial position; great for robotics/vision, unnatural for non-spatial LLM residual vectors.
2. **Biophysical Conductance Spiking (Hodgkin–Huxley / Morris–Lecar):** Stiff 4D nonlinear ODEs with tiny `dt` and heavy GPU overhead, offering no known expressivity win over Stuart–Landau or `D-LinOSS` on dense LLM vectors.
3. **Topological Simplicial / Dirac Complexes (Millán et al. 2020; Calmon et al. 2022):** Require explicit node/edge/triangle graph topology; use low-rank **triadic / bipartite** higher-order coupling (#3 above) instead on dense LLM vectors.

---

## 4. Recommended Model-Selection Ladder (Avoiding Combinatorial Explosion)

Do **not** run all 6 physics models across every Pathway simultaneously. Use a disciplined 3-step ladder on `Qwen3-0.6B` first:
1. **Step A (Controls & Anchor — Pathway 2 & 4 Phase 0–1):** Run **Widely-Linear Stuart–Landau** against Paper 1's **5 Attribution Controls** (Frozen Twin, Decoder-Only, Uncoupled $W=0$ retrained & zeroed, Randomized Sparse Twin, and **State-Matched Leaky-Integrator Bank + `D-LinOSS` + Linear TTT**).
   - *Decision rule:* If uncoupled **`D-LinOSS`** ($\mathcal{O}(\log T)$ parallel scan!) matches or beats coupled Stuart–Landau on long-context PPL, use `D-LinOSS` for the fast working-memory track and reserve nonlinear coupled oscillators strictly for associative pattern completion / slow episodic attractors!
2. **Step B (Capacity & Hysteresis Upgrade — Only Where Pairwise Stuart–Landau Hits a Wall):**
   - If pairwise Stuart–Landau hits capacity saturation on Layer 14 SwiGLU (Pathway 3) or MQAR $K \ge 128$ (Pathway 4) → escalate to **Model #3 (Higher-Order Triadic / Bipartite Stuart–Landau)**.
   - If contractive Stuart–Landau forgets too fast across quiet distractor spans (Pathway 4) → escalate to **Model #4 (Inertial 2nd-Order Stuart–Landau)** and **Model #5 (Multi-Lag Delay-Coupled Stuart–Landau)**.
3. **Step C (Injection & Topology Sweep on the Winning Physics Model):**
   - Run the **4-Way Injection-Form Ablation** (additive vs. exact-rotation/phase-coupled vs. frequency-modulated vs. input-gated) and **Sparsity/Modularity Sweep** (`0%, 50%, 80%, 95%` modular vs. random twin) on the winning model before porting to `Qwen3.5-0.8B`.
