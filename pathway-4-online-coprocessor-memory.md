# Pathway 4: Online Coprocessor & Resonant Episodic Memory

**Related Audit:** [00-critical-review-and-fixes.md](./00-critical-review-and-fixes.md) (Flaws **F1–F4, F7–F12, F14–F15**)  
**Prior-Art Integrations:** [02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md) (ZSD routing + `DormantTriggerGate` + Lemma A.1 deadband + Counterfactual IIA + 6 known-bad controls + honest scoping vs. `Egg Bus v2.1`), [03-oscillator-models-and-prior-evidence.md](./03-oscillator-models-and-prior-evidence.md) (5 attribution controls + `D-LinOSS` / Higher-Order / Inertial / Delay-Coupled ladder + injection/sparsity sweeps)  
**Lean 4 Proof Gates:** **Gates L1, L3, L4** — [OnlinePlasticity.lean](./lean/ONNGeometry/OnlinePlasticity.lean), [StuartLandauJacobian.lean](./lean/ONNGeometry/StuartLandauJacobian.lean), [AsymEP.lean](./lean/ONNGeometry/AsymEP.lean) ([Formal Verification Plan](./01-lean4-formal-verification-plan.md))  
**Source Note Scope:** Lines 521–541, 700–756, 852–1029, 1157–1250 of [ONN latent geometry.md](./ONN%20latent%20geometry.md)

---

## 1. Core Hypothesis

Can a fixed-size ($\mathcal{O}(1)$ VRAM) **Complex Stuart-Landau ONN** running alongside a frozen LLM with a **truncated sliding-window KV cache** (e.g., 512 tokens + 4 StreamingLLM attention sink tokens) act as a **fast-weight episodic memory coprocessor** via backprop-free online **AsymEP** plasticity — recovering long-range context recall beyond the KV window without running out of memory or modifying the LLM's frozen weights?

> [!WARNING]
> **Critical Scoping Distinction (`Qwen3-0.6B` vs. `Qwen3.5-0.8B` vs. `waffuruai/batter` Egg Bus v2.1):**
> - **`Qwen3-0.6B`** is a pure dense GQA Transformer with **zero** native recurrent memory. Truncating its KV cache to 512 tokens creates a stark, clean testbed where ANY recall past 512 tokens must come from the ONN coprocessor.
> - **`Qwen3.5-0.8B`** *already* has **18 layers of Gated DeltaNet** (4.72M recurrent fast-weight floats — 36× larger than an $N=256$ ONN!) and supports **262K native context** with only 6 Full-Attention layers. On `Qwen3.5-0.8B`, Pathway 4 must test either (a) recovering long-range recall when `Qwen3.5`'s **6 Full-Attention KV caches** are truncated to 512 tokens, or (b) outperforming linear DeltaNet on **non-decaying episodic retrieval / state-tracking** past DeltaNet's exponential decay horizon.
> - **vs. `waffuruai/batter` Certified 3D `Egg Bus v2.1` ([02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md)):** Do **not** compete against `Egg Bus v2.1`'s exact `CellLogMonoid` + `f64` paraboloid on structured `(Scope, Key, Time)` rollbacks (`100%` active accuracy already proven). Position Pathway 4 squarely at **`batter`'s open unstructured latent niche**: streaming long-document prose perplexity (PG-19 / GovReport), fuzzy/noisy semantic episodic recall, and modality-agnostic latent compression — while **borrowing** `batter`'s ZSD empty-room routing, `HookPoint::PreGate`, `DormantTriggerGate` + Lemma A.1 deadband, and Counterfactual IIA verification!

---

## 2. Pathway-Specific Flaws Identified & Exact Fixes

| Flaw | What the Source Note Did | Why It Breaks | Corrected Design |
|---|---|---|---|
| **F4a: Cross-Layer Injection Bug** | Trained `h_onn` to match **`h_late` (Layer $L-2$)**, then added `h_onn` into **`h_mid` (Layer $L/2$)** using one shared `(R, s, H_mean)` (L866, L977–988). | Injecting Layer 26 features into Layer 14 sends late activations through Layers 15–26 a second time, catastrophically degrading frozen downstream layers. | Tap, supervise, and inject at the **SAME layer $l$** (never mix `h_mid` and `h_late` in one bridge!). |
| **F4b: Forgetful Teacher Trap & Wrong Episodic Objective** | Supervised online AsymEP with truncated-KV Qwen's own `h_late(t)` on token $t$ (L530, L988–993). | Once a fact leaves the 512-token KV window, truncated Qwen has forgotten it — teaching the ONN to forget too! Furthermore, `h_mid(t) -> h_late(t)` learns layer-skipping, **not** associative recall of past facts. | **Two-stage corrected objective:** (1) **Stage 2 Offline Calibration:** Supervise against **Full-KV Teacher Qwen** at layer $l$ (`h_l^full` + final logit KL) to train a zero-initialized readout adapter/gate (`gate = 0` at init). (2) **Stage 3 Online Inference:** Use **self-supervised associative TTT/Titans writing** — mapping key view $k_t \to v_t$ (or $h_t^{(l)} \to h_{t+1}^{(l)}$) into fast weights $W_{\mathbb{R}}$ via normalized AsymEP! |
| **F4c: Untrained Frozen Consumer** | Hardcoded `gate = 0.1` inside `@torch.no_grad()` feeding into frozen Qwen layers (L921, L985). | Frozen layers $l+1 \dots L$ have never seen an additive ONN memory stream; static `gate = 0.1` injects uncalibrated noise immediately. | Initialize readout injection gate to **exactly `0.0`** (Zero-Init Residual / ControlNet style) and train ONLY the lightweight gate + readout projection during Stage 2 Full-KV vs. SW-512 distillation while keeping Qwen 100% frozen. |
| **F7b: Contractive Warm-Start Hysteresis Paradox** | Set $\rho$ below bifurcation (unique fixed point) while claiming initializing `z_t` from `z_{t-1}^*` gives working-memory hysteresis (L872, L1243). | In a contractive DEQ ($\alpha(J) < 0$), the converged equilibrium $s_t^*$ is **unique and completely independent of $s_{t-1}^*$** — zero hysteresis! | Explicitly couple previous state into drive: $x_{\text{drive}, t} = x_{\text{in}, t} + \gamma_{\text{mem}} \odot \phi(s_{t-1}^*)$ (Recurrent DEQ) for working memory, AND/OR use split-bank heterogeneous $\tilde{\mu}_i$ with a bounded slow sub-bank! |
| **F10: Online Spectral Blowup & Hallucination Loop** | Unnormalized `lr/beta_nudge = 0.02` rank-1 updates (L1009), fixed `surprise_thresh = 0.25`, updating during both prefill and decode, and crashing on `(B, T, D)` inputs. | Rank-1 update norm $\sim 0.3$ blows up spectral abscissa in ~3 surprise tokens; fixed cosine threshold misfires on anisotropic tokens; updating on generated hallucinations causes runaway feedback loops. | Normalize updates by $1 / (\|\phi(s^*)\|_2^2 + \epsilon)$ (RLS/delta-rule scaling), clamp $\alpha(W_{\mathbb{R}}) \le -0.10$ after updates, use **EMA z-scored surprise gating** ($\text{err} > \mu_{\text{err}} + k \sigma_{\text{err}}$), and write primarily during **context prefill** (read-only or $0.1\times$ LR during decode). |
| **F12: 500× Sequential Prefill Bottleneck** | Token-by-token Python loop running 10–14 DEQ steps per token (L885, L966). | 4,096-token prefill launches ~45,000 sequential `batch=1` matvecs — orders of magnitude slower than Qwen3-0.6B! | Use **chunkwise prefill** ($C = 32\text{–}64$ tokens solved in parallel as one batched GEMM with frozen $W_{\mathbb{R}}$ within the chunk, followed by one batched AsymEP update per chunk) + real `W_real` representation (2× fewer FLOPs). |
| **F3 & F15: Broken Bifurcation & Diagnostic Script** | $\mu = -0.05$ without $-\gamma_{\text{leak}} z$; 40-step ($T=6$) decay check retains $e^{-0.3}=0.74$ even with $W=0$; `attractor_diversity` counts diagonal and zero-norm noise (L1157–1232). | Misclassifies $\rho=0.70$ as subcritical and misreports slow decay as "persistent attractor memory". | Add $\gamma_{\text{leak}} = 1.0$; sweep true spectral abscissa $\alpha(W_{\mathbb{R}}) \in \{0.5, 0.85, 1.0, 1.15\}$; run zero-drive persistence to $T \ge 50$ ($e^{-50} \approx 0$); mask diagonal and dead states ($\|s\| < 0.05$) when measuring attractor diversity. |

---

## 3. Corrected Pathway 4 Architecture (Two Explicit Variants)

Because "episodic memory in a frozen LLM" requires BOTH a **working write rule** and a **calibrated read interface**, we separate the design cleanly:

### 3.1 Core Signal Flow at Layer $l$ (Single Layer Tap — Pre-RMSNorm)
At layer $l$ (e.g., Layer 14 in `Qwen3-0.6B`; Layer 11 or 12 in `Qwen3.5-0.8B`), with frozen Qwen KV cache truncated to **4 StreamingLLM sink tokens + 508 sliding-window tokens (= 512 total)**:
1. **Key / Value Views (TTT / Titans Associative Framing):**
   Lightweight linear projections $P_K, P_V \in \mathbb{R}^{D \times 2N}$ (and zero-initialized readout $P_{\text{out}} \in \mathbb{R}^{2N \times D}$, gate $g \in \mathbb{R}^D$ initialized to `0.0`) map standardized residual state $\tilde{h}_t^{(l)} = \operatorname{RMSNorm}_{\text{cal}}(h_t^{(l)})$ into:
   - Query/Key drive: $x_K(t) = P_K \tilde{h}_t^{(l)} \in \mathbb{R}^{2N}$
   - Value write target: $x_V(t) = P_V \tilde{h}_t^{(l)} \in \mathbb{R}^{2N}$ *(or next-token target $x_V(t) = P_V \tilde{h}_{t+1}^{(l)}$ during causal shift!)*
2. **Read Pass (Free Equilibrium — Chunkwise Parallel over $C$ Tokens + `batter` ZSD / Zero-Bypass Guard):**
   $$F\big(s_t^*;\, x_K(t) + \gamma_{\text{mem}} \odot \phi(s_{t-1}^*)\big) = 0 \quad \text{(Type-II Anderson, tol } 10^{-5}\text{)}$$
   - **Hard Off-Task Safety (`batter` `DormantTriggerGate` + Lemma A.1 Deadband):** Evaluate unit-sphere prefix gate $z_{\text{read}} = w_{\text{trig}}^\top u(x) + b$ against certified floating-point deadband $\eta(x) = 1.01(D+2)u(|b| + \sum_i |w_i x_i|)$. On short/in-window or off-task prompts (or unresolved deadband margins), **bypass ONN injection completely** for bit-exact `0.000000` drift and `0%` decode tax!
   - **ZSD Empty-Room Injection (Recommended Arm vs. Dense Residual Arm):** On active long-context prompts, inject $P_{\text{out}} s_t^*$ either (a) into the **same layer $l$** residual stream via zero-init gate $h_{\text{fused}, t}^{(l)} = h_t^{(l)} + \tanh(g) \odot (P_{\text{out}} s_t^*)$, or (b) strictly into **`wbatter scan`-verified ZSD head subspaces** (with `HookPoint::PreGate` on `Qwen3.5-0.8B`'s gated attention layers!) so Live heads experience `0.0` interference.
3. **Write Pass (Surprise-Gated Normalized Online AsymEP — Once Per Chunk $C$):**
   - Compute self-supervised associative prediction error on the chunk: $\mathcal{L}_{\text{assoc}} = \frac{1}{2C}\sum_{t \in \text{chunk}} \|s_t^* - x_V(t)\|_2^2$.
   - Update running EMA mean $\mu_{\text{err}}$ and std $\sigma_{\text{err}}$. Trigger AsymEP write only if $\mathcal{L}_{\text{assoc}} > \mu_{\text{err}} + \tau_z \sigma_{\text{err}}$ (e.g., $\tau_z = 0.5$ during prefill; $\tau_z = 2.0$ or disabled during decode).
   - Compute exact corrected AsymEP gradient $\nabla_{W_{\mathbb{R}}} \mathcal{L}_{\text{assoc}}$ ([00-critical-review-and-fixes.md §4](./00-critical-review-and-fixes.md)) and apply **RLS-normalized fast-weight update with homeostatic anchor $W_0$**:
     $$\Delta W_{\text{norm}} = -\frac{\eta_{\text{fast}}}{\frac{1}{C}\sum_t \|\phi(s_t^*)\|_2^2 + \epsilon} \nabla_{W_{\mathbb{R}}} \mathcal{L}_{\text{assoc}}, \qquad \Delta W_{\text{clipped}} = \operatorname{clip\_norm}(\Delta W_{\text{norm}}, \delta_{\max})$$
     $$W_{\mathbb{R}} \leftarrow (1 - \lambda_{\text{decay}}) W_{\mathbb{R}} + \lambda_{\text{decay}} W_0 + \Delta W_{\text{clipped}}$$
   - **Spectral Safeguard:** Every $K_{\text{check}}$ chunks, estimate $\lambda_{\max}\big(\frac{W_{\mathbb{R}} + W_{\mathbb{R}}^T}{2}\big)$ via 3 power iterations; softly damp $W_{\mathbb{R}}$ toward $W_0$ if approaching instability ($\alpha > -0.05$).

### 3.2 Two-Stage Training & Inference Lifecycle
- **Stage 2 (Offline Calibration — Qwen 100% Frozen):**
  Run **Full-KV Teacher Qwen** and **SW-512 Student Qwen + ONN** in parallel on 2K–4K token documents. Train ONLY the lightweight interface $(P_K, P_V, P_{\text{out}}, g, \gamma_{\text{mem}}, W_0)$ so that the student's **post-window ($t > 512$)** hidden state $h_t^{(l)}$ and final logits match the Full-KV teacher! *(For inner-loop fast weights $W_{\mathbb{R}}$ during Stage 2, run the exact online AsymEP rule across chunks so $(P_K, P_V, P_{\text{out}}, g)$ learn what keys/values to write and read!)*
- **Stage 3 (Live Inference — Zero Teacher, Zero Backprop):**
  Reset $W_{\mathbb{R}} \leftarrow W_0$ at session start. Stream arbitrarily long context ($10\text{K–}100\text{K+}$ tokens) at strictly $\mathcal{O}(1)$ VRAM using only the 512-token sliding KV cache + chunkwise online AsymEP fast weights!

---

## 4. Staged Validation Test Plan

### Phase 0: Dynamical Regimes & Associative Capacity Micro-Benchmarks (No LLM Yet)
Before attaching to Qwen, prove the oscillator physics actually works as an associative memory and measure its exact capacity against a linear DeltaNet baseline.

1. **Corrected Spectral Abscissa & Persistence Sweep (Fixing F3 & F15):**
   - Set $\gamma_{\text{leak}} = 1.0, \mu = -0.05$ ($\tilde{\mu} = -1.05$).
   - Sweep true spectral abscissa $\alpha(W_{\mathbb{R}}) \in \{0.60, 0.90, 1.02, 1.15, 1.30\}$ (plus split-bank heterogeneous $\mu_i$: 75% fast $\tilde{\mu}_i = -1.20$, 25% slow $\tilde{\mu}_i = -0.95$).
   - Run zero-drive relaxation to **$T = 60$ time units** (400 steps at `dt = 0.15`, where uncoupled decay is $e^{-60} \approx 10^{-26}$, eliminating the F15 false positive!).
   - Log: Anderson convergence steps, unconverged %, true retained amplitude at $T=60$, and **masked** attractor diversity (excluding diagonal and $\|s\| < 0.05$ dead states).
2. **Synthetic Associative Memory Capacity Benchmark (MQAR — Key-Value Recall):**
   - Stream $K_{\text{pairs}} \in \{16, 32, 64, 128, 256, 512\}$ random (and correlated, LLM-like anisotropic!) key-value pairs $(k_m, v_m) \in \mathbb{R}^{2N}$ into $N \in \{128, 256, 512\}$ oscillators using normalized online AsymEP, then query all past keys $k_m$ without revisiting them.
   - **Mandatory Baselines:**
     - **Linear DeltaNet / Fast-Weight Rule** of identical matrix size $2N \times 2N$ (exact 1-step delta update — **crucial baseline: does nonlinear Stuart-Landau AsymEP match or beat linear DeltaNet on noisy/corrupted queries or long-horizon non-decaying recall?**).
     - **Classic Hebbian / No-Decay** control (shows catastrophic interference).
   - Measure: Recall cosine similarity & top-1 retrieval accuracy vs. $K_{\text{pairs}}$, AND **pattern-completion accuracy** when query keys are corrupted with 20%–40% Gaussian noise (where nonlinear attractors have their strongest theoretical advantage over linear fast weights!).

---

### Phase 1: `Qwen/Qwen3-0.6B` Validation (`28 layers, D = 1024, 512-Token + 4-Sink Sliding Window`)

#### Required Baselines & Attribution Controls (`oscillator-research` Paper 1 + `batter-verify`)
Every Phase 1–2 benchmark must report:
1. **Upper Bound:** Frozen `Qwen3-0.6B` with **Full KV Cache** ($\mathcal{O}(T)$ VRAM).
2. **Lower Bound:** Frozen `Qwen3-0.6B` with **512-Token + 4-Sink Sliding Window KV Cache** (no coprocessor).
3. **Attribution Controls (`oscillator-research` Paper 1 §2.3.3):**
   - **Frozen-ONN Twin** (untrained fixed $W_{\mathbb{R}}$, online AsymEP off — isolates Stage 2 adapter gain).
   - **Uncoupled Control ($W_{\text{off-diag}} = 0$)** (both retrained AND zeroed-at-test — isolates coupling contribution).
   - **State-Matched Leaky-Integrator Bank + `D-LinOSS` ($\mathcal{O}(\log T)$ parallel scan!)** — isolates oscillation vs. leaky integration AND tests fast parallel linear oscillators against DEQ Stuart–Landau.
   - **Linear DeltaNet / TTT-Linear Fast-Weight Coprocessor** (param-matched, same Stage 2 calibration — isolates nonlinear attractor physics vs. linear fast weights).
4. **Pathway 4 (Standard & ZSD-Routed):** `Qwen3-0.6B` (SW-512) + **Stuart–Landau ONN Coprocessor** ($N \in \{256, 512\}$, dense vs. `80%` modular sparse + randomized sparse twin, ZSD + `DormantTriggerGate` vs. dense residual).
5. **Pathway 4 Escalation Ladder (`03-oscillator-models-and-prior-evidence.md` §4):**
   - **Split-Bank Heterogeneous $\mu_i$** (75% fast working + 25% slow episodic).
   - **Higher-Order Triadic / Bipartite Stuart–Landau** (if pairwise saturates on MQAR $K \ge 128$).
   - **Inertial 2nd-Order Stuart–Landau** (physical hysteresis across quiet spans) & **Multi-Lag Delay-Coupled** ($\tau \in \{0, 1, 2, 4, 8\}$).

#### Mandatory Juke-Grade Safety & Causality Checks (`batter-verify` Gates Adapted for Pathway 4)
- **Counterfactual Interchange Intervention Accuracy (IIA $\ge 50\%$):** Hold prompt tokens byte-for-byte identical while swapping ONLY the settled ONN state $s^*$ / fast-weight memory $W_{\mathbb{R}}$ from context $A$ into context $B$; verify the frozen LLM causally obeys the swapped episodic memory rather than shortcutting on local prompt cues!
- **6 Automated Known-Bad Fault Controls:** Assert the harness automatically rejects (1) detached zero-gradient gate, (2) choked `PostGate` hook on `Qwen3.5`, (3) `Sink-Dead` head routing, (4) corrupted/scrambled ONN state passing IIA, (5) `f32`-vs-`f64` drift / unconverged DEQ residual $> 10^{-3}$, and (6) Live-head off-task KL blowup (`> 0.001`).
- **Dormant Zero-Bypass Check:** Verify `0.000000` max absolute logit diff on in-window (`t < 512`) and off-task prompts whenever `DormantTriggerGate` is closed.

#### Experiment 1.1: Long-Document Language Modeling Perplexity (PG-19 / WikiText-103 / GovReport)
- Evaluate streaming perplexity at context positions $t \in [512, 1024]$, $[1024, 2048]$, $[2048, 4096]$, $[4096, 8192]$, and $[8192, 16384]$.
- Specifically measure **long-range token PPL** (tokens whose ground-truth repetition/antecedent occurred $> 512$ tokens earlier — where SW-512 is blind!).
- Verify **stability over 16K tokens:** log $\alpha(W_{\mathbb{R}})$, $\|W_{\mathbb{R}} - W_0\|_F$, surprise trigger rate (%), DEQ convergence rate (%), and confirm zero NaN / perplexity blowup!

#### Experiment 1.2: Semantic vs. Verbatim Episodic Recall (Testing Source Note L725–727 Honestly)
Run two separate probing suites at distances $d \in \{256, 768, 1536, 3072, 6144\}$ tokens (outside the 512-token window):
- **Suite A — Semantic / Thematic / Entity-Attribute Recall (Expected ONN Strength):**
  Document-level topic continuation, repeated character/entity-fact QA (e.g., BABILong QA1/QA2, synthetic multi-paragraph biography recall with semantic paraphrasing).
- **Suite B — Verbatim Arbitrary Needle / Passkey Recall (Expected Capacity Stress Test):**
  Random 6-digit passkey / UUID retrieval at $d = 1024, 2048, 4096$. *(Tests honestly whether $N=256\text{–}512$ can retrieve exact arbitrary strings or only semantic gist, as warned on L726.)*

#### Experiment 1.3: Systems & Throughput Profiling (`Qwen3-0.6B`)
- Measure peak GPU VRAM (MB) vs. context length $T \in \{512, 2048, 8192, 32768\}$ (verifying strictly $\mathcal{O}(1)$ VRAM for Pathway 4 vs. linear growth for Full KV).
- Measure **prefill throughput (tok/s)** for token-by-token (`C=1`) vs. chunkwise (`C=32, 64`) and **decode throughput (tok/s)** with `torch.compile` and real `W_real` vs. complex `(A, B)`.

---

### Phase 2: `Qwen/Qwen3.5-0.8B` Validation (`24 layers: 18 DeltaNet + 6 Gated Attn, D = 1024`)

Because `Qwen3.5-0.8B` already has 18 native Gated DeltaNet layers, run **two targeted experiments** that answer meaningful scientific questions rather than redundant ones:

#### Experiment 2.1: Truncating the 6 Full-Attention Layers to 512-Token Sliding Window
- Keep all 18 Gated DeltaNet layers intact, truncate ONLY the 6 Gated Full-Attention layers (`3, 7, 11, 15, 19, 23`) to 512-token + 4-sink sliding window, and attach the Pathway 4 Stuart-Landau ONN ($N=512$) at Layer 11 (post-Full-Attention) vs. Layer 12 (post-DeltaNet).
- Evaluate on PG-19 (4K–32K tokens) and BABILong / Passkey retrieval: does the ONN recover the recall gap caused by truncating the 6 full-attention KV caches?

#### Experiment 2.2: Non-Decaying Episodic & Algorithmic State Tracking Beyond Linear DeltaNet
- **Hypothesis:** Linear Gated DeltaNet decays exponentially ($\alpha_t < 1$) and struggles with nonlinear discrete state tracking (e.g., multi-entity parity, finite-state automaton / Dyck-2 tracking, long-gap entity binding with distractor noise).
- Evaluate `Qwen3.5-0.8B` (native full model) vs. `Qwen3.5-0.8B + Pathway 4 Split-Bank ONN` on:
  1. Long-horizon distractor-heavy entity state tracking (2K–16K tokens, where DeltaNet's decay $\alpha_t$ gradually washes out early entities while the slow supercritical/critical ONN sub-bank preserves pinned attractors).
  2. Noisy/paraphrased associative recall (testing whether Stuart-Landau attractor cleanup adds value on top of linear DeltaNet).

---

### Phase 3: Expansion Model Matrix (Only If Phases 1–2 Pass)

| Tier | Model Candidates | Purpose |
|---|---|---|
| **3A: Dense Scaling** | `Qwen3-1.7B` ($D=2048$), `Qwen3-4B` ($D=2560$) | Test whether a compact $N=512$ ($2N=1024 < D$) Stiefel coprocessor still recovers long-range PPL on stronger, wider dense Transformers. |
| **3B: Cross-Family Dense** | `Llama-3.2-1B`, `Llama-3.2-3B` | Confirm Stage 2 Full-KV vs. SW-512 distillation generalizes beyond Qwen. |
| **3C: Pure SSM / Hybrid Comparison** | `Qwen3.5-2B` / `Mamba-2-1.3B` | Test whether nonlinear attractor coprocessing consistently augments linear recurrent backbones at larger scale. |

---

## 5. Quantitative Go / No-Go Gates

| Gate | Metric | Pass Threshold (Proceed) | Caution / Pivot Trigger | Kill Trigger |
|---|---|---|---|---|
| **G4.0 (Synthetic MQAR)** | $N=512$ ONN recall at $K=128$ pairs & noisy-query cleanup vs. Linear DeltaNet | Clean recall $\ge 90\%$ at $K=128$ AND beats Linear DeltaNet on 30%-noise pattern completion by $\ge +5\%$ | Matches Linear DeltaNet cleanly but no noisy-query gain → reconsider if DEQ compute overhead is justified | Recall $< 60\%$ at $K=64$ OR unstable spectral blowup |
| **G4.1 (Qwen3 PPL)** | `Qwen3-0.6B` SW-512 long-range PPL recovery at $T=4096$ | Recovers $\ge 35\%$ of the `(SW-512 − Full-KV)` PPL gap on $t > 512$ tokens with zero divergence up to $16\text{K}$ | Recovers $15\text{–}35\%$ → try placing 2 lightweight ONN taps (Layer 10 + Layer 20) instead of 1 | Recovers $< 10\%$ of gap OR hurts in-window ($t < 512$) PPL by $> 0.2$ |
| **G4.2 (vs. Linear TTT)** | Pathway 4 ONN vs. param-matched Linear DeltaNet/TTT-Linear control on `Qwen3-0.6B` | Beats or matches Linear TTT on PPL AND wins on noisy/semantic episodic recall | Strictly loses to Linear TTT on BOTH PPL and recall at higher latency → **pivot to Linear Fast Weights + keep ONN only where multistable attractors win** | Loses by $> 0.5$ PPL AND $> 5\times$ slower decode |
| **G4.3 (Latency & VRAM)** | Chunkwise ($C=64$) prefill overhead & VRAM scaling to 32K | Prefill overhead $\le 2.0\times$ base SW-512; decode overhead $\le 1.5\times$; flat $\mathcal{O}(1)$ VRAM | Prefill $2\text{–}4\times$ → fuse Anderson solver in Triton kernel | $> 5\times$ slowdown even with `C=64` + `torch.compile` |
| **G4.4 (Qwen3.5 Value-Add)** | `Qwen3.5-0.8B` (SW-512 on 6 Full-Attn) or long-horizon distractor tracking | Recovers $\ge 30\%$ of 6-layer-SW gap OR improves $> 4\text{K}$ entity state tracking by $\ge +5\%$ over native Qwen3.5 | Marginal $< 2\%$ gain over native DeltaNet → Pathway 4 is best positioned for **pure dense Transformers** rather than DeltaNet hybrids | Degrades native Qwen3.5 performance |
| **G4.5 (Juke Causality & Safety)** | Counterfactual IIA, Dormant Zero-Bypass, Attribution Controls, & Known-Bad suite | IIA $\ge 50\%$, Dormant max logit diff $= 0.000000$, `6/6` known-bad controls rejected, AND beats Frozen-ONN Twin + Retrained Uncoupled ($W=0$) + Leaky-Integrator Bank | Beats Frozen/Uncoupled but ties `D-LinOSS` → swap fast track to $\mathcal{O}(\log T)$ `D-LinOSS` and keep coupled Stuart–Landau only for slow episodic cleanup | IIA $< 25\%$ (readout is decorative) OR fails to beat Frozen-ONN Twin / Leaky-Integrator Bank |
