# Comparison & Synthesis: `waffuruai/batter` vs. ONN Latent Geometry (Pathway 4)

**Repository:** `ekryski/onn-latent-distillation`  
**Sources Inspected:** `waffuruai/batter` — `README.md`, `docs/egg_bus_v2_contract.md`, `docs/batter_math_and_theory.md`  
**Related Docs:** [pathway-3-analytical-weight-conversion.md](./pathway-3-analytical-weight-conversion.md), [pathway-4-online-coprocessor-memory.md](./pathway-4-online-coprocessor-memory.md)

---

## 1. Executive Answer: Is `batter` a "Much More Simplistic" Version of Pathway 4?

**No overall — only one narrow component (`Egg-Timer V13`) is simpler than Pathway 4's ONN, while `batter`'s memory and verification architecture (`Egg Bus v2.1` + ZSD + `batter-verify`) is substantially *more* engineered and mathematically certified, making a fundamentally different architectural bet.**

`waffuruai/batter` comprises **three distinct subsystems**:

1. **Core `wbatter graft` (ZSD PreGate LoRA + `DormantTriggerGate`, `butter.syrup.v2`):**
   - *Not Pathway 4.* Static, offline-trained, hot-swappable skill cartridges routed strictly into orthogonal **Zero-Sink-Dead (ZSD)** heads with `HookPoint::PreGate` (bypassing frozen sigmoid-gate choke on `Qwen3.5`, reclaiming $3.5\times\text{–}23.8\times$ gradient bandwidth) and bit-exact `0.000000` off-task drift via `DormantTriggerGate`.
2. **`Egg-Timer V13` (`wh-batter-kernels/src/egg_timer.rs`):**
   - **Yes, much simpler than Pathway 4's coupled Stuart–Landau ONN.** A 156-byte, **uncoupled** linear complex affine oscillator:
     $$z_{t,k} = (1 - r_t)\, e^{i s_t \omega_{t,k}}\, z_{t-1,k} + r_t (1 + 0i), \qquad s_t, r_t \in \{0, 1\}$$
     evaluated in $\mathcal{O}(\log T)$ parallel prefill via Hillis–Steele prefix scan (`f32` vs. `f64` parity $\le 1.5 \times 10^{-5}$ over $T = 2000$). Purpose-built for exact periodic/modular counting, with no inter-oscillator coupling $W_{ij}$, no Hopf nonlinearity, and no online weight plasticity.
3. **Certified 3D `Egg Bus v2.1` (`butter.egg_bus.v2`, "3D Living State Cube"):**
   - **Direct counterpart to Pathway 4** for long-context episodic memory on a frozen base model, built on a **neuro-symbolic external state cube + text/KV slice injection + ZSD reader LoRAs** rather than Pathway 4's **implicit continuous fast-weight dynamical attractors + latent residual vector injection**.

---

## 2. Side-by-Side Architectural Comparison

| Dimension | `batter` (`Egg Bus v2.1` + `Egg-Timer V13`) | Pathway 4 (Stuart–Landau ONN + AsymEP) |
|---|---|---|
| **Core Paradigm** | **Neuro-symbolic external memory:** explicit 3D `(Scope/Entity, Key/Topic, Time/Version)` cube + Quarantine Plane + 512 dense `h_22` prose slots (`d_bus=128`) | **Pure neural dynamical memory:** coupled nonlinear Hopf oscillators $s_t \in \mathbb{R}^{2N}$ + fast-weight coupling matrix $W_{\mathbb{R}} \in \mathbb{R}^{2N \times 2N}$ |
| **Online Inference Updates** | **Zero weight mutation at inference.** Associative `CellLogMonoid` (`SET`, `UPDATE`, `DELTA`, `REVERT`, `RETRACT`, `QUARANTINED`) + `f64` discrete paraboloid separation; bit-identical SHA-256 across `Chunk-64/256/Full-Doc` | **Online synaptic plasticity at inference.** Backprop-free centered AsymEP mutates coupling weights $W_{\mathbb{R}}$ per chunk |
| **Offline Training** | Exact reverse-mode backprop (AdamW + InfoNCE + full-vocab Online Functional KL + exact GDN BPTT) on frozen BF16 / 4-bit MLX / FP8 base | Stage 2 offline calibration of interface projections/gate (Full-KV vs. SW-512) + AsymEP/IFT inner loop |
| **Oscillator Complexity** | Uncoupled 1D complex affine rotation (`Egg-Timer V13`, 156 B, exact $\mathcal{O}(\log T)$ parallel scan) | Coupled nonlinear $2N \times 2N$ Stuart–Landau DEQ requiring iterative Type-II Anderson solves per chunk |
| **LLM Readout Mechanism** | `L22` `SimplexMlpRouter` selects a 3D slice → **formatted as text, tokenized, and incrementally prefilled into active KV stream** before `<\|turn\|>model\n` + **13 upper ZSD Reader LoRAs** (`L23/29/35/41`) | **Continuous latent vector addition** directly into residual stream at layer $l$ (`h_l + tanh(g) * P_out(s*)`), zero tokenization or KV prefill |
| **Off-Task Safety** | **Bit-exact `0.000000` logit diff & `0%` decode latency tax** via `DormantTriggerGate` + Lemma A.1 certified `f32` margin deadband (`fail-closed -> DORMANT`) | Continuous soft gate; non-zero drift unless gated by a hard trigger |
| **Exact Logic & Verbatim Recall** | Exact `f64` paraboloid key separation (zero collision), exact `DELTA` arithmetic, `REVERT`/`RETRACT` rollbacks, Quarantine Plane for negations/hypotheticals/code blocks | Approximate continuous attractors (~50–150 associations for $N=256$); cannot do exact symbolic `REVERT`, arithmetic, or arbitrary UUID lookup |
| **Verification & Maturity** | 100% pure-Rust Metal/CUDA engine; proven on `Nemotron-3.5-Bolt-E4B` (`98.5%` on `egg_bus_3d_hard_72` vs. `67.2%` Stock, `56/56 = 100%` active 3D items up to 26K tok, `95.2%` causal IIA, 7-gate Juke receipts + Crouzeix bound) | Exploratory research blueprint; Phase 0–1 on `Qwen3-0.6B` not yet executed |

---

## 3. Pros & Cons Analysis

### `batter` (`Egg Bus v2.1` + ZSD + `Egg-Timer V13`)

**Pros:**
- **Exactness where continuous fast weights break down:** Handles multi-entity key collisions, numeric `DELTA` updates, `REVERT`/`RETRACT` rollbacks, and quarantine of counterfactuals/negations (`100%` active-item accuracy on `egg_bus_3d_hard_72` up to 26K tokens). No fixed-size $N=512$ attractor network will reliably match that on structured state tracking.
- **Bit-exact `0-HURT` off-task safety & chunk invariance:** Hard dormant zero-bypass (`0.000000` max logit diff, `0%` dormant decode tax), Lemma A.1 summation-order-independent `f32` deadband, and associative monoid chunk-boundary SHA-256 invariance (`24/24`).
- **Low runtime overhead:** $\mathcal{O}(1)$ monoid updates and $\mathcal{O}(\log T)$ parallel `Egg-Timer` scan vs. 10–20 iterative Anderson matvecs per chunk.
- **Gold-standard mechanistic verification (`batter-verify`):** Enforces Step-10 live gradient guards, deterministic linear transmission conservation ($R^2 \ge 0.999$), counterfactual Interchange Intervention Accuracy (`91.7%–100%` IIA), `f32`-vs-`f64` parity, `wbutter` serve parity, and 6–8 automated known-bad fault-injection controls.

**Cons:**
- **Brittle symbolic/linguistic parsing assumptions:** Structured state relies on line-buffered text extraction, entity alias keywords (`"renamed to"`, `"formerly"`), canonical key hashing, and English-centric quarantine heuristics (`"if we"`, `"would fail"`, fenced code). Degrades on messy unstructured narrative, non-English prose, implicit semantics, or non-text modalities.
- **Text round-trip & mid-stack KV prefill bottleneck:** Serializing retrieved memory back into text tokens only handles discrete verbalizable facts; it does not directly improve continuous token-by-token language-modeling perplexity on unstructured prose (e.g., PG-19) or transmit non-verbalizable latent concepts.
- **Simplistic unstructured fallback:** Key-free unstructured prose falls back to a flat 512-slot cosine-threshold (`0.78`) top-$k$ (`k=3`) vector bank (`semantic_prose`), lacking associative pattern completion, denoising, or compositional attractor compression.
- **Offline backprop dependency:** Cannot adapt neural weights online during inference without backprop (only mutates external cube memory).

### Pathway 4 (Stuart–Landau ONN + Online AsymEP)

**Pros:**
- **100% end-to-end latent & modality-agnostic:** Zero text parsers, zero schema/regex heuristics, zero re-tokenization; naturally fits unstructured prose, continuous semantic trajectories, and multimodal latent spaces.
- **True online synaptic plasticity (zero backprop):** Fast weights $W_{\mathbb{R}}$ adapt in-place on arbitrary streams and map naturally to future analog/photonic/neuromorphic hardware.
- **Associative compression & noisy pattern completion:** Continuous attractors compress redundant themes into strictly $\mathcal{O}(1)$ state and can denoise/complete fuzzy cues.

**Cons:**
- **Sharp interference & capacity ceiling:** Pairwise $N=256\text{–}512$ oscillators suffer interference past ~50–150 orthogonal associations and cannot perform exact `REVERT`/arithmetic or verbatim key retrieval.
- **Unproven causal readability & DEQ compute cost:** Continuous residual injection into a frozen LLM is much harder to make causally obedient than text/KV injection, and iterative Anderson DEQ + centered AsymEP is far heavier per chunk than monoid updates.

---

## 4. High-Leverage Cross-Pollination Plan (Folded Into Pathways 1–4)

Rather than competing with `batter` on structured `(Scope, Key, Time)` state tracking—where `Egg Bus v2.1`'s monoid + `f64` paraboloid already dominates—we cross-pollinate both systems:

1. **Adopt from `batter` into Pathways 1, 3, and 4:**
   - **Universal Head Anatomy (`wbatter scan`):** Use `batter`'s zero-parameter coherence threshold $\tau_{\text{death}}(d) = 0.96025 / \sqrt{d}$ (`0.0300078` at $d=1024$ for both `Qwen3-0.6B` and `Qwen3.5-0.8B`!) and `Live` / `Sink-Dead` / `ZSD` species taxonomy (alongside our Copy-Suppression / Negative Head protection check) in [Pathway 3](./pathway-3-analytical-weight-conversion.md).
   - **`HookPoint::PreGate` Bypass for `Qwen3.5-0.8B`:** Hook any `o_proj`/attention-side ONN injection **pre-gate** on `Qwen3.5-0.8B`'s 6 gated full-attention layers to avoid the $3.5\times\text{–}23.8\times$ frozen sigmoid gate choke.
   - **ZSD Empty-Room Routing + `DormantTriggerGate` + Lemma A.1 Deadband:** Route Pathway 4's ONN readout strictly into **ZSD heads** behind a unit-sphere prefix `DormantTriggerGate` with Lemma A.1 fail-closed deadband, giving Pathway 4 **bit-exact `0.000000` off-task drift** and `0%` dormant latency tax!
   - **Juke-Grade Verification Gates:** Add **Counterfactual IIA** (mutating only the ONN equilibrium state $s^*$ while holding prompt tokens identical to verify causal obedience, $\ge 50\%$ IIA), **Transmission Conservation Unit-Probe** ($R^2 \ge 0.999$), **Step-10 live tensor health**, and **known-bad fault controls** to Pathways 1–4.
   - **RoPE-Free Subspace Diagnostic (Family 325):** On models with partial RoPE (such as `Qwen3.5-0.8B`'s full-attention layers!), measure whether ONN memory alignment concentrates preferentially in the unrotated RoPE-free dimensions.

2. **Target Pathway 4 at `batter`'s True Open Niche:**
   - Do **not** pit Pathway 4 against `Egg Bus v2.1` on structured key-value rollbacks. Target Pathway 4 specifically at **unstructured long-range prose perplexity (PG-19 / GovReport), fuzzy/noisy semantic episodic recall, and continuous latent state compression**—the exact regime where `Egg Bus v2.1` currently falls back to its flat 512-slot `semantic_prose` cosine bank.

---

## 5. Addendum (2026-12-04): `Egg Bus v2.1` / `v3`, `batter` Retrospective & Direct Upgrades Folded Into Our Ablations

Auditing the Dec 4 releases of `waffuruai/egg` (`waffuru-egg-paper.md` v2.1, `docs/proofs/`, `docs/research/02-oscillator-and-dead-heads/`, `docs/research/03-egg-timer-v1-to-3d-v2/`, `crates/wegg-core/src/math.rs`, issue `#9`) and `waffuruai/batter` (`docs/batter_retrospective.md`, `crates/batter-verify/src/known_bad.rs`, issues `#17`, `#19`–`#24`) surfaced seven concrete mathematical/engineering upgrades and a list of already-refuted dead ends.

### 5.1 `Egg Bus v3` Unstructured Episodic Benchmark & Strategic Reframing

In `waffuruai/egg#9` (`wegg-core v0.2.0`), Tom extended `3D Egg Bus v2.1` into **unstructured multi-session episodic memory** on **`Nemotron-3.5-Bolt-E4B` (`BF16`)** (NVIDIA GB10):
- **`LongMemEval-S` (`n=35` stratified):** `74.3%` (`1.63 s/query`, `59×` faster) vs. Stock `37.1%` (`96.1 s/query`) and fair Hybrid Okapi BM25 + `bge-small-en-v1.5` RAG `62.9%` (`4.81 s/query`).
- **`RULER 32K–64K` (`n=18`):** `98.1%` (`100% @ 32K`, `96.3% @ 64K`) vs. Stock `39.8%` and Hybrid RAG `32.4%`.
- **Verification:** `12/12` (`100%`) unstructured 3D Causal IIA on persisted `< 1 MB` `.egg` snapshots (`790–862 KB` for 50 sessions), `20/20` dormant controls at `0.000000` max logit diff, `35/35` cross-session SHA-256 invariance.
- **How it works:** Hybrid BM25 + bigram + proper-noun + **learned `L22` dense semantic vector (`attach_session_bus_vector`)** + Stage-2 grounded-entity certification on top of Lemma A.1 `L22` read gating + associative RULER monoids (`VT`, `MK-MV-NIAH`, `FWE`).

**Updated Positioning for Our ONN Pathway 4 Ablations:**
- **Include an explicit neuro-symbolic discrete/paraboloid ceiling arm** alongside `full_kv` and `oracle_delta_tap` on verbatim lookup (`S6`) and exact state tracking (`S7`), rather than claiming continuous neural fast weights beat `f64` hash/paraboloid cubes on symbolic rollbacks.
- **Focus continuous ONN/SSM ablations (`ONN-AsymEP`, `D-LinOSS`, `DeltaNet`)** on regimes where fixed-size continuous dynamical state and backprop-free local adaptation genuinely complement or outperform symbolic indices: dense semantic episodic compression (`S5`), continuous state interpolation, and local online adaptation without backprop.

### 5.2 Seven Concrete Upgrades Adopted Into Our Harness

1. **Family 325 Complete Crouzeix Numerical-Radius Guard (`batter#22`, `egg` Theorem 6):**
   - Our original stability check only bounded the symmetric part $\lambda_{\max}((W + W^\top)/2)$ (the $\theta = 0$ slice). For asymmetric / non-normal $W_{\mathbb{R}}$ (AsymEP, D-LinOSS, stacked ZSD readers), the full **numerical radius** $w(A) = \max_\theta \lambda_{\max}(\operatorname{Re}(e^{i\theta} A))$ bounds every $k$-step matrix polynomial simultaneously via $\|P[A]\|_2 \le 2 \sup_{z \in W(A)} \|P(z)\|_2$ (`< 1 ms` CPU for `256x256`). Adopted into `stuart_landau.py`, `phase0_verify.py`, and our 6-point Oscillator X-Ray.
2. **Breaking the Frozen-Reader Wall + `1 / sqrt(choke)` PreGate Scaling (`02-mid-stack-zsd-reader`, `batter_retrospective.md` Fake Win #3):**
   - Frozen upper layers hit a hard causal ceiling on relational reasoning (`Compare` = `25%` ID, `8.3%` OODBio), whereas co-training upper ZSD reader adapters under counterfactual-pair supervision lifted `Compare` to `91.7%–100%` at `0.00000` Dormant KL and `0.00216` Forced-Open KL.
   - On `Qwen3.5-0.8B` (`7.18×` mean / `8.73×` max output-gate choke), un-normalized PreGate implicitly multiplies `o_proj` LR by `~7.3×` and blows up held-out KL. Scaling per-layer PreGate alpha by **`1 / sqrt(layer_choke)`** fixes the overshoot (`+11.0 pp` exact, `4.2×` lower Forced-Open KL).
3. **Family 148 Closed-Gate Leakage Horizon ($L_{\text{hold}}$) & Family 251 Discrete Snapping (`egg` Theorem 5):**
   - Under soft gating $\Theta_t = (1 - g_t)\Theta_{t-1} + g_t v_t$, closed-gate leakage $\chi_{\text{closed}} = -\mathbb{E}[\log(1 - g_t)]$ erases state below resolution $\delta$ in $L_{\text{hold}}(\delta) = \log(1/\delta) / \chi_{\text{closed}}$. Adopted as an explicit **soft vs. hard/straight-through write-gate** ablation in Stage-2 v3.
4. **Strict `f32`/`f64` Control-Path Precision (`batter#22`, `egg` Theorem 1):**
   - `bf16`'s largest value `< 1.0` is `0.99609375` (half-life `~177` steps: `0.99609375^500 = 0.141`), and `f32` quadratic/paraboloid keys collide at $k \ge 2^{12} = 4096$. All ONN phases, oscillator damping/frequencies, decays, and gate logits are pinned to `f32`/`f64`, with `kb7_bf16_decay_or_soft_leak` added to Phase 0.
5. **Dual-KL Collateral Audit (`Dormant KL` + `Forced-Open KL`) + `8/8` Known-Bad Controls (`batter_retrospective.md`, `known_bad.rs`):**
   - Dormant KL (`0.00000`) proves the gate closes; **Forced-Open KL** (forcing the sidecar/adapter ON during off-task prompts) proves the underlying injection geometry does not wreck untouched chat/math even if the gate misfires. Expanded `phase0_verify.py` from `6/6` to `8/8` known-bad controls (`kb7_bf16_decay_or_soft_leak` + `kb8_bos_sink_hijack`).
6. **Zero-Training Sink-Theft & Active-Erasure Diagnostic (`09-future-idea-sink-theft-diagnostic`, Fake Wins #1–#2):**
   - Strictly separate virtual sinks ($p_{\text{sink}} \ge 0.10$, $V_{\text{sink}} = 0$) from physical token-0 BOS sinks ($p_0 \ge 0.85$ over $t \ge 8$, excluding trailing EOS!), and run the **Rank-#2 Behind BOS Test + Active-Erasure Cosine $\cos(W_O \alpha_0 v_0, u_{\text{target}})$ + Zero-Training Sink-Logit Clamping** across `Qwen3-0.6B` vs. `Qwen3.5-0.8B`.
7. **2-Layer GELU Gate/Router (Family 096) + Dual-View Token-MIL (`Pothole #6`) + Prefill Parity Gate (`batter#23`):**
   - Family 096 proves 1-layer linear probes hit a $9/(8\pi)$ ceiling for $k \ge 3$ classes; long-prompt mean pooling dilutes 1–3 token cues as `1/T` (fixed by Dual-View Token-MIL); any cross-backend prefill comparison must check per-layer hidden-state max-abs parity at `n_query >= 16`.

### 5.3 Already Audited & Rejected Dead Ends (Do Not Repeat)

- **Vilenkin Basis KV decomposition** — tested and refuted on RoPE `head_dim = 128` (no energy compaction).
- **Family 143 Quintic Liénard bistable latch** — rejected vs. discrete unit-circle / monoid snapping.
- **Families 093 & 101 Log-Sobolev / isotropic entropy bounds** — violated because Layer-0 `K` projections have excess kurtosis `-1.56 < -1.2` (non-log-concave).
- **Families 149 (weakly reversible mass-action) & 116 (noncommutative matrix hitting points)** — audited and rejected.
- **Prepending raw Layer-0 bus embeddings at position 0** — `0%` IIA due to BOS sink capture and RoPE shift; always splice contextualized mid-stack states right before the query/assistant turn.
- **Training small models with raw long context visible without counterfactual masking** — gradient descent exploits raw-token shortcuts (`0/48` IIA on `DSpark`, matching our Stage-2 v1 finding).
- **Rank inflation (`r=32`) + `1.35×` Q/O gain on GQA** — bleeds K/V into sibling Live Q heads and triggers repetition loops.
