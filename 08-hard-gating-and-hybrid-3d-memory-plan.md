# 08 — Hard-Snapped Gating & Hybrid Neural–Symbolic 3D State Memory Plan

This document defines a dedicated experimental phase (**Phase 8**) for two high-leverage mechanisms synthesized from our Stage-2 v1/v2 findings and Waffuru's `v2.1/v3` verification proofs:

1. **Hard-Snapped Write & Dormancy Gating** (OpenAI Math Families 148, 251, and 266 Lemma A.1) — eliminating soft-gate filler leakage across `1K–32K+` tokens while keeping smooth supercritical dynamics inside the oscillator core.
2. **Hybrid Neural + Symbolic 3D State Memory (`R-GDN-4D` / `ONN-AsymEP` + `StateCube3D`)** — benchmarking continuous neural dynamical memory against (and paired with) a clean-named discrete 3D state cube (`Scope × Key × Time` + Quarantine Plane + `f64` Paraboloid Upper Hull + Associative `CellLogMonoid`) across unstructured semantics (`S5`), verbatim recall (`S6`), counterfactual IIA (`S7a`), and rollbacks / non-commutative state (`S7b`).

---

## 1. Phase 8.1 — Closed-Gate Leakage Horizon (`L_hold`) & Hard-Snapped Gating Ablation

### Mathematical Problem Being Tested (Family 148)
Under a continuous soft write/forget gate $\Theta_t = (1 - g_t)\Theta_{t-1} + g_t v_t$, any nonzero filler probability $g_t > 0$ on irrelevant tokens yields closed-gate leakage rate:

$$
\chi_{\text{closed}} = -\mathbb{E}_{\text{filler}}\!\bigl[\log(1 - g_t)\bigr] \quad \Longrightarrow \quad L_{\text{hold}}(\delta) = \frac{\log(1/\delta)}{\chi_{\text{closed}}}
$$

Even a tiny soft floor $g_t \approx 0.01\text{–}0.05$ erases stored state below $\delta = 10^{-3}$ in `135–690` distractor tokens. By contrast, a **discontinuous hard-snapped gate** with an order-independent Lemma A.1 deadband:

$$
\eta(x) = 1.01\,(m + 2)\,2^{-24}\left(|b| + \sum_{i=1}^m |w_i x_i|\right), \qquad g_t^{\text{hard}} = \begin{cases} \sigma(\ell_t) & \text{if } \ell_t - \tau > \eta(x_t) \\ 0 & \text{otherwise (fail-closed)} \end{cases}
$$

enforces $\chi_{\text{closed}} = 0 \implies L_{\text{hold}}(\delta) = \infty$ (and `0.000000` bit-exact off-task KL on dormant bypass).

### 4-Arm Gating Ablation (Identical `R-GDN-4D` & `ONN-AsymEP` Cores, 3 Seeds, `f32` Control Path)

| Arm | Write Gate Formulation | Off-Task Dormancy | Tested Distractor Lengths | Key Metrics |
| --- | --- | --- | --- | --- |
| **`G1` (Soft Baseline)** | Continuous sigmoid $g_t = \sigma(\ell_t)$ | None (always open) | `256, 1024, 4096, 16384` | Empirical $\chi_{\text{closed}}$, $L_{\text{hold}}(10^{-3})$, `S5`/`S6`/`S7a`, `Dormant KL` |
| **`G2` (Soft + L1 Sparse)** | Sigmoid + $\lambda_1 \|g_t\|_1$ penalty | Soft threshold | Same | Tests whether L1 alone suffices or still leaks at `4K–16K` |
| **`G3` (Hard-Snapped STE)** | Straight-through hard snap $g_t \cdot \mathbb{I}[\ell_t - \tau > \eta(x_t)]$ + Dual-View Token-MIL cue detection | None (write-snapped only) | Same | Isolates write-snapping gain on long distractors |
| **`G4` (Hard-Snapped + Dormant Zero-Bypass)** | Same STE hard write gate | **Lemma A.1 certified zero-bypass** on off-task prompts | Same | **Both `Dormant KL` (must be `0.000000`) AND `Forced-Open KL`!** |

*Pass Criteria (Phase 8.1):*
* `G3` / `G4` achieve empirical $\chi_{\text{closed}} = 0.0$ ($L_{\text{hold}} = \infty$) on clean distractor streams, outperforming `G1`/`G2` by `>= +20 pp` at `L >= 4096`.
* `G4` achieves **`0.000000` Dormant KL** (`100%` closed on `S3b` + chat-formatted GSM8K/coding) while keeping **Forced-Open KL** below `0.01` on `Qwen3.5-0.8B` (using `1 / sqrt(choke)` PreGate scaling on any upper ZSD reader adapters).
* **Chunk invariance:** `100%` identical memory state across `Full-Doc`, `Chunk-64`, and `Chunk-256` prefill.

---

## 2. Phase 8.2 — Clean-Named Discrete 3D State Cube (`StateCube3D`) Spec

To establish an honest **neuro-symbolic ceiling** AND test a **hybrid neural + symbolic memory architecture**, we implement a compact, pure-Python/Rust `StateCube3D` sidecar with four certified algebraic primitives:

1. **3D Coordinate Space (`Scope × Key × Time`):**
   * `Scope` (entity/file/service/user namespace) + `Key` (attribute/variable/topic) mapped to deterministic 20-bit integers $(k_1, k_2) \in [1, 2^{20}-1]^2$.
   * Lifted onto the **`f64` 3D elliptic paraboloid** $K(k_1, k_2, t) = (2k_1, 2k_2, -(k_1^2 + k_2^2) + \varepsilon t)$ with $\varepsilon = 0.25 / T_{\max}$ (strict unit margin $\ge 0.75$ against every distinct cell; immune to `f32`'s $k \ge 4096$ precision cliff).
2. **Associative Version-Stack Monoid (`CellLogMonoid`, Family 134):**
   * Explicit transition operators: `SET`, `UPDATE`, `DELTA`, `REVERT`, `RETRACT`.
   * Associative chunk reduction $(L_1 \cdot L_2) \cdot L_3 = L_1 \cdot (L_2 \cdot L_3)$ guarantees exact SHA-256 invariance across arbitrary chunking (`Chunk-17`, `Chunk-64`, `Chunk-256`, `Full-Doc`) even though `SET` is non-invertible in scalar affine monoids.
3. **Physically Isolated `QuarantinePlane`:**
   * Routes `CodeTrap` (fenced code blocks), `Hypothetical` (*"what if..."*), and `Negation` onto a separate non-committed plane so traps never overwrite committed state.
4. **2-Layer GELU Simplex Slice Router (Families 090 & 096):**
   * Breaks the 1-layer Gaussian Propeller ceiling ($9/(8\pi)$) to select one of 4 slice views (`SingleCellTemporal`, `EntitySnapshot`, `CrossEntityKey`, `TimeWindowDiff`) regularized toward a regular tetrahedron ($\cos = -1/3$).

---

## 3. Phase 8.3 — 4-Arm Neural vs. Symbolic vs. Hybrid Shootout (`Qwen3.5-0.8B`, ChatML)

All 4 arms run on `Qwen/Qwen3.5-0.8B` (chat-template formatted, `SW-512 + 4 sinks` vs. `Full-KV` upper bound, tap at `L20` + optional upper ZSD co-trained reader with `1 / sqrt(choke)` scaling, `>= 3` seeds, full verbatim greedy transcripts):

| Arm | Memory Mechanism | Expected Strengths | Expected Weaknesses |
| --- | --- | --- | --- |
| **`H0` (Base Controls)** | `sw_512_base` (lower bound) & `full_kv` (upper bound) | Reference bounds | `sw_512` forgets evicted context |
| **`H1` (Pure Neural ONN)** | **`R-GDN-4D` or `ONN-AsymEP`** + Hard-Snapped Gate (`G4`) | Unstructured fuzzy semantics (`S5`), continuous interpolation, non-commutative neural patterns (`S7b`), zero parsing rules | Capacity ceiling on exact `32K` verbatim strings (`S6`) and multi-hop symbolic `REVERT` |
| **`H2` (Pure Symbolic Sidecar)** | **`StateCube3D`** only (exact `f64` paraboloid + `CellLogMonoid` + `QuarantinePlane`) | Near-`100%` exact verbatim recall (`S6`), multi-entity joins, `REVERT` rollbacks, `Quarantine` trap immunity | Weaker on purely unstructured, paraphrased, key-free semantic episodes (`S5`) |
| **`H3` (Hybrid Neural + Symbolic)** | **`StateCube3D`** for structured/exact keys & rollbacks **+** **`ONN-AsymEP` / `R-GDN-4D` dense semantic vector bank** for unstructured prose, behind one unified Lemma A.1 `DormantTriggerGate` | **Best of both worlds:** wins or ties across ALL 5 suites (`S5`, `S6`, `S7a`, `S7b`, `S3b`)! | Higher system complexity — must prove measurable lift over both `H1` and `H2` to justify both components! |

### Evaluation Suites & Attribution Rules
1. **`S5` (Unstructured Semantic Episodic, paraphrased, `d = 768..4096`):** Tests where continuous neural memory (`H1`, `H3`) beats pure symbolic parsing (`H2`).
2. **`S6` (True First-Digit & Full-String Verbatim `MQAR`, `K = 1, 4, 16, 32`):** Tests exact capacity ceiling (`H2`, `H3` vs. `H1`).
3. **`S7a` (Counterfactual IIA — Live State Swap):** Swap *only* the memory state (`W_fast` / `StateCube3D` payload) with zero prompt token changes; requires `>= 80%` strict paired factual + counterfactual exact match.
4. **`S7b` (Non-Commutative State, Overwrites, `REVERT` Rollbacks, `CodeTrap` Quarantine):** Tests algebraic correctness (`H3` & `H2` on `REVERT`/traps; `H1` `R-GDN-4D` vs. `R-GDN-2D` on neural $S_5$ swaps).
5. **`S3b` + Chat GSM8K / Strict Format Collateral Audit:** Must pass **`0.000000` Dormant KL**, report **Forced-Open KL**, and retain `100%` base GSM8K & strict format accuracy.

---

## 4. Mandatory Known-Bad Controls for Phase 8 ("Verify the Verifier")

Extend `phase0_verify.py` so every Phase 8 harness revision automatically asserts rejection of all 4 new failure modes (bringing our total suite to **`10/10` Known-Bad Controls** alongside our existing `6/6`):

1. **`kb7_bf16_or_soft_gate_leak`:** Soft-gated / `bf16`-decayed recurrence over `T = 500–2500` distractor tokens MUST fail the `L_hold` / `f32`-vs-`f64` parity gate.
2. **`kb8_bos_sink_hijack`:** Grafting into a physical token-0 BOS sink chute ($p_0 \ge 0.85$) MUST fail the transmission/anatomy gate (preventing off-task GSM8K collapse).
3. **`kb9_f32_paraboloid_cliff`:** Computing 3D paraboloid keys in `f32` at $k = 8192$ MUST fail the exact-retrieval oracle (`64/64 -> 1/64`).
4. **`kb10_non_associative_revert`:** Applying `REVERT` in a scalar affine monoid across `Chunk-64` vs. `Full-Doc` boundaries MUST fail the chunk-invariance SHA-256 gate.
