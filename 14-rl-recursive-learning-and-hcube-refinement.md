# 14. RL, Recursive Learning, and `.hcube` Cartridge Refinement

> **Purpose:** Roadmap and scientific guardrails for applying Reinforcement Learning (RL), recursive test-time refinement, and closed-form fixed-point stabilization (`FP-Solve`) to our **Dual-Plane `.hcube` ZSD Cartridge** and **Looped / ONN** architecture in `butter` and `iron`.

---

## 1. Why RL + `.hcube` Cartridges Beats Weight-Mutation RL (and Chantless)

Standard post-training RL (GRPO / GSPO / DAPO) and destructive weight-editing (e.g., Chantless Stage-2 MLP row zeroing) mutate dense polysemantic base weights to fix task failures. As our audits showed:
- **Chantless zero-byte neuron switching** fixed 22–29/60 BFCL mistakes but caused **`-8.3` to `-15.9 pp` collateral forgetting** on previously correct tool calls (`99.21% → 83.33%` on Gemma 4 E2B, `93.96% → 83.22%` on Qwen3.5-4B).
- **Naive RLVR on looped models** (`eelbaz/Recursive-Self-Improving-Loopers`) with tight token caps (`1536`/`2048`) and truncation penalties (`-0.25`) produced an illusory `+14.1` to `+18.8 pp` headline gain by shortening CoTs ~25% while actually **degrading conditional accuracy when completed** (`100.0% → 80.77%` on 2025–2026 Olympiad) and regressing `WinoGrande` by `-1.7` to `-4.0 pp`.

**Our thesis:** Freeze the base LLM weights completely (`0.000000` dormant KL on general capabilities) and apply RL / recursive learning strictly to the **external, hot-swappable `.hcube` cartridge plane and its lightweight router/controller**:
1. **Zero catastrophic forgetting:** A bad RL update can be rolled back in `< 1 µs` (`iron.unmount`), never corrupting the base checkpoint.
2. **Tiny action/parameter surface:** Instead of optimizing billions of weights, RL optimizes cartridge compilation, trigger gating, multi-cartridge routing, value-slot distillation, and eviction policies.
3. **True recursive mistake-to-memory compilation:** Verified field mistakes compile directly into structured `(scope, key) → verified_fix` cartridge deltas (`CellLogMonoid`), turning test-time verification into permanent, rollback-safe skill accumulation.

---

## 2. Four Concrete RL / Recursive-Learning Targets for `.hcube` Cartridges

### Target A — Active Trigger & Dual-Plane Routing Policy (`RL-Gate`)
- **Problem:** Plane 1 exact ZSD requires an active `(scope, key)` trigger from Plane 2 (`BM25+Char4gram` / `Laya` / portable embeddings). Too aggressive → false-positive triggers on hypothetical/negation traps (`S7b_v2`); too conservative → missed recalls on oblique paraphrases (`S5_v2`).
- **RL formulation:** Train a tiny lightweight router/gate network (or bandit / GRPO policy over Plane-2 candidate handles + `ABSTAIN` action) with verifiable reward:
  - `+1.0` exact verified answer when firing on true positive;
  - `+0.2` clean `ABSTAIN` (`0.000000` KL) on off-task / negation / hypothetical traps;
  - `-2.0` heavy penalty for false-positive injection causing answer corruption or decoy leakage.
- **Why RL beats supervised fitting here:** Downstream generation outcome (did mounting slot $k$ actually make the frozen LLM pass the unit test / tool execution / JSON validator?) is a non-differentiable black-box reward over the frozen model!

### Target B — Recursive Cartridge Compiler & Distillation (`RL-Compile`)
- **Problem:** When compiling a codebase, document vault, or programming-language ruleset into a `.hcube` cartridge, what exact granularity and phrasing inside each `value` slot yields the highest downstream task pass rate per byte?
- **Loop (Verifiable Self-Refinement):**
  1. Compile initial `.hcube` cartridge $C_0$ via deterministic AST / schema extractor.
  2. Roll out the frozen LLM on verifiable tasks (pytest suites, compiler checks, BFCL tool execution, SQL/regex verifiers).
  3. On failures, inspect whether the failure was (i) **missing key**, (ii) **wrong Plane-2 routing**, or (iii) **under-specified / noisy value payload**.
  4. Generate candidate cartridge diffs $\Delta C_i$ (new rule slot, sharper canonical snippet, split/merge keys, prune unused/harmful slots) and accept $\Delta C_i$ **only if** it improves pass rate on held-out verification tasks **while holding `0.000000` dormant KL and `0` regressions on a replay regression suite**!
- **Key difference from `rse_looper`:** Never hill-climb repeatedly on a tiny 64-item gate without a locked blind holdout! Use a 3-way split (`train_episodes` / `selection_val` / `blind_test`).

### Target C — Cartridge Eviction, Compression & Namespace Merging (`RL-Budget`)
- **Problem:** Over weeks of agentic use (`butter` / `iron`), memory cartridges accumulate stale facts, redundant summaries, and low-utility slots.
- **RL / Bandits formulation:** Learn an online retention/compaction policy over `CellLogMonoid` entries maximizing task utility per kilobyte of `.hcube` budget — merging duplicate keys, archiving low-hit slots to cold storage, and promoting high-value verified patterns into hot `tid_u32` slots.

### Target D — Looped Depth Stabilization (`FP-Solve`) + Recursive Test-Time Compute
- **What we steal from `eelbaz/Recursive-Self-Improving-Loopers`:** Their zero-backprop **`FP-Solve` closed-form null-space Cholesky solver** (`fpsolve.py`), which detects unstable spectral sign-flips across recurrent passes (like `Inkling-2-Mini` Layer 17 flipping on Pass 4) and contracts loop iteration $K+1$ onto $K$ without touching expert weights.
- **Where it applies in our stack:**
  1. **Looped Transformers (`Inkling-2-Mini`, `kotodama`-style looped depth):** Stabilize extra test-time reasoning loops (`R3 → R4 → R6`) without repeat-loop collapse before applying RL or `.hcube` injection.
  2. **Deep Recurrent ONNs (`R-GDN-4D` / `Stuart-Landau`):** Use closed-form fixed-point contraction on recurrent control projections to guarantee contractive stability over extended test-time pondering steps (complementing our Lean 4 dissipative stability guarantees in `StuartLandauJacobian.lean`).
  3. **Coupled with `.hcube`:** Combine dynamic test-time looping (adaptive compute depth for hard reasoning) with `.hcube` ZSD cartridges (exact zero-drift recall of code, rules, and state), so extra loops spend their capacity *reasoning*, not trying to re-remember evicted context!

---

## 3. Mandatory Anti-Gaming & Scientific Rigor Guardrails (Lessons Learned)

Every RL or recursive-learning experiment in this repo MUST report ALL five controls in its proof receipt — no exceptions:

1. **Unconstrained + Matched Token-Budget Reporting:** Always report BOTH overall accuracy AND **`acc_given_completed`**, `completion_rate`, and `avg_tokens` (explicitly catching the `2048`-token truncation exploit we caught in `Inkblot-2-mini`!).
2. **Strict 3-Way Split (No Gate Overfitting):** Separate training episodes, checkpoint/cartridge selection split, and a **never-touched blind test split** (minimum `N ≥ 200` on binary/math tasks so ±2 items cannot masquerade as a breakthrough).
3. **Full Baseline Matrix:** Compare against (a) **untouched base model at default loop count** (never compare only to a broken 4-pass baseline!), (b) **base + static non-RL `.hcube`**, and (c) **flipped-label / random-reward control** (like Chantless's BFCL sanity check that rightly rejected `Inkling-2-Mini` `6/46` vs `6/46`!).
4. **Zero-Regression Collateral Audit:** Measure `S3b_v2` dormant KL (`must == 0.000000` for cartridge-only RL), `S7b_v2` negation/hypothetical trap rejection, and general-skill retention (`WinoGrande`, `ARC-C`, `MMLU` subsets) before and after RL.
5. **Compute & Economic Accounting:** Log wall-clock compile/RL cost vs inference savings (prefill FLOPs avoided + decode tok/s preserved).

---

## 4. Phased Implementation Roadmap

- **Phase 1 (Zero-Backprop Recursive Cartridge Compiler — Immediate):** Build an offline verifiable loop on real coding/tool tasks (e.g., repo bug-fix & API-contract suites): start from AST `.hcube`, run frozen `Gemma 4 E4B` / `Qwen3.5-9B`, compile verified failure fixes into `CellLogMonoid` deltas, verify lift on blind holdout with `0.000000` dormant KL and zero regression.
- **Phase 2 (`RL-Gate` Contextual Bandit / GRPO Router):** Train a tiny `< 1M`-param Plane-2 trigger/abstain gate on `S5_v2 + S6_v2 + S7b_v2 + RepoCode` with verifiable execution reward, targeting `≥ 98%` recall on oblique paraphrases and `0%` trap firing.
- **Phase 3 (`FP-Solve` + Looped `.hcube` Synergy):** Apply closed-form fixed-point stabilization to `Inkling-2-Mini` / looped `R-GDN-4D`, mount `.hcube` cartridges + `K = 4–8` pre-loop slots, and test whether adaptive loop depth (`R2..R6`) improves genuine unconstrained reasoning accuracy (`acc_given_completed` strictly up, not just shorter CoTs!).
