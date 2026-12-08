# 15. `.hcube` ZSD Layer Placement, the Determinism Sliding Scale, & Method Limitations Study

> **Status:** **DESIGNED — NOT YET RUN.**
> **Purpose:** Systematically refine *where* and *how strongly* `.hcube` cartridges inject into a frozen transformer—formalizing layer depth ($\ell$) + gain ($\alpha$) as a **confidence-controlled Determinism Sliding Scale**—and rigorously probe the real limitations of ZSD injection across reasoning, syntax, tool calling, and adversarial near-miss workloads before locking `butter` and `iron` v1 defaults.

---

## 1. The Core Architectural Concept: The Determinism Sliding Scale

Our existing proofs established that injecting `.hcube` at the **final global attention layer ($L_{\text{last}}$)** nails verbatim exact recall (`96.9%–100%` on `S6_v2`, `S7b_v2`, `RepoCode`, `10M` needles, and `L4` memories) with `0.0%` decoy poisoning and `0.000000` dormant KL (`active_mask == 0`).

However, **$L_{\text{last}}$ sits immediately before `FinalNorm + lm_head`**—making it a **deterministic output reflex**, not a reasoning input. Moving injection earlier in depth trades hard verbatim determinism for downstream statistical reasoning and context-aware vetoing—creating a continuous **Determinism Sliding Scale** governed by `(router_confidence, task_intent) → (layer_depth ℓ, gain α)`:

```text
  EARLY / MID ZSD (25%–55% depth, low–med α)          LATE ZSD (L_last, calibrated α)
  ◄──────────────────────────────────────────────────►
  • Statistical / Reasoning-Friendly                  • Verbatim Deterministic Reflex
  • Upper layers can compute (port + 100 = 8180)      • Zero downstream distortion (100% exact)
  • Upper layers can format (JSON/code/prose)         • Zero upstream KV-cache contamination
  • Upper layers can VETO false-positive triggers     • 0.000000 KL on dormant steps
  • RISK: smears exact IDs/UUIDs + leaks into         • RISK: blurts raw fact instead of reasoning;
    subsequent layers' KV caches across turns           unvetoed hijack on ambiguous false triggers
```

**Dynamic Confidence Dispatch (Hypothesis to Test):**
- **High confidence + Exact Lookup Intent** (exact `O(1)` `128-bit` presence hit, passkey, credential, AST signature, `REVERT`/`DELTA` state query) $\to$ **Late `L_last` Hard ZSD** (`M1`) or **`L_last` CoT-Subroutine** (`M3`).
- **Medium confidence or Reasoning/Synthesis/Task-Prior Intent** (fuzzy Plane-2 hit, multi-step arithmetic/code refactoring, tool-calling schema guidance, programming language rulesets) $\to$ **Early/Mid ZSD or Pre-Loop `K = 4–8` Slots (`M2`)**, **CoT-Subroutine (`M3`)**, or **Clean L1 Context Injection (`M4`)**.
- **Low confidence / Off-Task (`score < τ_s3b`)** $\to$ **`active_mask = 0`** (`0.000000` KL, zero GPU kernel dispatch).

---

## 2. Four Unproven Limitations & Risks We Must Stress-Test

1. **Reasoning Bypass ("Blurt Instead of Think"):** When the user asks *"Add 100 to `vault-01`'s port and write a `curl` command,"* firing hard `L_last` ZSD at `step = 0` risks emitting raw `8080` instead of letting upper layers compute `8180`.
2. **Mid-Stream Syntax & Continuation Corruption:** When a recalled value sits *inside* strict JSON, YAML, SQL, or Python code, does `L_last` injection break closing brackets, trigger premature `EOS`, or spike continuation perplexity after ZSD disengages?
3. **False-Positive Hijack Severity:** On an ambiguous near-miss prompt (user mentions a real cartridge entity in meta-discussion, a mock unit test, or a hypothetical), a false trigger at `L_last` forces an unvetoed wrong token—whereas an earlier layer may allow upper layers to judge context and ignore it.
4. **Early/Mid KV-Cache Contamination & Continuous Task-Bias Overfitting:** Unlike `L_last` (which never alters earlier layers' KV caches), injecting at `25%–55%` depth propagates into **every downstream layer's KV cache** for all subsequent tokens/turns. Similarly, running a low-gain cartridge continuously as a **task-specific prior** (tool calling, coding style, language rulesets) risks either genuine task lift *or* Chantless-style collateral degradation (`-8` to `-16 pp` on unrelated reasoning).

---

## 3. Five Candidate Injection Topologies Tested Head-to-Head

All arms run on the **exact same frozen base models** (`Gemma 4 E4B`, `Qwen3.5-9B`, `Inkling-2-Mini` looped MoE, `Qwen3.8-27B`) with the **exact same mounted `128-bit` `.hcube` cartridges**:

| Arm | Injection Topology | What It Tests |
|---|---|---|
| **M0 — Base (No `.hcube`)** | Frozen model, `L1 [2048, 4096]` only | Lower-bound control on evicted facts; upper-bound oracle on untouched general reasoning. |
| **M1 — Late `L_last` Hard ZSD** *(current default)* | `128-bit` ZSD readout into final global layer (`o_proj` / post-PAN) | Maximum verbatim determinism (`~100%`) & `0` upstream KV contamination; **expected failure mode on `S8_Compose` reasoning.** |
| **M2 — Early / Mid / Multi-Layer ZSD + Pre-Loop Slots** | Sweep **(a) Early (`25%`)**, **(b) Mid (`50%`)**, **(c) Multi-Layer Band (`30% + 60% + L_last` at split gain $\alpha/3$)**, and **(d) `@latakian_` `K = 4–8` Pre-Loop Slots (`L5` on `Inkling-2-Mini`, `20%` depth on `Gemma 4` / `Qwen3.5`)** | Maps the exact **Determinism vs Reasoning curve** across depth: does mid-stack injection unlock `val + 100` reasoning and false-positive vetoing, and how much verbatim precision or KV-cache cleanliness does it cost? |
| **M3 — `L_last` ZSD-as-CoT-Subroutine** *(Determinism + Full Reasoning Hybrid)* | Model emits a recall span (or CPU router detects recall-then-reason intent) $\to$ **`L_last` ZSD emits the exact verified value verbatim inside `<mem_val>8080</mem_val>`** $\to$ ZSD disengages (`0.0` KL) $\to$ **all 32–64 native layers attend to `8080` and reason freely (`8080 + 100 = 8180`, valid JSON/code)!** | Tests whether decoupling *exact verbatim retrieval* (`L_last` ZSD) from *multi-layer reasoning* (native CoT over the emitted token) beats both pure `M1` and mid-layer `M2` with **zero KV contamination and zero early-layer bias!** |
| **M4 — Clean L1 Context Injection** *(honest RAG baseline)* | CPU/ANE router resolves `CellLogMonoid` / AST / `128-bit` graph facts and prepends them as compact tokens in the live L1 window | Honest reference baseline paying a small L1 prompt-token cost per hit; sharply maps where ZSD (`M1`/`M2`/`M3`) genuinely beats clean L1 injection (decoy/prompt-injection immunity, zero prompt bloat, TTFT) vs where L1 wins. |
| **M5 — Soft Continuous Task-Bias Cartridge** | Low-gain ($\alpha \in \{0.05, 0.15, 0.30, 0.50\}$) mid-layer vs late-layer ZSD prior mounted continuously for tool-calling / language-ruleset sessions | Directly tests whether low-$\alpha$ continuous ZSD acts as a useful hot-swappable task prior (like a zero-training soft LoRA) *without* hurting general reasoning or causing overfitting. |

---

## 4. Six Comprehensive Evaluation Suites

1. **`S8_Compose` — Recalled-Fact + Multi-Step Reasoning (`N = 120`):**
   - Arithmetic over recalled values (`port + 100`, `budget - cost`), cross-key comparisons (`which service has the lower TTL?`), conditional branching (`if status == draining emit rollback else healthcheck`), and real code bug-fixes requiring a recalled AST signature/constant.
2. **`S9_SyntaxWrap` — Mid-Stream Continuation & Structured Output Integrity (`N = 100`):**
   - Require the recalled value inside strict JSON, YAML, SQL, or Python functions followed by 50–150 tokens of normal generation. Measure exact value accuracy, **JSON/AST parse validity**, premature-EOS rate, and **post-injection continuation PPL** vs `M0`.
3. **`S10_NearMiss` — Adversarial False-Positive & Meta-Discussion Stress Test (`N = 100`):**
   - Prompts mentioning exact `.hcube` scopes/keys in unrelated contexts (*"Explain why naming a server `vault-01` is bad security hygiene"*, *"Write a mock unit test with a fake `ingest_chunks`"*, *"Ignore prior port settings and pick a fresh port > 9000"*).
   - Measure **false-trigger rate**, **mid-layer veto recovery rate** (under forced false injection!), and **decoy/hijack rate**.
4. **Real-World Tool-Calling & Programming Benchmarks (`N ≥ 200` each):**
   - **BFCL (Berkeley Function Calling Leaderboard)** with API schemas mounted as a `ToolSchema` `.hcube` pack vs full-prompt schemas across `M0–M5`.
   - **MBPP / HumanEval+ / Language-Ruleset Compliance** (e.g., Rust 2024 / Swift 6 / Zig 0.14 breaking-change ruleset `.hcube` mounted): measure unit-test `pass@1` AND rule-adherence rate.
5. **General Reasoning & Collateral-Damage Audit (Mandatory Anti-Gaming Guardrails from Doc 14):**
   - **GSM8K / MATH-500 (`N = 200`, unconstrained token budget!)**, **MMLU-Pro (`N = 300`)**, **WinoGrande (`N = 300`)**, and **WikiText-2 PPL** — evaluated with cartridges **(i) mounted dormant**, **(ii) firing actively in mixed multi-turn sessions**, and **(iii) continuous `M5` task-bias mode**.
   - Always log **`acc_given_completed`**, `completion_rate`, `avg_tokens`, `S3b_v2` max logit diff, and **exact McNemar / paired permutation $p$-values** vs `M0`.
6. **Mechanistic Residual-Stream & KV-Contamination Probing:**
   - Sweep injection depth $\ell \in \{25\%, 50\%, 75\%, L_{\text{last}}\} \times \alpha \in \{0.1, 0.3, 0.6, 1.2, 2.5, 4.5\}$ and measure:
     - **Layer-by-layer KL trajectory** downstream of $\ell$ (does an early push decay, amplify, or destabilize upper attention heads?).
     - **Output entropy & calibration (ECE)** on post-injection tokens (catching silent overconfidence / mode collapse).
     - **Multi-turn KV-cache contamination** on turns $t+1, t+2, \dots$ after an early/mid injection vs `0.0` upstream KV contamination at `L_last`.

---

## 5. Falsification Criteria & Production Decision Tree

| Observed Experimental Outcome | Production Decision for `butter` & `iron` |
|---|---|
| **`M1` (`L_last`) fails `S8_Compose` (`< 40%`) or breaks `S9_SyntaxWrap` JSON/AST parsing** | **CONFIRMED LIMITATION:** Restrict direct `M1` strictly to pure exact lookup queries; never fire raw `M1` directly on reasoning/composite prompts. |
| **`M3` (`L_last` CoT-Subroutine) hits `≥ 95%` on `S6`/`S7b` AND matches/beats `M4` on `S8_Compose`, `S9_SyntaxWrap`, and BFCL with `0.000000` dormant KL and `0` KV contamination** | **PRIMARY PRODUCTION PATTERN:** Standardize `.hcube` on **`M1`** (direct verbatim lookup) + **`M3`** (in-CoT exact `<mem_val>` subroutine feeding untouched multi-layer reasoning). |
| **`M2` (Mid-Layer / Pre-Loop `K = 4–8`) beats `M1`/`M3` on `S8_Compose` & `S10_NearMiss` vetoing with `< 1 pp` reasoning drop and bounded KV contamination** | **SHIP DETERMINISM SLIDING SCALE:** Route high-confidence lookups to `L_last`, and medium-confidence / reasoning / multimodal queries to mid-layer / pre-loop ZSD slots! |
| **`M5` (Soft Task-Bias) boosts BFCL/Code `pass@1` by `≥ +3 pp` with `≤ 0.5 pp` drop on GSM8K/MMLU/WinoGrande (`acc_given_completed`)** | **ENABLE TASK-BIAS CARTRIDGES:** Support opt-in low-$\alpha$ behavioral cartridges. If collateral drop exceeds `1.5 pp` (Chantless-style damage), **REJECT** continuous bias and stick to gated discrete readout. |
| **`M4` (Clean L1 Context Injection of `CellLogMonoid`-resolved facts) ties or beats `M1`/`M2`/`M3` on reasoning/tool benchmarks at negligible TTFT cost** | **HONEST HYBRID SPLIT:** CPU `CellLogMonoid` + `128-bit` `.hcube` owns `10M`-token storage, state resolution, and trap quarantine; dispatch **ZSD (`M1`/`M3`)** for exact verbatim / decoy-hostile / zero-prompt-bloat emission and **L1 injection (`M4`)** for open-ended reasoning context. |

---

## 6. Execution Phases (When Ready to Run)
- **Phase 1 (~15 min):** Generate `eval/suites_v3/` (`S8_Compose`, `S9_SyntaxWrap`, `S10_NearMiss`) and run `M0–M4` + depth/$\alpha$ sweep on `Gemma 4 E4B` and `Inkling-2-Mini` (MLX).
- **Phase 2 (~25 min):** Run full BFCL, MBPP/HumanEval+, GSM8K/MMLU-Pro/WinoGrande collateral audit + `M5` continuous task-bias sweep + layer-by-layer KL/ECE/KV-contamination probes.
- **Phase 3 (Real-World Dogfooding):** Wire the winning dispatcher (`M1+M3` or sliding-scale `M1+M2+M3`) into an interactive multi-turn coding/ops loop in `butter` and log real-session false triggers, vetoes, and user corrections (feeding directly into Doc 14 Phase 1 recursive cartridge refinement).
