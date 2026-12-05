# Machine-Verified Proof & Audit-Clean Experimental Receipts

This folder stores the **verbatim, reproducible verification receipts** for `onn-latent-geometry`, audited across two independent adversarial peer-review rounds and subsequently patched for every Round-2 critical/major script bug ([adversarial_audit_2026_12_04.md](adversarial_audit_2026_12_04.md)).

> **Audit Status (Post-Round-2 Patch):** All 3 critical/major Round-2 script bugs have been fixed and re-run cleanly: (1) STE `continue` gradient-killing bug fixed across all `_hard` Stage-2 arms + strictly causal `dlinoss_soft`/`dlinoss_hard`, (2) `S7a_v2` `n = 64` pseudo-replication fixed to `n = 32` independent pair contrasts, and (3) fair 2-scalar affine readout `(a * s* + b * x)` + fixed `freq_mod` preconditioner + wide Ridge CV grid + 250-step convergence + P1 same-model self-swap baseline completed. Every claim below is backed strictly by clean, SHA-256-locked receipts.

---

## Receipt Inventory

| File | Scope | Status |
|---|---|---|
| [`lean4_axioms_receipt.txt`](lean4_axioms_receipt.txt) | Lean 4.24.0 (`Mathlib`) proof of **31 theorems**, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`) | ✅ **VERIFIED** |
| [`phase0_receipt.json`](phase0_receipt.json) | Zero-LLM `float64` Gates `G1.0–G4.0` + all 4 injection-mode / `mu` / `omega` FD checks (`freq_mod rel_l2 = 2.30e-6` with fixed preconditioner) + exact `float64` `eigvalsh` `sym_log_norm` + `2.5×` oversized-`W0` Crouzeix guard + **8/8** runtime-wired Known-Bad controls | ✅ **PASS (8/8)** |
| [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) | Clean disjoint WikiText-2 (`eval/prose/`) 3-seed P1/P2/P3 benchmark (`Qwen3-0.6B` ↔ `Qwen3.5-0.8B` cross-model swap with `0%` base & `100%` self-swap oracle, 250-step L12 steelman, fair 2-scalar affine 4-way injection ablation, 4-layer `L10..L13` compounding) | ✅ **CLEAN (PATCHED)** |
| [`sink_theft_v2_receipt.json`](sink_theft_v2_receipt.json) | Explicit-BOS (`<|endoftext|>`) WikiText `t >= 8` Sink-Theft & Gate-Choke diagnostic (`Qwen3-0.6B` vs `Qwen3.5-0.8B`) with random-token unembedding control & WikiText collateral PPL/KL audit | ✅ **CLEAN** *(Active Erasure falsified)* |
| [`qwen3.5_0.8b_p4_stage2_v4_receipt.json`](qwen3.5_0.8b_p4_stage2_v4_receipt.json) | Patched 3-seed Stage-2 v4.1 on `Qwen3.5-0.8B` (strict prefix eviction `max|h_q(A)-h_q(B)| == 0.0`, reusable `TapReplayEngine`, STE-fixed `_hard` arms, strictly causal `dlinoss_soft/hard`, exact `n = 32` independent `S7a_v2` CIs/p-values, un-handicapped `neuro_symbolic_paraboloid_f64`, matched `DormantTriggerGate` OOD audit, Crouzeix/Lyapunov stability, 6-Point X-Ray, verbatim transcripts) | ✅ **CLEAN (PATCHED)** |
| [`qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json`](qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json) | Side-by-side WikiText-2 Val PPL (`3,072` tokens) + MPS-synchronized TTFT (ms), Prefill tok/s, and 32-token cached Decode tok/s at `T ∈ {128, 512, 768}` across Base `Qwen3.5-0.8B` and Pathways 1–4, plus standalone `TapReplayEngine` speedup (`5.94×–6.84×`) | ✅ **CLEAN** |
| Legacy Round-1 receipts (`qwen3_0.6b_*`, `qwen3.5_0.8b_p2_*`, `qwen3.5_0.8b_p4_stage2_v3_*`, `sink_theft_qwen3_vs_qwen35_*`, `cross_model_qwen3_qwen35_p1_*`) | Retained solely for archival provenance of Round-1 audit findings. **Do NOT cite as primary evidence.** | 🗄️ **ARCHIVED** |

---

## 1. Formal & Numerical Foundations (Publication-Grade)

### Lean 4 Formalization ([`lean4_axioms_receipt.txt`](lean4_axioms_receipt.txt))
- **31 theorems**, `0 sorry`, standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`): Procrustes optimality (`Thms 1–3`), Widely-Linear ↔ real isomorphism & Hermitian skew blindness (`Thms 4–6`), Centered AsymEP exact gradient & zero-loss invariance (`Thms 7–8`), SwiGLU `J(0) = 0` & exact bipartite relaxation (`Thms 9–10`), DEQ resolvent (`Thm 11`), Lyapunov & online norm stability (`Thms 12–13`), Lemma A.1 deadband (`Thm 14`), Crouzeix numerical radius $w(W) \le \|W\|_2 \le 2w(W)$ (`Thms 15–19`), Resolvent warm-start (`Thm 20`), Homeostatic online bound (`Thm 21`), Family 148 leakage horizon `L_hold` (`Thms 22–26`), ZSD admissibility & output-gate choke scaling (`Thms 27–31`).

### Phase 0 Zero-LLM Verification ([`phase0_receipt.json`](phase0_receipt.json))
- **G1.0:** `R_recovery_err = 1.24e-14`, `stiefel_err = 2.22e-15`, `noisy_s_product = 0.068 <= 1.0`, `DormantTriggerGate` `pos_recall = 1.0`, `neg_fpr = 0.0`.
- **G2.0:** `widely_linear_iso_err = 1.11e-16`, `zero_loss_max_grad = 0.0`, IFT `cos = 0.9999999999999998` (`rel_l2 = 6.75e-9`), central FD across **all 4 injection modes** (`additive: 1.60e-6`, `phase_rot: 4.15e-6`, `freq_mod: 2.30e-6`, `input_gated: 1.66e-5`, all `cos >= 0.99999994`), pure-skew `sym = 0.0`, `w = op = 0.45`.
- **G3.0:** `J_SwiGLU(0) = 0.0`, `BipartiteStuartLandauMLP.relax_euler` error `3.70e-7`, resolvent identity error `1.04e-10`.
- **G4.0:** `sym_log_norm_exact_err = 1.42e-14`; `2.5×` oversized `W0` clamped strictly to `sym = 0.85`, `w(W) = 0.9179 <= 0.95`; `uncoupled_T60_amp = 8.14e-31`.
- **Known-Bad Controls (`8/8` Rejected via runtime hooks):** `kb1`–`kb8` all rejected.

---

## 2. All-Pathways WikiText-2 PPL & Synchronized Throughput (`Qwen/Qwen3.5-0.8B`, MPS `bfloat16`)

Source: [`qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json`](qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json) — locked WikiText-2 validation split (`3,072` tokens, explicit `<|endoftext|>` BOS), MPS-synchronized TTFT (ms), Prefill tok/s, and cached 32-token Decode tok/s. (`L10..L13` = 3 GDN `linear_attention` layers `L10, L12, L13` + 1 Gated `full_attention` layer `L11`; MLP hooks replace ONLY the SwiGLU MLP sub-block.)

| Configuration | WikiText-2 PPL | `ΔPPL` | `KL` | `T=128` TTFT / Dec | `T=512` TTFT / Prefill / Dec | `T=768` TTFT / Prefill / Dec |
|---|---:|---:|---:|---|---|---|
| **Base `Qwen3.5-0.8B` (frozen stock)** | **`29.9261`** | `0.0000` | `0.00000` | `137.8 ms` / `43.8 t/s` | `356.8 ms` / `1435 t/s` / **`43.4 t/s`** | `489.7 ms` / `1568 t/s` / `43.3 t/s` |
| **Pathway 1:** Isometric Procrustes `Q @ Q^T` (`L21`) | `29.9202` | `-0.0059` | `0.00024` | `148.0 ms` / `43.6 t/s` | `354.4 ms` / `1445 t/s` / **`43.6 t/s`** | `489.3 ms` / `1570 t/s` / `43.1 t/s` |
| **Pathway 2:** `L12` `sl_asymep_dense` (`200` steps) | `31.3635` | `+1.4374` | `0.03460` | `166.1 ms` / `22.9 t/s` | `403.9 ms` / `1268 t/s` / `22.0 t/s` | `548.3 ms` / `1401 t/s` / `22.1 t/s` |
| **Pathway 2:** `L12` `bipartite_sl_iter25` (25 Euler steps) | **`29.9166`** | **`-0.0096`** | **`0.00055`** | `182.5 ms` / `23.0 t/s` | `407.7 ms` / `1256 t/s` / `23.4 t/s` | `550.8 ms` / `1394 t/s` / `22.8 t/s` |
| **Pathway 2:** `4L L10..L13` `bipartite_sl_iter25` | **`29.9322`** | **`+0.0060`** | **`0.00059`** | `360.9 ms` / `9.8 t/s` | `555.1 ms` / `922 t/s` / `9.8 t/s` | `731.5 ms` / `1050 t/s` / `9.8 t/s` |
| **Pathway 3:** `L12` `resolvent_crouzeix` (`200` steps) | `31.2057` | `+1.2796` | `0.03390` | `167.4 ms` / `23.5 t/s` | `401.3 ms` / `1276 t/s` / `22.7 t/s` | `552.2 ms` / `1391 t/s` / `23.2 t/s` |
| **Pathway 3:** `4L L10..L13` `resolvent_crouzeix` (`200` steps) | `36.8115` | `+6.8854` | `0.18829` | `280.3 ms` / `11.0 t/s` | `511.1 ms` / `1002 t/s` / `10.3 t/s` | `673.3 ms` / `1141 t/s` / `10.5 t/s` |
| **Pathway 4:** `L20` ONN Coprocessor (Dormant bypass) | **`29.9261`** | **`0.0000`** | **`0.00000`** | `139.1 ms` / `43.5 t/s` | `357.1 ms` / `1434 t/s` / **`43.1 t/s`** | `490.7 ms` / `1565 t/s` / `43.0 t/s` |
| **Pathway 4:** `L20` ONN Coprocessor (Active readout) | `29.9261` | `0.0000` | `0.00000` | `185.0 ms` / `26.1 t/s` | `382.1 ms` / `1340 t/s` / `26.2 t/s` | `503.9 ms` / `1524 t/s` / `25.7 t/s` |

- **Reusable `TapReplayEngine` (`src/onn_geometry/tap_replay.py`, `L20..L23` vs full 24-layer pass, MPS-synchronized):**
  - `T = 128`: `112.4 ms → 18.9 ms` (**`5.94×`**), `T = 512`: `333.8 ms → 49.7 ms` (**`6.72×`**), `T = 768`: `468.0 ms → 68.4 ms` (**`6.84×`**), `max_abs_logit_err = 0.03125`, `cosine_sim = 1.000000`.

---

## 3. Pathway 1 — Clean Cross-Model Transport (`Qwen3-0.6B` L26 ↔ `Qwen3.5-0.8B` L21)

Source: [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) — fit strictly on disjoint WikiText-2 (`8,950` train / `4,445` val aligned tokens; `Procrustes CKA = 0.8165`, `Ridge CKA = 0.8824`), evaluated on `N = 23` strictly OOD `S1_v2` pairs where both models natively predict the exact greedy top-1 answer on both donor and recipient (`meanP_A = 0.5636`, `meanP_B = 0.2783`).

| Direction (`N = 23` OOD) | Unmodified Base | Random Orth | Ridge | **Isometric Procrustes** | Same-Model Self-Swap Oracle | McNemar (Proc vs Rand) |
|---|---|---|---|---|---|---|
| **A → B (`Qwen3 → Qwen3.5`)** | `0.0%` (`0/23`) | `34.78%` (`8/23`) | `65.22%` (`15/23`) | **`73.91%` (`17/23`, `8.7%` top-1)** | `100.0%` (`23/23`, `100.0%` top-1) | **`p = 0.00391`** |
| **B → A (`Qwen3.5 → Qwen3`)** | `0.0%` (`0/23`) | `30.43%` (`7/23`) | `52.17%` (`12/23`) | **`73.91%` (`17/23`, `0.0%` top-1)** | `100.0%` (`23/23`, `87.0%` top-1) | **`p = 0.00635`** |

---

## 4. Pathways 2 & 3 — Clean WikiText-2 250-Step 3-Seed Steelman & Fair 4-Way Affine Injection

Source: [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) (`Base Val PPL = 29.9261`, explicit `<|endoftext|>` BOS, `9,920` train / `2,976` val tokens, 3 seeds, `250` steps = `3.23` epochs):

- **L12 3-Seed Mean `ΔPPL`:**
  - **`bipartite_sl_iter25` (25 steps, exact SwiGLU):** **`-0.0096` (`KL = 0.00055`)**
  - `matched_gelu_mlp` (backprop, 250 steps): **`+1.124 ± 0.144`**
  - `matched_swiglu_mlp` (backprop, 250 steps): **`+1.172 ± 0.135`**
  - `linear_ridge_centered_cv` (interior optimum `lam = 250.0`, `R² = 0.5169`): **`+1.205` (`KL = 0.0241`)**
  - `frozen_onn_twin`: `+1.225 ± 0.008`
  - `sl_p3_resolvent_crouzeix` (backprop-free, 250 steps): `+1.598 ± 0.179`
  - `sl_asymep_dense_crouzeix` (backprop-free, 250 steps): `+1.660 ± 0.198` (vs knockout `+1.637 ± 0.030`)
- **Fair 160-Step 4-Way Injection Ablation (True 2-Scalar Affine Readout `a * s* + b * x`, Fixed `input_gated` + `freq_mod` Preconditioner):**
  1. **`phase_rot` (#1):** `conv = 99.4%`, **`R² = +0.4054`**, **`ΔPPL = +1.4343`**, **`KL = 0.02916`** (`a = -9.02, b = +3.76`)
  2. **`input_gated` (#2):** `conv = 99.4%`, **`R² = +0.3552`**, **`ΔPPL = +1.4543`**, **`KL = 0.03082`** (`a = -18.81, b = +3.58`)
  3. **`additive` (#3):** `conv = 100.0%`, **`R² = +0.3162`**, **`ΔPPL = +1.4869`**, **`KL = 0.03327`** (`a = -5.43, b = +3.28`)
  4. **`freq_mod` (#4):** `conv = 58.8%`, `R² = -0.0164`, `ΔPPL = +1.6880`, `KL = 0.05074`

---

## 5. Sink-Theft & Gate-Choke Diagnostic v2 (`Qwen3-0.6B` vs `Qwen3.5-0.8B`)

Source: [`sink_theft_v2_receipt.json`](sink_theft_v2_receipt.json) — explicit `<|endoftext|>` BOS, WikiText `t >= 8`, `N = 32` prompts:
- **`Qwen3.5-0.8B` eliminates all high-BOS sink heads (`0` vs `49` in `Qwen3-0.6B`)** via a **`5.64×` mean / `10.95×` max** sigmoid output-gate choke (`8` ZSD heads).
- **Target-specific Active Erasure in `Qwen3-0.6B` is falsified:** BOS `V[0]` unembedding cosine with target (`-0.01083`) is indistinguishable from random vocabulary tokens (`-0.01483`, `p = 0.321`), and head-selective `V[0] = 0` yields `0` top-1 flips (`McNemar p = 1.0`) while inflicting **`+3.353` WikiText ΔPPL (`KL = 0.1033`)** collateral damage.

---

## 6. Pathway 4 — Patched 3-Seed Stage-2 v4.1 (`Qwen3.5-0.8B`, L20 → L23)

Source: [`qwen3.5_0.8b_p4_stage2_v4_receipt.json`](qwen3.5_0.8b_p4_stage2_v4_receipt.json) — strict prefix-truncated eviction (`max|h_q(A)-h_q(B)| == 0.0`), STE-fixed `_hard` arms, strictly causal `dlinoss_soft`/`dlinoss_hard`, exact **`n = 32` independent pair contrasts** on decoupled `S7a_v2`, 3 seeds `(0, 1, 2)`:

| Arm | `S5_v2` Multi-Tok EM | `S6_v2` 6-Digit EM (`LL` nats) | `S6 K=1` tok0 | `S7a_v2` IIA / Shift (`n = 32` pairs) | `S3b_v2` Dormant / Forced-Open KL |
|---|---|---|---|---|---|
| **`full_kv`** (un-evicted) | `28.12%` | **`100.0%` (`-0.264`)** | — | — | — |
| **`neuro_symbolic_paraboloid_f64`** (un-handicapped) | **`31.25%`** | **`100.0%` (`-0.034`)** | — | **`100.0%` / `+20.76`** | — |
| **`oracle_delta_tap`** (exact single-pos L20 delta) | `28.12%` | **`0.0%` (`-13.991`)** | — | — | — |
| **`sw_512_base`** (strict prefix-truncated evict) | `0.0%` | `0.0%` (`-17.112`) | `0.089` | `50.0%` / `0.000` | — |
| **`dlinoss_hard`** (STE-fixed, strictly causal!) | `0.0%` | `0.0%` (`-17.362`) | `0.107 ± 0.013` | **`53.6% ± 5.5%` / `+0.381 ± 0.324`** *(Seeds 1 & 2: `+0.505`, `+0.625`, `p_n32 = 0.00025`)* | `0.0000` / **`0.2872`** |
| **`onn_asymep_soft`** (pure backprop-free AsymEP) | `0.0%` | `0.0%` (`-17.088`) | `0.119 ± 0.009` | **`53.1% ± 4.7%` / `+0.357 ± 0.382`** *(Seeds 0 & 2: `+0.444`, `+0.689`, `p_n32 = 0.00025`)* | — |
| `dlinoss_soft` (strictly causal) | `0.0%` | `0.0%` (`-17.441`) | `0.094 ± 0.010` | `50.0% ± 0.0%` / `+0.092 ± 0.107` *(3/3 seeds > 0)* | — |
| `deltanet_soft` | `0.0%` | `0.0%` (`-17.432`) | **`0.361 ± 0.153`** | `51.0% ± 2.4%` / `+0.076 ± 0.094` | — |
| `onn_asymep_hard` (STE-fixed) | `0.0%` | `0.0%` (`-17.905`) | `0.063 ± 0.038` | `50.0% ± 0.0%` / `+0.015 ± 0.033` *(Seed 0: `+0.053`, `p_n32 = 0.00075`)* | `0.0000` / `0.8005` |
| `onn_asymep_hard_zsd_pregate` (L23 `o_proj` Head-6) | `0.0%` | `0.0%` (`-17.840`) | `0.065 ± 0.037` | `50.0% ± 0.0%` / `+0.015 ± 0.035` *(Seed 0: `+0.054`, `p_n32 = 0.00075`)* | `0.0000` / `0.8138` |
| `deltanet_hard` (STE-fixed) | `0.0%` | `0.0%` (`-17.587`) | `0.159 ± 0.059` | `49.5% ± 0.9%` / `+0.013 ± 0.026` *(0/3 sig at `n=32`)* | `0.0000` / `0.4642` |
| `onn_frozen_twin` (zero-plasticity control) | `0.0%` | `0.0%` (`-17.112`) | `0.089 ± 0.000` | `50.0% ± 0.0%` / `0.000 ± 0.000` | — |

- **Key Post-Patch Findings:**
  1. **Oscillator Engines Beat DeltaNet ~5× on OOD Causal State Swap (`S7a_v2`, `n = 32`):** Once the STE `continue` bug and `D-LinOSS` causality were fixed, **`dlinoss_hard` (`+0.381` nats, `53.6%` IIA, lowest Forced-Open KL `0.287`)** and backprop-free **`onn_asymep_soft` (`+0.357` nats, `53.1%` IIA, best continuous 6-digit LL `-17.088`)** both produced ~`5×` larger OOD causal shifts than `deltanet_soft` (`+0.076` nats) and ~`30×` larger than `deltanet_hard` (`+0.013` nats) — even though `deltanet_soft` overfit strongest in-domain (`68.8%–81.2%` val acc)!
  2. **Strict Stability & Honest Limits:** All ONN arms strictly respected Lean Thm 21 (`max_op <= 0.99 <= 10.62`), `sym_log_norm <= 0.85`, and `crouzeix_w <= 0.85 <= 0.95`. However, **every continuous single-tap arm still scores `0.0%` multi-token EM** (matching the architectural ceiling exposed by `oracle_delta_tap = 0.0%` on 6-digit `S6_v2`), `DormantTriggerGate` trained on 1 template still yields `9.38%` `S5_v2` / `31.25%` `S7a_v2` OOD TPR, and `neuro_symbolic_paraboloid_f64` dominates exact verbatim recall (`100%` `S6_v2` & `S7a_v2`, `31.25%` `S5_v2`).
