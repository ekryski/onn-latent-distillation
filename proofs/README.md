# Machine-Verified Proof & Audit-Clean Experimental Receipts

This folder stores the **verbatim, reproducible verification receipts** for `onn-latent-geometry`, audited across two independent adversarial peer-review rounds ([adversarial_audit_2026_12_04.md](adversarial_audit_2026_12_04.md)).

> **Audit Status (Round 2, commit `e7da6e4`):** **BORDERLINE REJECT (Revise & Resubmit)** as a standalone publication until 3 remaining Round-2 script bugs (`STE continue` on `_hard` Stage-2 arms, `n=64` pseudo-replication on `S7a_v2`, and missing affine readout in the P2 4-way injection ablation) are patched. **All invalidated Round-1 headlines have been formally retracted below; every claim in this README is backed strictly by clean, SHA-256-locked receipts.**

---

## Receipt Inventory

| File | Scope | Status |
|---|---|---|
| [`lean4_axioms_receipt.txt`](lean4_axioms_receipt.txt) | Lean 4.24.0 (`Mathlib`) proof of **31 theorems**, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`) | ✅ **VERIFIED** |
| [`phase0_receipt.json`](phase0_receipt.json) | Zero-LLM `float64` Gates `G1.0–G4.0` + all 4 injection-mode / `mu` / `omega` FD checks + exact `float64` `eigvalsh` `sym_log_norm` + `2.5×` oversized-`W0` Crouzeix guard + **8/8** runtime-wired Known-Bad controls | ✅ **PASS (8/8)** |
| [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) | Clean disjoint WikiText-2 (`eval/prose/`) 3-seed P1/P2/P3 benchmark (`Qwen3-0.6B` ↔ `Qwen3.5-0.8B` cross-model swap on OOD `S1_v2`, L12 matched-MLP steelman, 4-layer compounding with iterative `BipartiteStuartLandauMLP`) | ✅ **CLEAN** *(4-way injection ranking withheld — see caveat)* |
| [`sink_theft_v2_receipt.json`](sink_theft_v2_receipt.json) | Explicit-BOS (`<|endoftext|>`) WikiText `t >= 8` Sink-Theft & Gate-Choke diagnostic (`Qwen3-0.6B` vs `Qwen3.5-0.8B`) with random-token unembedding control & WikiText collateral PPL/KL audit | ✅ **CLEAN** *(Active Erasure falsified)* |
| [`qwen3.5_0.8b_p4_stage2_v4_receipt.json`](qwen3.5_0.8b_p4_stage2_v4_receipt.json) | 3-seed Stage-2 v4 on `Qwen3.5-0.8B` (strict prefix-truncated eviction `max|h_q(A)-h_q(B)| == 0.0`, un-handicapped `neuro_symbolic_paraboloid_f64`, matched `DormantTriggerGate` OOD audit, true `W_fast`/`S` state swap, exact 6-digit sequence LL & multi-token EM, Crouzeix/Lyapunov stability, 6-Point X-Ray, verbatim transcripts) | ⚠️ **HONEST NEGATIVE + 2 SCRIPT BUGS NOTED** |
| Legacy Round-1 receipts (`qwen3_0.6b_*`, `qwen3.5_0.8b_p2_*`, `qwen3.5_0.8b_p4_stage2_v3_*`, `sink_theft_qwen3_vs_qwen35_*`, `cross_model_qwen3_qwen35_p1_*`) | Retained solely for archival provenance of Round-1 audit findings (`build_prose_batches` S2/S5 overlap, unmasked DeltaNet leak, handicapped baselines, norm-mismatched gate). **Do NOT cite as primary evidence.** | 🗄️ **ARCHIVED / SUPERSEDED** |

---

## 1. Formal & Numerical Foundations (Publication-Grade)

### Lean 4 Formalization ([`lean4_axioms_receipt.txt`](lean4_axioms_receipt.txt))
- **31 theorems**, `0 sorry`, standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`):
  - **14** original theorems: Procrustes orthogonal optimality (`Thms 1–3`), Widely-Linear ↔ real isomorphism & Hermitian skew blindness (`Thms 4–6`), Centered AsymEP exact gradient & zero-loss invariance (`Thms 7–8`), SwiGLU `J(0) = 0` refutation & exact bipartite relaxation (`Thms 9–10`), DEQ resolvent identity (`Thm 11`), Lyapunov & online norm stability (`Thms 12–13`), Lemma A.1 certified deadband (`Thm 14`).
  - **17** formalization theorems (`Thms 15–31`): `Crouzeix` numerical radius $w(W) \le \|W\|_2 \le 2 w(W)$ (`Thms 15–19`), Resolvent warm-start (`Thm 20`), Homeostatic online bound `‖W_t‖ <= ‖W_0‖ + delta_max / decay` (`Thm 21`), Family 148 closed-gate leakage horizon `L_hold` (`Thms 22–26`), ZSD admissibility & output-gate choke scaling (`Thms 27–31`).

### Phase 0 Zero-LLM Verification ([`phase0_receipt.json`](phase0_receipt.json))
- **G1.0 Procrustes & Dormant Gate:** `R_recovery_err = 1.24e-14`, `stiefel_err = 2.22e-15`, `noisy_s_product = 0.068 <= 1.0`, `DormantTriggerGate` `pos_recall = 1.0`, `neg_fpr = 0.0`.
- **G2.0 Centered AsymEP & Crouzeix:** `widely_linear_iso_err = 1.11e-16`, `zero_loss_max_grad = 0.0`, IFT `cos = 0.9999999999999998` (`rel_l2 = 6.75e-9`), central FD across **all 4 injection modes** (`additive: 1.60e-6`, `phase_rot: 4.15e-6`, `freq_mod: 4.21e-6`, `input_gated: 1.66e-5`, all `cos >= 0.99999994`), pure-skew `sym = 0.0`, `w = op = 0.45`.
- **G3.0 SwiGLU & Resolvent:** `J_SwiGLU(0) = 0.0`, `BipartiteStuartLandauMLP.relax_euler` error `3.70e-7`, resolvent identity error `1.04e-10`.
- **G4.0 Online Stability & Exact `float64` `eigvalsh`:** `sym_log_norm_exact_err = 1.42e-14`; `2.5×` oversized `W0` clamped strictly to `sym = 0.85`, `w(W) = 0.9179 <= 0.95`; `uncoupled_T60_amp = 8.14e-31`.
- **Known-Bad Fault-Injection Controls (`8/8` Rejected via runtime hooks):** `kb1` buggy `curl_fix`, `kb2` Hermitian update vs runtime AsymEP skew, `kb3` F3 bifurcation, `kb4` buggy `0.5 W_down W_up` fold vs exact `J(0)=0`, `kb5` unclipped `online_fast_weight_update`, `kb6` non-zero unit-sphere Lemma A.1 deadband fail-closed, `kb7` BF16 decay cliff & Family 148 soft leak, `kb8` BOS/virtual sink hijack.

---

## 2. Pathway 1 — Clean Cross-Model Transport (`Qwen3-0.6B` L26 ↔ `Qwen3.5-0.8B` L21)

Source: [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) — fit strictly on **disjoint WikiText-2** (`8,950` train / `4,445` val aligned tokens; zero `S1`/`S5` overlap), evaluated on strictly OOD `S1_v2` factual pairs where BOTH models predict the exact greedy top-1 answer for both donor and recipient (`N = 23` all OOD pairs; `N = 13` test split; `0/120` pass `Base P >= 0.50` on `Qwen3.5-0.8B`, whose mean base `P = 0.278` on short raw prompts).

- **Held-out WikiText-2 Val Geometry:** Isometric Procrustes `cos = 0.5962`, **`CKA = 0.8165`** (`stiefel_err = 1.78e-15`); Scale-Normalized Ridge `cos = 0.6569`, **`CKA = 0.8824`**.

| Direction (`S1_v2` ALL OOD, `N = 23`) | Isometric Procrustes | Scale-Normalized Ridge | Random Orthogonal | McNemar (Proc vs Rand) |
|---|---|---|---|---|
| **A → B (`Qwen3-0.6B` → `Qwen3.5-0.8B`)** | **`73.91%` (`17/23`)** (`p = 0.0347`), `8.7%` top-1 | `65.22%` (`15/23`, `p = 0.210`), `0.0%` top-1 | `34.78%` (`8/23`), `0.0%` top-1 | **`p = 0.00391`** |
| **B → A (`Qwen3.5-0.8B` → `Qwen3-0.6B`)** | **`73.91%` (`17/23`)** (`p = 0.0347`), `0.0%` top-1 | `52.17%` (`12/23`, `p = 1.000`), `0.0%` top-1 | `30.43%` (`7/23`), `0.0%` top-1 | **`p = 0.00635`** |

- **Takeaway:** Isometric Procrustes reliably flips relative binary factual preference across distinct architectures (dense GQA Transformer ↔ Gated DeltaNet hybrid) and beats unconstrained Ridge on causal swap despite lower validation cosine/CKA, **but single-layer transport does not yet achieve full-vocabulary greedy top-1 factual takeover (`0.0%–8.7%`)**.

---

## 3. Pathways 2 & 3 — Clean WikiText-2 3-Seed MLP Splicing (`Qwen3.5-0.8B`)

Source: [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) — strictly disjoint WikiText-2 (`9,920` train / `2,976` val tokens, `Base Val PPL = 26.3965`), 3 seeds `(0, 1, 2)`, matched `~1.05M` params, 80 steps (`1.03` epochs).

### Single-Layer L12 Splicing & 4-Layer Compounding (`L10..L13`)

| Method | L12 `ΔPPL` (3-seed mean ± std) | L12 `KL` | L12 `R²` | 4-Layer `L10..L13` `ΔPPL` (`KL`) |
|---|---|---|---|---|
| **Iterative `BipartiteStuartLandauMLP` (`relax_euler`, 25 steps)** | **`+0.0032`** (`max_res = 1.91e-6`) | **`0.00051`** | exact uncompressed SwiGLU | **`+0.0009` (`0.00052`)** |
| `zero_delta_skip_mlp` (skip L12) | `+0.8928` | `0.03492` | — | `+6.7081` (`0.2051`) |
| `linear_ridge_centered_cv` (`lam=100`, grid ceiling) | `+0.9104` | `0.01997` | `0.5047` | — |
| `frozen_onn_twin` (random SL + CV Ridge readout) | `+0.9279 ± 0.0165` | `0.01978` | `0.5045` | — |
| `matched_gelu_mlp` (backprop, 80 steps) | `+0.9447 ± 0.0871` | `0.02400` | `0.3255` | — |
| `matched_swiglu_mlp` (backprop, 80 steps) | `+0.9805 ± 0.0263` | `0.02484` | `0.2958` | `+4.7118` (`0.1249`) |
| `sl_p3_resolvent_crouzeix` (backprop-free, 80 steps) | `+1.0104 ± 0.0846` | `0.02652` | `0.3326` | — |
| `sl_asymep_dense_crouzeix` (backprop-free, 80 steps) | `+1.0324 ± 0.0884` | `0.02727` | `0.3252` | `+5.8699` (`0.1652`) |
| `sl_asymep_knockout_W0` (coupling knockout) | `+1.2384 ± 0.0123` | `0.03921` | — | — |

- **Honest Takeaways:**
  1. **True iterative `BipartiteStuartLandauMLP.relax_euler` (25 steps)** is near-lossless across 4 stacked layers (`+0.0009` ΔPPL, `KL = 0.00052`, `max_res = 1.91e-6`), proving the uncompressed feed-forward leaky bipartite SwiGLU embedding has zero compounding drift.
  2. **Round-1 P2 win REVERSED on clean WikiText-2:** At 80 steps (~1 epoch), backprop-free `sl_asymep_dense_crouzeix` beats coupling knockout across 3/3 seeds (`+1.032` vs `+1.238`, seed-0 `perm p = 0.063`) with high-rank non-normal structure (`effective_rank = 407`, `skew_ratio = 0.732`, `100%` DEQ convergence), **but loses to all 5 competitive baselines on L12 and lags backprop `matched_swiglu_4L` on 4 layers (`+5.87` vs `+4.71`)**.
  3. **4-Way Injection Ablation WITHHELD:** Although the `137.4%` `input_gated` gradient bug is fixed, `exp_p1_p2_p3_clean_wikitext.py` omitted the 2-scalar affine readout, causing negative `R²` (`-0.70` to `-0.17`) on all 4 modes; any injection-mode ranking is withheld pending an affine-readout re-run.

---

## 4. Sink-Theft & Gate-Choke Diagnostic v2 (`Qwen3-0.6B` vs `Qwen3.5-0.8B`)

Source: [`sink_theft_v2_receipt.json`](sink_theft_v2_receipt.json) — explicit `<|endoftext|>` BOS, WikiText `t >= 8`, `N = 32` decoupled prompts, exact multi-token needle span matching, random-token unembedding cosine control, and WikiText collateral PPL/KL audit.

| Metric | `Qwen3-0.6B` (Ungated GQA) | `Qwen3.5-0.8B` (Gated Attention + DeltaNet) |
|---|---|---|
| High-BOS heads (`p_0 >= 0.70`, WikiText `t >= 8`) | **49** (`1,750` events) | **0** (`0` events) |
| ZSD heads / Output-gate choke (mean / max) | `133` ZSD / `1.00×` / `1.00×` | `8` ZSD / **`5.64×` / `10.95×`** |
| Target vs Random-Token BOS `V[0]` Unembed Cosine | `-0.01083` vs `-0.01483` (**`p = 0.321` — NOT target-specific!**) | `0.000` vs `0.000` |
| Late Head-Selective `V[0]=0`: `S5_v2` prob / top-1 | `0.0859 → 0.1190` (`p = 0.005`) / `6.25% → 6.25%` (`McNemar p = 1.0`) | no high-BOS heads (`0` modified) |
| Late Head-Selective `V[0]=0`: **WikiText Val Collateral** | **`+3.3532` ΔPPL (`KL = 0.10331`)** | `+0.0000` ΔPPL (`KL = 0.0`) |

- **Takeaway:** Qwen3.5's gated attention genuinely eliminates physical BOS attention sinks at the cost of a `5.64×`–`10.95×` output-gate choke, **whereas "target-specific Active Erasure" in `Qwen3-0.6B` is falsified by the random-token control (`p = 0.321`), and zeroing `V[0]` inflicts severe `+3.35` WikiText ΔPPL collateral damage for zero top-1 recovery.**

---

## 5. Pathway 4 — Stage-2 v4 3-Seed Episodic Coprocessor Audit (`Qwen3.5-0.8B`, L20 → L23)

Source: [`qwen3.5_0.8b_p4_stage2_v4_receipt.json`](qwen3.5_0.8b_p4_stage2_v4_receipt.json) — strict prefix-truncated eviction (`max|h_q(A) - h_q(B)| == 0.00000000` on train & `S7a_v2`, exact Jacobian `cos = 0.9193`, tap replay `1 bf16 ULP = 0.015625`), decoupled `eval/suites_v2/` (`S5_v2` 32 items [16 scenarios × clean/noisy], `S6_v2` 48 items [12/K], `S7a_v2` 32 pairs, `S3b_v2` 60 unique prompts), 3 seeds `(0, 1, 2)`.

### Reference Ceilings vs. 3-Seed Continuous Arms

| Arm | `S5_v2` Multi-Tok EM | `S6_v2` 6-Digit EM (`LL` nats) | `S6 K=1` tok0 | `S7a_v2` IIA / Shift (nats) | `S3b_v2` Dormant / Forced-Open KL |
|---|---|---|---|---|---|
| **`full_kv`** (un-evicted) | `28.12%` | **`100.0%` (`-0.264`)** | — | — | — |
| **`neuro_symbolic_paraboloid_f64`** (un-handicapped) | **`31.25%`** | **`100.0%` (`-0.034`)** | — | **`100.0%` / `+20.76`** | — |
| **`oracle_delta_tap`** (exact single-pos L20 delta) | `28.12%` | **`0.0%` (`-13.991`)** | — | — | — |
| **`sw_512_base`** (strict prefix-truncated evict) | `0.0%` | `0.0%` (`-17.112`) | `0.089` | `50.0%` / `0.000` | — |
| `onn_asymep_soft` (3-seed, pure backprop-free AsymEP) | `0.0%` | `0.0%` (`-17.264`) | `0.137 ± 0.025` | `52.6% ± 4.5%` / `+0.181 ± 0.266` | — |
| `deltanet_soft` (3-seed) | `0.0%` | `0.0%` (`-17.432`) | `0.361 ± 0.153` | `51.0% ± 2.4%` / `+0.076 ± 0.094` | — |
| `onn_asymep_hard`\* (3-seed) | `0.0%` | `0.0%` (`-17.139`) | `0.165 ± 0.056` | `49.0% ± 1.8%` / `+0.063 ± 0.055` | `0.0000` / **`0.2898`** |
| `onn_asymep_hard_zsd_pregate`\* (true L23 `o_proj` Head-6) | `0.0%` | `0.0%` (`-17.228`) | `0.168 ± 0.057` | `49.0% ± 1.8%` / `+0.063 ± 0.059` | `0.0000` / `0.2934` |
| `deltanet_hard`\* (3-seed) | `0.0%` | `0.0%` (`-17.587`) | `0.159 ± 0.059` | `49.5% ± 0.9%` / `+0.013 ± 0.026` | `0.0000` / `0.4642` |
| `dlinoss_hard`\* (3-seed, non-causal `h_q`) | `0.0%` | `0.0%` (`-17.132`) | `0.097 ± 0.006` | `48.4% ± 0.0%` / `-0.001 ± 0.021` | `0.0000` / `1.0699` |
| `onn_frozen_twin` (zero-plasticity control) | `0.0%` | `0.0%` (`-17.112`) | `0.089 ± 0.000` | `50.0% ± 0.0%` / `0.000 ± 0.000` | — |

*\*Round-2 audit caveat: all `_hard` arms suffered an STE `continue` gradient-killing bug during training (`exp_p4_stage2_v4_qwen35.py:546,581,610`), and `S7a_v2` per-seed CIs/p-values inside the JSON used `n=64` duplicated contrasts rather than `n=32` independent pairs (do not cite those CIs/p-values without re-computing on `n=32`).*

### Key Stage-2 v4 Diagnostics & Architectural Limits
1. **Strict Stability Verified Live (Seed 0):** All ONN arms strictly respected Lean Theorem 21 (`max_op = 0.929–1.011 <= 10.61`), `max_sym_log_norm = 0.85 <= 0.85`, and `max_crouzeix_w = 0.85 <= 0.95`, with `L_hold = inf` on hard gates (`chi_closed = 0.0`) vs `134.3` tokens on soft gates. However, `delta_W_effective_rank` remained low (`1.06` hard / `1.73` soft).
2. **Single-Position L20 Port Architectural Limit:** Even exact `oracle_delta_tap` scores **`0.0%` 6-digit EM** on `S6_v2` (`LL = -13.991` vs `-0.264` `full_kv`) because injecting a single residual vector at prompt-end `pos_q` cannot supply evicted digits 2–6 during autoregressive decoding.
3. **Linear `DormantTriggerGate` OOD Audit (Matched `norm_H` Features):** `S3b_v2 FPR = 0.0%` (`0.000000` Dormant KL on short prompts) and `S6_v2 TPR = 100.0%`, **but `S7a_v2 TPR = 31.25%` and `S5_v2 TPR = 9.38%`** — proving a single-template linear neural trigger does not generalize to unseen episodic templates without multi-template training or an eviction-length signal.
4. **Honest Verbatim Reality:** Every continuous arm scored `0.0%` EM on `S5_v2` and `S6_v2` (e.g., generating `" a 10"`, `"92.\n\nWhat is the backup"`, `"12345678"` instead of `" rhodium"`, `"997215"`, `"173629"`), while un-handicapped geometric symbolic indexing (`neuro_symbolic_paraboloid_f64`) solved all three suites cleanly (`31.25%` S5 EM, `100%` S6 6-digit EM, `100%` S7a IIA).
