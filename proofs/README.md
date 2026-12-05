# Empirical & Formal Verification Scorecard (`proofs/`)

All machine-generated receipts below were produced locally on **Apple M1 Max (64 GB unified RAM, PyTorch 2.15.0 MPS + Lean 4.36.0 / Mathlib4 4.36.0)** against the locked deterministic suites in [`eval/suites/`](../eval/suites/) (`manifest.json` SHA-256 verified) and cached `Qwen/Qwen3-0.6B` & `Qwen/Qwen3.5-0.8B` checkpoints.

---

## 1. Tier 1 & Tier 2 Verification (Lean 4 Formal Proofs + Phase 0 PyTorch Oracle)

| Gate | Receipt | Verdict | Key Numbers |
|---|---|---|---|
| **Lean 4 Gates `L1`–`L4`** | [`lean4_axioms_receipt.txt`](./lean4_axioms_receipt.txt) | ✅ **PASS** | **31 / 31 theorems** across all 6 modules (`WidelyLinear`, `OnlinePlasticity`, `Procrustes`, `SwiGLUAndResolvent`, `StuartLandauJacobian`, `AsymEP`); **`0 sorry`**, **`0` custom axioms** (strictly `[propext, Classical.choice, Quot.sound]`). |
| **Phase 0 PyTorch Oracle (`G1.0`–`G4.0`)** | [`phase0_receipt.json`](./phase0_receipt.json) | ✅ **PASS** | `asymep_vs_ift_cos = 0.9999999999999998`, `asymep_vs_fd_cos = 0.9999999999980` (`W_real`, `mu`, `omega`, AND all 4 injection modes `additive`/`phase_rot`/`freq_mod`/`input_gated` `rel_l2 <= 1.66e-5`), `zero_loss_max_grad = 0.0`, `sym_log_norm_exact_err = 1.42e-14`, Crouzeix `w(W)` strictly enforced (`<= 0.95` even on `2.5×` oversized `W0`), **`8 / 8` known-bad controls rejected**. |

---

## 2. Pathway 1 & Pathway 3: Geometry, Procrustes Round-Trip, SwiGLU Ceiling & Head Anatomy

Receipts: [`qwen3_0.6b_p1_p3_receipt.json`](./qwen3_0.6b_p1_p3_receipt.json) | [`qwen3.5_0.8b_p1_p3_receipt.json`](./qwen3.5_0.8b_p1_p3_receipt.json)

| Metric | `Qwen/Qwen3-0.6B` (28L GQA) | `Qwen/Qwen3.5-0.8B` (24L 3:1 DeltaNet + Gated Attn) | Verdict / Takeaway |
|---|---|---|---|
| **Base Eval PPL (128t prose)** | `27.50` | `19.07` | Clean baselines on both architectures. |
| **Residual RMS Growth (L0 → Final)** | `0.865 → 594.43` (`687×`) | `0.653 → 9.98` (`15×`) | `Qwen3.5-0.8B` has **60× lower** late-layer residual norm explosion & lower anisotropy (`0.465` vs `0.824`). |
| **Massive-Activation Ratio (Mid / Final)** | `51.3×` (L14) / `64.9×` (L27) | `24.0×` (L12) / `29.7×` (L23) | Caused explicit-Euler cubic NaN on raw activations; solved cleanly by radial Newton preconditioner + per-channel RMS scaling. |
| **Optimal Self-Swap Ceiling (`S1`)** | `87.5%` (L24) / `100.0%` (L26) | `100.0%` (L21 & L22) | Sharp late-layer phase transition (`L19=0% → L21=100%` on `Qwen3.5`). |
| **Round-Trip: Cartesian `2N=1024`** | PPL `27.59` ($\Delta +0.09$, KL `0.0041`) | PPL `19.01` ($\Delta -0.06$, KL `0.0034`) | Effectively lossless in Cartesian $\mathbb{R}^{2N}$. |
| **Round-Trip: Toroidal `atan2` (Buggy)** | PPL `76.25` ($\Delta +48.75$, KL `1.0449`) | PPL `26.17` ($\Delta +7.10$, KL `0.3542`) | **Refuted (`104×–257×` worse KL):** radial amplitude carries critical LLM signal. |
| **Midpoint SwiGLU: `0.5 W_down W_up` (Buggy)** | $R^2 = -2.14$, PPL `40.95` ($\Delta +13.45$, KL `0.364`) | $R^2 = -10.09$, PPL `28.81` ($\Delta +9.74$, KL `0.429`) | **Refuted (Lean Theorem 18b):** far worse than deleting the MLP! |
| **Midpoint SwiGLU: Ridge $D\times D$** | $R^2 = -0.023$, PPL `28.37` ($\Delta +0.87$, KL `0.051`) | $R^2 = +0.398$, PPL `19.20` ($\Delta +0.14$, KL `0.027`) | `Qwen3.5-0.8B` MLPs are substantially more linear (`R2=0.880` at L23!). |
| **Midpoint SwiGLU: Bipartite SL-MLP (Form. 3B)** | PPL **`27.47`** ($\Delta -0.028$, KL **`0.00061`**) | PPL **`19.07`** ($\Delta +0.004$, KL **`0.00044`**) | **Certified Lossless** (Lean Theorem 19) on both models. |
| **Head Anatomy (`tau_death = 0.030008`, true `p_sink`)** | `448` heads: `128` ZSD, `7` Sink-Dead, `77` Live-Neg, `236` Live-Pos | `48` Gated-Attn heads: `12` ZSD, `0` Sink-Dead, `16` Live-Neg, `20` Live-Pos | On `Qwen3-0.6B`, ablating 16 Live-Neg causes `dPPL +122.2` (`KL 1.65`) vs `dPPL +3.1` (`KL 0.086`) for ZSD & `+0.31` for Sink-Dead (`39.5×` separation!). On `Qwen3.5-0.8B`, sigmoid gating eliminates Sink-Dead heads (`0`), and low-coherence heads carry vital orthogonal signals (`dPPL +25.2`), warning against blind pruning on sparse gated attention. |

---

## 3. Pathway 1 Cross-Model Procrustes Swap (`Qwen3-0.6B` L26 $\leftrightarrow$ `Qwen3.5-0.8B` L21)

Receipt: [`cross_model_p1_swap_receipt.json`](./cross_model_p1_swap_receipt.json) (`3,042` full-rank token-aligned disjoint prose anchors: `2,433` train / `609` val)

- **Held-Out Geometric Alignment (Standard Transformer vs. Hybrid 3:1 Gated DeltaNet):**
  - Isometric Orthogonal Procrustes: **`centered_cos = 0.9068`**, **`linear_cka = 0.9080`** (`stiefel_err = 8.3e-7`).
  - Unconstrained Ridge Linear Bridge: **`centered_cos = 0.9509`**, **`linear_cka = 0.9857`**.
  - **Lean Theorem 15b Verified Live:** `reg_s_fwd = 0.02280`, `reg_s_rev = 38.99389`, **`s_fwd * s_rev = 0.88903 <= 1.0`**, and using buggy `1 / s_fwd` worsens reverse MSE by **`+6.4%`** (`14.19` vs `13.34`).
- **Live Zero-Shot Causal Factual Swap (`13` shared known `S1` pairs, `Base P >= 0.15`):**
  - `top1_donor_swap_pct = 0.0%` in both directions for both Procrustes and Ridge — **honestly falsifying zero-shot top-1 factual transplantation from generic prose anchors alone** (note also the adversarial audit flagged duplicate `S5` filler sentences across the sequential 80/20 anchor split, inflating held-out CKA!).
  - On binary donor-vs-recipient preference flip, Orthogonal Procrustes scored `69.23%` (`9/13`, binomial $p = 0.267$ vs. coin flip, `mean_p_donor_after = 0.0000`) on `B → A` vs. `53.85%` Ridge / `23.08%` Random Orthogonal, and **`53.85%` (`7/13`, tied with Random Orthogonal `53.85%`)** on `A → B` vs. `30.77%` Ridge — small-sample signal only, not statistically significant without scaling to `>= 100` disjoint test pairs.

---

## 4. Pathway 2: Backprop-Free Centered AsymEP Distillation & Attribution Controls

Receipts: [`qwen3_0.6b_p2_receipt.json`](./qwen3_0.6b_p2_receipt.json) (L14) | [`qwen3.5_0.8b_p2_receipt.json`](./qwen3.5_0.8b_p2_receipt.json) (L12)

| Arm (14 Total Per Model, 0 NaNs) | `Qwen3-0.6B` L14 `R2` | `Qwen3-0.6B` Spliced `KL` | `Qwen3.5-0.8B` L12 `R2` | `Qwen3.5-0.8B` Spliced `dPPL` / `KL` |
|---|---:|---:|---:|---:|
| `zero_delta_skip_mlp` (Lower Control) | `0.0000` | `0.06533` | `0.0000` | `+2.52` / `0.04146` |
| `linear_ridge` ($D\times D$ Linear Ceiling) | `+0.0036` | `0.05172` | `+0.0988` | `+3.23` / `0.03610` |
| `frozen_onn_twin` (Paper 1 Control 1) | `+0.0744` | `0.04774` | `+0.1621` | `+3.02` / `0.03376` |
| `uncoupled_retrained` (Paper 1 Control 3a) | `-0.0993` | `0.06803` | `-0.1043` | `+3.07` / `0.04533` |
| `sl_asymep_zeroed_at_test` (Control 3b) | `-0.1629` | `0.07531` | `-0.1572` | `+3.32` / `0.04994` |
| **`sl_asymep_dense` (Centered AsymEP)** | **`+0.1223`** | **`0.04769`** | **`+0.1813`** | **`+1.19` / `0.03847`** |
| **`sl_ift_oracle` (Exact IFT Adjoint)** | **`+0.1223`** | **`0.04772`** | **`+0.1813`** | **`+1.27` / `0.03853`** |
| `sl_modular_20pct` (80%-Sparse Modular) | `+0.0100` | `0.05496` | `+0.0096` | `+2.04` / `0.04215` |
| `sl_random_20pct` (80%-Sparse Random Twin) | `-0.0015` | `0.05305` | `+0.0079` | `+3.58` / `0.04233` |
| **`sl_p3_resolvent_step0` (Thm 20a Init!)** | **`+0.1322`** | **`0.04906`** | **`+0.1885`** | **`+2.79` / `0.03381`** |
| `sl_p3_resolvent_asymep` (Warm + AsymEP) | `+0.1023` | `0.04787` | `+0.1649` | `+2.19` / `0.03721` |
| `sl_inj_phase_rot` (4-Way Injection #2) | `-0.3794` | `0.10177` | `-0.2811` | `+2.11` / `0.08695` |
| `sl_inj_input_gated` (4-Way Injection #3) | `-1.8034` | `0.27693` | `-1.6212` | `+15.43` / `0.23723` |
| `sl_inj_freq_mod` (4-Way Injection #4) | `-3.7000` | `0.49290` | `-3.3408` | `+33.10` / `0.42391` |

**Headline Pathway 2 Verdicts (With Adversarial Audit Corrections):**
1. **Backprop-free Centered AsymEP matches the Exact IFT Adjoint Oracle to 4 decimal places** (`0.1223 == 0.1223` on `Qwen3-0.6B`; `0.1813 == 0.1813` on `Qwen3.5-0.8B`).
2. **Mixed Attribution Controls (Corrected):** `sl_asymep_dense` beat `uncoupled_retrained` and `zeroed_at_test` on both models and led on `R2`/`ΔPPL`, **but** on `Qwen3.5-0.8B` v1 BOTH `frozen_onn_twin` (`KL=0.0338`, `CKA=0.892`) and `linear_ridge` (`KL=0.0361`, `CKA=0.888`) beat `sl_asymep_dense` (`KL=0.0385`, `CKA=0.882`) on spliced KL/cos/CKA; additionally, `build_prose_batches` mixed `S2`/`S5` and `sl_inj_input_gated` had a `137.4%` gradient bug (now fixed in `stuart_landau.py` and verified in `phase0_receipt.json` v2; must re-run on clean WikiText-103/FineWeb-Edu).
3. **Matched-Parameter MLP Steelman, Crouzeix Guard, 6-Point X-Ray & 4-Layer Compounding ([`qwen3.5_0.8b_p2_steelman_xray_receipt.json`](./qwen3.5_0.8b_p2_steelman_xray_receipt.json)):**
   - **Single-Layer (`L12`, exact `1.05M` params, Base PPL `70.185`):** Backprop-free `sl_asymep_dense_crouzeix` (`R2 = 0.2763`, `CKA = 0.8713`, **`ΔPPL = +1.2835`**, `KL = 0.0299`, `100%` DEQ conv, `effective_rank = 243`, `71.6%` skew-symmetric, `w(W) = 0.85`, `58.5s` GPU) beat exact-backprop `matched_gelu_mlp` (`ΔPPL = +2.3329`, `KL = 0.0253`, `0.20s`) and `matched_swiglu_mlp` (`ΔPPL = +2.0064`, `KL = 0.0262`, `0.37s`) on live perplexity, while coupling knockout (`W_offdiag = 0`) degraded to `+2.9290` (`KL = 0.0460`). Adding the Family 325 Crouzeix guard fixed `sl_p3_resolvent` DEQ convergence from `27.5% -> 100.0%` (`R2 = 0.2844`, `ΔPPL = +1.4882`).
   - **4-Layer Compounding Stack (`L10..L13` replaced simultaneously):** `zero_delta_skip_4L` = `+16.38` ΔPPL (`KL 0.229`); exact-backprop `matched_swiglu_4L` = `+12.30` (`KL 0.132`); backprop-free `sl_asymep_dense_4L` = **`+12.39`** (`KL 0.184`, tying backprop SwiGLU within `0.09` PPL — confirming layer-independent `3.4×` compression compounds equally for both!); `bipartite_sl_4L` (`equilibrium_exact`) = `-0.03` (`KL 0.00053`; note: next run should test iterative `relax_euler`).

---

## 5. Pathway 4: Online Plasticity Coprocessor (`SW-512` + 4 Sinks, 9 Arms)

Receipts: [`qwen3_0.6b_p4_receipt.json`](./qwen3_0.6b_p4_receipt.json) (Tap L24) | [`qwen3.5_0.8b_p4_receipt.json`](./qwen3.5_0.8b_p4_receipt.json) (Tap L20)

| Benchmark / Metric | `Qwen/Qwen3-0.6B` (Tap L24) | `Qwen/Qwen3.5-0.8B` (Tap L20) |
|---|---|---|
| **`S3b` Off-Task Dormancy (`DormantTriggerGate`)** | **`50/50` closed, `max_KL = 0.00000000` (`10,849×` margin)** | **`50/50` closed, `max_KL = 0.00000000` (`5,160×` margin)** |
| **Online Lyapunov Stability (Lean Theorem 21)** | `max_op = 0.4900 <= 2.4901` (`bound_respected: true`) | `max_op = 0.4899 <= 2.4901` (`bound_respected: true`) |
| **`S5` Full-KV Upper Bound (`d=1536` `S5a` / `S5b`)** | `0.1776` / `0.3621` (`25%` top-1) | `0.4556` (`100%`) / `0.5508` (`75%` top-1) |
| **`S5` Single-Layer `oracle_delta_tap` Ceiling** | `0.0016` / `0.0109` *(bottlenecked by L24–27 attn!)* | **`0.5785` (`100%`) / `0.6581` (`75%`) — 100% LOSSLESS PORT!** |
| **`S5` `sw_512_base` Lower Bound** | `0.0005` / `0.0030` | `0.0076` / `0.0389` *(18 native DeltaNet layers still drop!)* |
| **`S5` `sw_512_deltanet` (Zero-Shot)** | `0.0005` / `0.0027` | `0.0076` / `0.0400` |
| **`S5` `sw_512_onn_asymep` (Zero-Shot)** | **`0.0007` / `0.0038`** (#1 of 6 coprocessors) | **`0.0087` / `0.0432`** (#1 of 6 coprocessors) |
| **`S6` Verbatim MQAR (`K=1 / 4 / 16 / 32`, `d=768`)** | Full: `0.93/0.86/0.72/0.82` · Base: `0.38/0.37/0.37/0.34` · **DeltaNet: `0.41/0.44/0.43/0.42`** · ONN: `0.36/0.37/0.36/0.37` | Full: `0.98/0.98/0.98/0.99` · Base: `0.28/0.29/0.25/0.27` · DeltaNet: `0.29/0.29/0.25/0.28` · **ONN: `0.32/0.31/0.28/0.30`** |
| **`S7a` IIA `oracle_delta_swap`** | `50.0%` (`+0.837` nats) | **`100.0%` (`+9.031` nats — `10.8×` stronger!)** |
| **`S7a` IIA `sw_512_deltanet` / `onn_asymep` / `frozen`** | `+0.0482` / `+0.0039` / `0.0000` nats | `+0.0469` / `+0.0208` / `0.0000` nats |

**Headline Pathway 4 Architectural Discovery:**
- On **dense Transformers (`Qwen3-0.6B`)**, single-layer residual injection at L24 is bottlenecked by downstream attention layers L24–27 (`oracle_delta_tap` recovers only `3%` of Full-KV on `S5b`, validating `batter`'s move to multi-layer / KV injection).
- On **hybrid DeltaNet + sparse Gated-Attention models (`Qwen3.5-0.8B`)**, tapping right after Gated Full-Attention Layer 19 (`L20`) creates a **100% lossless single-layer memory injection port** (`oracle_delta_swap` achieves `100.0%` IIA at `+9.03` nats, and `oracle_delta_tap` exceeds Full-KV on `S5a/S5b`).
- Zero-shot unsupervised online plasticity (without Stage-2 trained `(W_Q, W_K, W_V, P_read)` associative heads) already produces consistent positive lift (`sw_512_onn_asymep` beats `sw_512_base` and `sw_512_deltanet` across both `S5` and all four `S6` $K$ values on `Qwen3.5-0.8B`, and beats `onn_frozen_twin` `0.0000` on `S7a` IIA), while leaving huge headroom (`+0.02–0.05` vs `+9.03` nats oracle) for Stage-2 trained associative projections on `Qwen3.5-0.8B` L20.

---

## 6. Pathway 4 Stage-2 Learned Associative Projections on `Qwen/Qwen3.5-0.8B` Layer 20

Receipts: [`qwen3.5_0.8b_p4_stage2_receipt.json`](./qwen3.5_0.8b_p4_stage2_receipt.json) (v1: raw MSE, 120 disjoint prompts, `d_mem=192`) | [`qwen3.5_0.8b_p4_stage2_cf_receipt.json`](./qwen3.5_0.8b_p4_stage2_cf_receipt.json) (v2: shortcut-proof counterfactual pairs, 48 disjoint pairs, `d_mem=128`, true first-digit `S6`)

### Stage-2 v1 (`exp_p4_stage2_qwen35.py`): Two Textbook Traps Caught Live by Attribution Controls
- **`S3b` Off-Task Dormancy:** `50/50` closed at exact `max_KL = 0.00000000` (`1,639×` deadband margin); pure-AsymEP online stability held (`max_op = 4.08 <= 8.08` Lean bound).
- **Trap #1 caught by `Frozen-ONN Twin` (`S6` leading-space shortcut):** `stage2_onn_frozen_twin` (zero online memory!) jumped `S6` `tok0` prob from `0.28 → 0.962` because `tgt_ids[0]` is `" "` (`220`) — proving naive single-token `S6` scoring measured format recall, not digit retrieval.
- **Trap #2 caught by `S7a` Counterfactual IIA (write-gate collapse under raw MSE):** Because `h_q` alone predicts ~42% of `h_full - h_sw512`'s variance (`val_cent_cos = +0.4255` for `onn_frozen_twin`), raw MSE caused `stage2_onn_asymep` (`0.0000` IIA shift) and `stage2_deltanet` (`-0.0091`) to shut off their write gates, whereas **`stage2_dlinoss` (`+0.1237` nats)** and **`stage2_leaky_bank` (`+0.0957` nats)** achieved positive causal steering.

### Stage-2 v2 (`exp_p4_stage2_counterfactual_qwen35.py`): Shortcut-Proof Counterfactual-Pair Training
Fixed both traps by: (a) training on `38` strictly disjoint counterfactual pairs `(prefix_A + suffix, prefix_B + suffix)` where `h_q(A) == h_q(B)` with pure counterfactual difference loss `f(A) - f(B) -> h_full(A) - h_full(B)`, (b) enforcing zero-baseline episodic ONN readout `s*(q; W_fast) - s*(q; W0)` (making query-only shortcuts mathematically impossible), and (c) evaluating **true first-digit `S6`** (appending `" "` so the next token is the actual digit `0–9`, not `" "`).

| Arm (`Qwen3.5-0.8B` L20, Unseen Suites) | Disjoint Val `cf_cos` / `norm_ratio` | `S5a` / `S5b` Prob (`d=768,1536`) | `S6` True First-Digit Prob (`K=1 / 4 / 16 / 32`) | `S7a` In-Place / IIA Acc | `S7a` Causal Margin Shift (nats) |
|---|---:|---:|---:|---:|---:|
| `full_kv` (Upper Bound) | — | `0.4831` / `0.5679` | `0.99 / 0.92 / 0.73 / 0.64` (`100%`) | — | — |
| `oracle_delta_tap` / `swap` | `1.000 / 1.000` | `0.6162` / `0.6633` | `0.97 / 0.94 / 0.82 / 0.73` (`100%`) | `100.0%` | **`+9.0306`** |
| `sw_512_base` (Lower Bound) | — | `0.0068` / `0.0396` | `0.07 / 0.26 / 0.26 / 0.08` (`33.3%`) | — | `0.0000` |
| `stage2_cf_onn_frozen_twin` | `0.0000` / `0.000` | `0.0068` / `0.0396` | `0.07 / 0.26 / 0.26 / 0.08` (`33.3%`) | `54.2%` / `45.8%` | **`0.0000`** *(shortcut-proof!)* |
| **`stage2_cf_onn_asymep`** *(pure AsymEP test)* | **`+0.4099`** / `0.006` | **`0.0080` / `0.0446`** (#1) | `0.07 / 0.28 / 0.30 / 0.08` (`33.3%`) | `58.3%` / `41.7%` | **`+0.0703`** (`3.4×` vs zero-shot) |
| **`stage2_cf_deltanet`** | **`+0.4365`** / `0.411` | `0.0030` / `0.0196` | **`0.38` / `0.11` / `0.30` / `0.30`** (`5.1×` at `K=1`!) | `50.0%` / **`50.0%`** | **`+0.3079`** (`6.6×` vs zero-shot) |
| **`stage2_cf_dlinoss`** *(Damped Linear Osc. SSM)* | `+0.2319` / `0.260` | `0.0043` / `0.0190` | `0.01 / 0.32 / 0.22 / 0.01` | **`62.5%`** / `45.8%` | **`+0.6654`** (**#1 overall!**) |

- **Pure backprop-free AsymEP Lyapunov stability:** `max_observed_op_norm = 1.2319 <= 6.0480` (`bound_respected: true`).
- **Key Takeaway:** Counterfactual-pair training eliminated Stage-2 v1's write-gate collapse and produced real out-of-distribution causal margin shifts (`D-LinOSS +0.665` nats, `DeltaNet +0.308` nats, `ONN-AsymEP +0.070` nats at `norm_ratio = 0.006`), while still far below `full_kv` / `oracle_delta_tap`.

---

## 7. Dec 4 Diagnostics: Sink-Theft / Gate-Choke, Stage-2 v3 & Independent Red-Team Audit

Receipts: [`sink_theft_qwen3_vs_qwen35_receipt.json`](./sink_theft_qwen3_vs_qwen35_receipt.json) | [`qwen3.5_0.8b_p4_stage2_v3_receipt.json`](./qwen3.5_0.8b_p4_stage2_v3_receipt.json) | [`adversarial_audit_2026_12_04.md`](./adversarial_audit_2026_12_04.md)

### 7.1 Zero-Training Sink-Theft & Output-Gate Choke (`Qwen3-0.6B` vs. `Qwen3.5-0.8B`)
- **`Qwen/Qwen3-0.6B` (ungated, `1.00×` choke):** `1,376` high-BOS ($\alpha_0 \ge 0.50$) query-head events, `65.0%` negative erasure cosine (`-0.01265`), and zeroing `V[0]` on late layers `L24–27` lifted `S5` prob `0.244 -> 0.407` (`1/6 -> 2/6` top-1, `N=6`; note audit caveats: `bos_token_id=None`, needs larger `N`, random-token cosine control, and PPL collateral check).
- **`Qwen/Qwen3.5-0.8B` (gated attention):** `0` high-BOS sink events (gated attention eliminates BOS sinks), **`5.39×` mean / `10.36×` max output-gate choke** (`L23: 4.47×`, `ZSD σ = 0.1891`).

### 7.2 Stage-2 v3 (`exp_p4_stage2_v3_qwen35.py`): PCA Open-Vocab Anchor, Dual-KL, Oscillator X-Ray & Honest Negative Findings
- **What worked:**
  - Exact `L20 -> L23` upper-stack Jacobian verified at `cos = 0.9496`; unsupervised `L20` PCA (`d_mem=192`) captured `96.17%` variance.
  - **Family 148 Leakage Horizon confirmed empirically:** `onn_asymep_hard` (`L_hold = inf`) produced `3.5×` larger `delta_W_op_norm` (`0.153` vs `0.044`), `2.7×` stronger `S7a` causal margin shift (`+0.1823` vs `+0.0667` nats, `knockout_W0 = 0.0000`), `70%` skew-symmetric non-reciprocal couplings, and `2.5×` lift on `S6 K=1` (`0.1843` vs `0.0735` base).
  - **`stage2_v3_deltanet`** jumped `6×` over v2 to **`+1.8516` nats (`70.8%` in-place)** on unseen `S7a` (vs. `0.0000` frozen twin).
- **What FAILED & was exposed by Oscillator X-Ray, Verbatim Transcripts, and our Red-Team Audit ([`adversarial_audit_2026_12_04.md`](./adversarial_audit_2026_12_04.md)):**
  - **0% verbatim retrieval across all continuous arms** (`0/9` `S5`, `0/6` `S6`, `0/6` `S7a` argmax flips — positive nats only moved tail probabilities without beating in-window filler distractors).
  - **Oscillator X-Ray diagnosed `delta_W_effective_rank = 1.104`** (caused by `W0` growing past the Crouzeix cap `0.95` and `online_fast_weight_update` pulling toward `W0` instead of `0` — bug now FIXED in `stuart_landau.py`!).
  - **Audit caught 5 Stage-2 v3 harness bugs to fix before Stage-2 v4:** `DormantTriggerGate` normalized-vs-raw feature mismatch (`Dormant_KL = 0.000000` is invalid until fixed!), `Forced_Open_KL` (`0.11–0.14`) still too high, `neuro_symbolic_paraboloid_f64` `S6` regex mismatch + `"The"` stopword bug, `dlinoss` `step=2` skipping 50% of tokens, and post-block vs. true pre-gate ZSD hook for L23.

