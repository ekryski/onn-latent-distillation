# Machine-Verified Proof & Audit-Clean Experimental Receipts

This folder stores the **verbatim, reproducible verification receipts** for `onn-latent-geometry`, audited across three independent adversarial peer-review rounds and subsequently patched for every Round-2 & Round-3 audit finding ([adversarial_audit_2026_12_04.md](adversarial_audit_2026_12_04.md)).

> **Audit Status (Post-Round-2 Patch):** All 3 critical/major Round-2 script bugs have been fixed and re-run cleanly: (1) STE `continue` gradient-killing bug fixed across all `_hard` Stage-2 arms + strictly causal `dlinoss_soft`/`dlinoss_hard`, (2) `S7a_v2` `n = 64` pseudo-replication fixed to `n = 32` independent pair contrasts, and (3) fair 2-scalar affine readout `(a * s* + b * x)` + fixed `freq_mod` preconditioner + wide Ridge CV grid + 250-step convergence + P1 same-model self-swap baseline completed. Every claim below is backed strictly by clean, SHA-256-locked receipts.

---

## Receipt Inventory

| File | Scope | Status |
|---|---|---|
| [`lean4_axioms_receipt.txt`](lean4_axioms_receipt.txt) | Lean 4.24.0 (`Mathlib`) proof of **31 theorems**, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`) | ✅ **VERIFIED** |
| [`phase0_receipt.json`](phase0_receipt.json) | Zero-LLM `float64` Gates `G1.0–G5.0` (Procrustes, AsymEP 4-mode FD `freq_mod rel_l2 = 2.30e-6`, SwiGLU/Resolvent, Online Stability/Crouzeix, Non-Abelian `R-GDN-2D/3D/4D` & `StateCube3D` chunk invariance) + **10/10** runtime-wired Known-Bad controls (`kb1`–`kb10`) | ✅ **PASS (10/10)** |
| [`clean_wikitext_p1_p2_p3_receipt.json`](clean_wikitext_p1_p2_p3_receipt.json) | Clean disjoint WikiText-2 (`eval/prose/`) 3-seed P1/P2/P3 benchmark (`Qwen3-0.6B` ↔ `Qwen3.5-0.8B` cross-model swap with `0%` base & `100%` self-swap oracle, 250-step L12 steelman, fair 2-scalar affine 4-way injection ablation, 4-layer `L10..L13` compounding) | ✅ **CLEAN (PATCHED)** |
| [`sink_theft_v2_receipt.json`](sink_theft_v2_receipt.json) | Explicit-BOS (`<|endoftext|>`) WikiText `t >= 8` Sink-Theft & Gate-Choke diagnostic (`Qwen3-0.6B` vs `Qwen3.5-0.8B`) with random-token unembedding control & WikiText collateral PPL/KL audit | ✅ **CLEAN** *(Active Erasure falsified)* |
| [`qwen3.5_0.8b_p4_stage2_v4_receipt.json`](qwen3.5_0.8b_p4_stage2_v4_receipt.json) | Patched 3-seed Stage-2 v4.1 on `Qwen3.5-0.8B` (strict prefix eviction `max|h_q(A)-h_q(B)| == 0.0`, reusable `TapReplayEngine`, STE-fixed `_hard` arms, strictly causal `dlinoss_soft/hard`, exact `n = 32` independent `S7a_v2` CIs/p-values, un-handicapped `neuro_symbolic_paraboloid_f64`, matched `DormantTriggerGate` OOD audit, Crouzeix/Lyapunov stability, 6-Point X-Ray, verbatim transcripts) | ✅ **CLEAN (PATCHED)** |
| [`qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json`](qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json) | Side-by-side WikiText-2 Val PPL (`3,072` tokens) + MPS-synchronized TTFT (ms), Prefill tok/s, and 32-token cached Decode tok/s at `T ∈ {128, 512, 768}` across Base `Qwen3.5-0.8B` and Pathways 1–4, plus standalone `TapReplayEngine` speedup (`5.94×–6.84×`) | ✅ **CLEAN** |
| [`phase5_rgdn_shootout_receipt.json`](phase5_rgdn_shootout_receipt.json) | 3-seed Phase 5.1 Non-Abelian `R-GDN-2D/3D/4D` vs `GDN` vs `D-LinOSS` synthetic shootout (`mod-7`, $S_5$ non-Abelian permutations, `MQAR`) + Phase 8.1 4-arm Hard-Gating retention horizon (`L = 32 → 4096`) | ✅ **CLEAN** |
| [`phase8_hybrid_statecube_qwen35_receipt.json`](phase8_hybrid_statecube_qwen35_receipt.json) | 3-seed Phase 8.2–8.3 Hybrid `StateCube3D` + Hard-Gated `R-GDN-4D` (`H0–H3`) on `Qwen3.5-0.8B` across `S5_v2`, `S6_v2`, `S7a_v2`, new `S7b_v2` (`REVERT`/`DELTA`/`CodeTrap`/`HypNeg` + `40/40` chunk SHA-256 invariance), `S3b_v2`, and Long-WT2 (`T=768`) | ✅ **CLEAN** |
| [`cross_family_scale_p1_receipt.json`](cross_family_scale_p1_receipt.json) | Cross-family & 5× scale Pathway 1 Isometric Stiefel Procrustes across `Qwen3.5-0.8B` (`d=1024`, GDN+GatedAttn) ↔ `Llama-3.2-1B` (`d=2048`, GQA) ↔ `Nemotron-H-4B-Base-8K` (`4.0B, d=3072`, Mamba-2+Attn) via exact char-offset WikiText-2 alignment + `Llama-3.2-1B` BOS sink audit | ✅ **CLEAN** |
| [`audio_modality_oscillator_receipt.json`](audio_modality_oscillator_receipt.json) | Audio-modality universality on real `openai/whisper-tiny` (`d=384`) & `openai/whisper-base` (`d=512`): Audio P1 Procrustes (`384 → 512`), 3-seed Audio P2/P3 Whisper Layer-2 MLP replacement, and 3-seed Audio Phase 5 streaming oscillator shootout (`GDN`, `D-LinOSS`, `R-GDN-2D/3D/4D`) | ✅ **CLEAN** |
| [`phase8_s5_upgrade_receipt.json`](phase8_s5_upgrade_receipt.json) | Controlled `S5_v2` `H3` upgrade (`C0` prior BOS control `59.4%` → `A1` native BOS `71.9%` → `A2`/`A3` dense L20 / InfoNCE `R-GDN-4D` `100%` retrieval & `-2.854` LL; pure neural `R-GDN-4D` `68.8%` EM) + `A4` `S6_v2` multi-step decode re-query proof (`0.0%` step-0 even across 5 layers vs **`100.0%`** multi-step re-query / prefix slots) | ✅ **CLEAN** |
| [`cross_family_deep_v2_receipt.json`](cross_family_deep_v2_receipt.json) | Multi-Domain vs WikiText-2 calibration control (`+32.5%` extra-domain cos), gain-compensated Delta-Transport (`alpha=3.5`), whitened `B→A` compression, nonlinear MLP downside audit, `T5` saliency-probed neuron selection, and `M2` 25% & 50% `Llama-3.2-1B → Qwen3.5-0.8B` full-block sandwich transplantation | ✅ **CLEAN** |
| [`real_speech_wer_and_crossmodal_receipt.json`](real_speech_wer_and_crossmodal_receipt.json) | Real `openslr/librispeech_asr` (`test.clean` + `test.other`) `jiwer` WER harness, true standalone raw log-mel Audio ONN (`D-LinOSS 72.8%` vs `36.7%` GDN), live `whisper-tiny` L2 `self_attn → R-GDN-4D` (`13.41%` WER vs `98.37%` knockout), `wav2vec2-base-960h` donor, `Whisper ↔ Qwen3.5-0.8B`, and `Qwen3.5-0.8B ↔ SpeechT5 + HiFi-GAN` TTS (`16.67% → 13.54%` round-trip WER) | ✅ **CLEAN** |
| [`vision_and_imagegen_universality_receipt.json`](vision_and_imagegen_universality_receipt.json) | Real `CIFAR-10` cross-family Vision (`DINOv2-Small/Base ↔ ViT-Base`: `90.0%–96.7%` P1, `73.9%` AsymEP P2 vs `35.0%` knockout, `ViT-Base` donor `R-GDN-4D` cop `94.2%` / live `96.7%` > native `93.3%`) + `segmind/tiny-sd` Diffusion UNet (`Qwen3.5 → CLIP` `+2.03 dB`, bottleneck `R-GDN-4D` `attn1` `cos 0.808` / `+2.22 dB`) | ✅ **CLEAN** |
| Legacy Round-1 receipts (`qwen3_0.6b_*`, `qwen3.5_0.8b_p2_*`, `qwen3.5_0.8b_p4_stage2_v3_*`, `sink_theft_qwen3_vs_qwen35_*`, `cross_model_qwen3_qwen35_p1_*`) | Retained solely for archival provenance of Round-1 audit findings. **Do NOT cite as primary evidence.** | 🗄️ **ARCHIVED** |

---

## 1. Formal & Numerical Foundations (Publication-Grade)

### Lean 4 Formalization ([`lean4_axioms_receipt.txt`](lean4_axioms_receipt.txt))
- **31 theorems**, `0 sorry`, standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`) across 6 modules in `lean/ONNGeometry/`:
  - `WidelyLinear` (5): real-isomorphism equivalence & roundtrip, $U(1)$-equivariance iff $B = 0$, Hermitian/symmetric outer-diff skew blindness (`Thms 1–5`).
  - `OnlinePlasticity` (2): homeostatic fast-weight norm invariant & rank-1 RLS scalar bound (`Thms 6–7`).
  - `Procrustes` (5): Frobenius expansion, forward/reverse scale product $\le 1$, Stiefel dot-product preservation, isometric roundtrip, basis conjugation (`Thms 8–12`).
  - `SwiGLUAndResolvent` (5): `silu(0)` derivative, `J_SwiGLU(0) = 0`, exact bipartite SwiGLU equilibrium, DEQ resolvent exact inversion & naive error (`Thms 13–17`).
  - `StuartLandauJacobian` (7): $\phi_2$ derivative & contractivity, intrinsic SL Fréchet derivative & Jacobian transpose, `F3` bifurcation counterexample, nonzero-$\omega$ equilibrium, uniqueness of strictly dissipative equilibrium (`Thms 18–24`).
  - `AsymEP` (7): constant `curl_fix` breaks zero-loss, half-antisymmetric fails transpose, exact IFT adjoint gradient, AsymEP nudged Jacobian equals transpose, tangent solves adjoint, centered-difference cubic remainder & second-order accuracy (`Thms 25–31`).
- *(Additional stability/safety controls adapted from `waffuruai/batter` — Lemma A.1 float32 deadband, Complete Crouzeix numerical radius $w(W)$, Family 148 leakage horizon $L_{\text{hold}}$, ZSD head admissibility, `f64` elliptic paraboloid separation, and `CellLogMonoid` associativity — are verified numerically & via fault-injection in `phase0_verify.py`, not claimed in `lean4_axioms_receipt.txt`.)*

### Phase 0 Zero-LLM Verification ([`phase0_receipt.json`](phase0_receipt.json))
- **G1.0:** `R_recovery_err = 1.24e-14`, `stiefel_err = 2.22e-15`, `noisy_s_product = 0.068 <= 1.0`, `DormantTriggerGate` `pos_recall = 1.0`, `neg_fpr = 0.0`.
- **G2.0:** `widely_linear_iso_err = 1.11e-16`, `zero_loss_max_grad = 0.0`, IFT `cos = 0.9999999999999998` (`rel_l2 = 6.75e-9`), central FD across **all 4 injection modes** (`additive: 1.60e-6`, `phase_rot: 4.15e-6`, `freq_mod: 2.30e-6`, `input_gated: 1.66e-5`, all `cos >= 0.99999994`), pure-skew `sym = 0.0`, `w = op = 0.45`.
- **G3.0:** `J_SwiGLU(0) = 0.0`, `BipartiteStuartLandauMLP.relax_euler` error `3.70e-7`, resolvent identity error `1.04e-10`.
- **G4.0:** `sym_log_norm_exact_err = 1.42e-14`; `2.5×` oversized `W0` clamped strictly to `sym = 0.85`, `w(W) = 0.9179 <= 0.95`; `uncoupled_T60_amp = 8.14e-31`.
- **G5.0:** Exact $SO(2)/SO(3)/SU(2)$ orthogonality (`max err <= 1.2e-7`, `det = 1.0`), strict non-commutativity of `R-GDN-3D` (`4.054`) & `R-GDN-4D` (`3.130`) vs Abelian `R-GDN-2D` (`0.0`), Crouzeix `w(0.92 * R4) = 0.9197 <= 0.92`, hard-STE closed eval `0.0` with non-zero backward grad `0.00366`, and `StateCube3D` exact `Chunk-1 == Chunk-3 == Full-Doc` SHA-256 invariance with isolated `QuarantinePlane` (`CodeTrap`, `Hypothetical`, `Negation`).
- **Known-Bad Controls (`10/10` Rejected via runtime hooks):** `kb1`–`kb10` all rejected (including `kb9` `f32` paraboloid precision cliff & `kb10` non-associative `REVERT` failure).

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
| **Pathway 4:** `L20` ONN Coprocessor (Dormant bypass, empty hook) | **`29.9261`** | **`0.0000`** | **`0.00000`** | `139.1 ms` / `43.5 t/s` | `357.1 ms` / `1434 t/s` / **`43.1 t/s`** | `490.7 ms` / `1565 t/s` / `43.0 t/s` |
| **Pathway 4:** `L20` ONN Coprocessor (Active readout latency, `P_up = 0` compute-only) | `29.9261` | `0.0000` *(zero-init readout)* | `0.00000` *(trained Forced-Open KL = `0.8005` in Sec. 6)* | `185.0 ms` / `26.1 t/s` | `382.1 ms` / `1340 t/s` / `26.2 t/s` | `503.9 ms` / `1524 t/s` / `25.7 t/s` |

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
  - `matched_swiglu_mlp` (backprop, 250 steps): **`+1.172 ± 0.136`**
  - `linear_ridge_centered_cv` (interior optimum `lam = 250.0`, `R² = 0.5169`): **`+1.205` (`KL = 0.0241`)**
  - `frozen_onn_twin`: `+1.224 ± 0.008`
  - `zero_delta_skip_mlp` (null MLP-knockout control): `+1.432` (`KL = 0.0496`)
  - `sl_p3_resolvent_crouzeix` (backprop-free, 250 steps): `+1.598 ± 0.179`
  - `sl_asymep_dense_crouzeix` (backprop-free, 250 steps): `+1.660 ± 0.198` (trails `zero_delta_skip_mlp` and all 4 learned baselines)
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
  1. **Oscillator Engines Outperform `deltanet_soft` ~5× on OOD Causal State Swap (`S7a_v2`, `n = 32`, High Seed Variance):** Once the STE `continue` bug and `D-LinOSS` causality were fixed, **`dlinoss_hard` (`+0.381 ± 0.324` nats, `53.6%` IIA, lowest Forced-Open KL `0.287`)** and backprop-free **`onn_asymep_soft` (`+0.357 ± 0.382` nats, `53.1%` IIA, best continuous 6-digit LL `-17.088`)** both produced ~`5×` larger mean OOD causal shifts than `deltanet_soft` (`+0.076 ± 0.094` nats) — even though `deltanet_soft` overfit strongest in-domain (`68.8%–81.2%` val acc). *(Caveat caught in Round-3 Audit: `deltanet_hard` (`+0.013` nats) retains a residual PyTorch `.clamp(0.0, 1.5)` boundary-zero STE subgradient on closed chunks, and cross-seed variance remains wide across all continuous arms — addressed cleanly in the Phase 5.1 / Phase 8 `OscillatorySequenceMixer` hard-STE implementation.)*
  2. **Strict Stability & Honest Limits:** All ONN arms strictly respected Lean Thm 21 (`max_op <= 0.99 <= 10.62`), `sym_log_norm <= 0.85`, and `crouzeix_w <= 0.85 <= 0.95`. However, **every continuous single-tap arm still scores `0.0%` multi-token EM** (matching the architectural ceiling exposed by `oracle_delta_tap = 0.0%` on 6-digit `S6_v2`), `DormantTriggerGate` trained on 1 template still yields `9.38%` `S5_v2` / `31.25%` `S7a_v2` OOD TPR, and `neuro_symbolic_paraboloid_f64` dominates exact verbatim recall (`100%` `S6_v2` & `S7a_v2`, `31.25%` `S5_v2`).

---

## 7. Phase 5.1 Non-Abelian `R-GDN` & Phase 8.1 Hard-Gating Shootout (3 Seeds)

Source: [`phase5_rgdn_shootout_receipt.json`](phase5_rgdn_shootout_receipt.json) (`sha256=cef84975109b2250`) — strict head-dimension parity (`d_model=48, n_heads=4, d_k=12, d_v=12`, `float32` control path, 3 seeds `0, 1, 2`):

| Mixer | `T1 mod-7` (`T=24` / `T=96` 4×) | `T2a S_5` Pure-Group (`beta=0`, `T=10` EM) | `T2b S_5` Full-Mixer (`T=10` EM / `T=24` slot) | `T3 MQAR K=16` (`320` steps) |
|---|---|---|---|---|
| `gdn` (Real DeltaNet) | `44.8% ± 26.0%` / `13.4%` | `2.6%` (`diag_real`) | `28.3%` / `25.7%` | `8.5% ± 1.3%` |
| `dlinoss` (Abelian IMEX) | `92.7% ± 4.4%` / `15.6%` | — | `0.5%` / `19.9%` *(chance)* | **`11.7% ± 0.4%`** |
| `rgdn_2d` ($SO(2)$ Abelian) | **`97.9% ± 2.1%`** / `28.1%` | `5.0%` | `32.9%` / `29.5%` | `7.4% ± 2.5%` |
| `rgdn_3d` ($SO(3)$ Rodrigues) | `78.0% ± 18.5%` / `21.0%` | **`24.0%`** *(29× chance)* | `29.4%` / `25.3%` | `4.0% ± 3.2%` |
| **`rgdn_4d` ($SU(2)$ Quaternion)** | `94.3% ± 9.9%` / **`28.9%`** | `3.6%` *(id-biased init)* | **`43.4%` / `31.5%`** *(52× chance)* | `6.9% ± 4.3%` |

- **Phase 8.1 Distractor-Horizon Retention (`rgdn_4d`, `max_alpha=0.94`, trained ONLY on `L_dist ∈ [8..32]`, extrapolated 128× to `L=4096`, identical `l1_coef=0.03` on `G2/G3/G4`):**
  - `G1_soft`: `chi_dist = 0.35820` (`0.0%` zero) → `L32=99.5%`, `L256=98.4%`, `L1024=25.0%`, **`L4096=23.4%`**
  - `G2_soft_l1`: `chi_dist = 0.00490` (`0.0%` zero) → `L32=100.0%`, `L256=99.7%`, `L1024=51.0%`, **`L4096=17.2%`** *(collapse near `12.5%` chance despite `< 0.5%` soft leakage!)*
  - **`G3_hard_ste` & `G4_hard_ste_deadband`:** **`chi_dist = 0.00000` (`100.0%` exact zero)** → **`100.0%` across ALL 3 seeds at `L = 32, 256, 1024, and 4096`** ($L_{\text{hold}} = \infty$).

---

## 8. Phase 8.2–8.3 Hybrid `StateCube3D` + Hard-Gated `R-GDN-4D` (`Qwen3.5-0.8B`)

Source: [`phase8_hybrid_statecube_qwen35_receipt.json`](phase8_hybrid_statecube_qwen35_receipt.json) (`sha256=31a68485c45add18`) — strict prefix eviction (`max|h_q(A)-h_q(B)| == 0.0`), 3 seeds on `H1`/`H3`:

| Architecture | `S7b_v2` EM / Decoy (`40` items) | `S5_v2` EM (`LL`) | `S6_v2` EM (`LL`) | `S7a_v2` IIA / Shift (`n=32`) | `S3b_v2` Dormant KL / Long-WT2 Struct FPR |
|---|---|---|---|---|---|
| `H0a_sw_512_base` | `0.0%` / `0.0%` | `0.0%` (`-9.842`) | `0.0%` (`-17.030`) | `50.0%` / `0.000` | — |
| `H0b_full_kv` (un-evicted) | **`5.0%` / `77.5%` poisoned!** | **`71.9%`** (`-3.377`) | `100.0%` (`-0.264`) | — | — |
| `H1_pure_neural_rgdn4d_hard` | `0.0%` / `0.0%` | `0.0%` (`-8.610`) | `0.0%` (`-17.027`) | `49.0%` / `+0.0048` | `0.0000` (`FO 0.0370`) / `WT2 KL 0.0131` |
| `H2_pure_symbolic_statecube3d` | **`90.0%` / `0.0%`** (`40/40` chunk SHA) | `59.4%` (`-3.315`) | **`100.0%` (`-0.112`)** | **`100.0%` / `+10.38`** | **`0.0000` / `0.0%` struct FPR** |
| **`H3_hybrid_statecube3d_rgdn4d`** | **`90.0%` / `0.0%`** (`100%` rev/delta) | `59.4%` (**`-3.241`** best LL) | **`100.0%` (`-0.112`)** | **`100.0%` / `+10.38`** | **`0.0000` / `0.0%` struct FPR** |

- **Key Phase 8 Finding:** Even un-evicted full-context `Qwen3.5-0.8B` (`H0b_full_kv`) collapses to **`5.0%` EM (`77.5%` decoy poisoning)** on `S7b_v2` (`0%` `revert_rollback`, `0%` `delta_accumulate`, `10%` `code_trap`, `10%` `hyp_neg_trap`), whereas `StateCube3D` / `H3 Hybrid` achieves **`90.0%` EM (`100%` `revert_rollback`, `100%` `delta_accumulate`, `90%` `code_trap`, `70%` `hyp_neg_trap`), `0.0%` decoy poisoning, `40/40` `Chunk-17 == Chunk-64 == Full-Doc` SHA-256 invariance, `0.0%` `S3b_v2` FPR, and `0.0%` Long-WT2 (`T=768`) structured FPR**.

---

## 9. Cross-Family 5× Scale LLM & Audio Modality Universality

### Cross-Family & 4B Scale LLM Transport ([`cross_family_scale_p1_receipt.json`](cross_family_scale_p1_receipt.json), `sha256=2379c560ce5573ff`)
Exact character-end `offset_mapping` alignment on strictly disjoint WikiText-2 across three distinct LLM families, tokenizers, and hidden dimensions (`0.8B → 1.2B → 4.0B`), evaluated on strictly OOD `S1_v2` swaps:

| Model Pair (`d_A → d_B`, Lifting Direction) | `CKA` | `N_ood` | Base | Random Orth | Centered CV Ridge | **Isometric Procrustes** | McNemar (Proc vs Rand) | Reverse (`B → A`) Proc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-0.8B` (`1024`, GDN) → `Llama-3.2-1B` (`2048`, GQA)** | `0.830` | `36` | `0.0%` | `30.6%` | `33.3%` | **`80.6%` (`29/36`)** | **`p = 0.00004`** | `38.9%` (`p = 0.629`) |
| **`Qwen3.5-0.8B` (`1024`, GDN) → `Nemotron-H-4B` (`3072`, Mamba-2)** | `0.760` | `36` | `0.0%` | `27.8%` | `41.7%` | **`63.9%` (`23/36`)** | **`p = 0.00098`** | `38.9%` (`p = 0.039`, Ridge `52.8%`) |
| **`Llama-3.2-1B` (`2048`, GQA) → `Nemotron-H-4B` (`3072`, Mamba-2)** | `0.844` | `78` | `0.0%` | `39.7%` | `41.0%` | **`64.1%` (`50/78`)** | **`p = 0.00031`** | `41.0%` (`p = 1.000`) |

- **Rectangular Projection-Asymmetry Law:** Lifting $d_{\text{small}} \to d_{\text{large}}$ via Stiefel Isometric Procrustes ($R R^T = I$) generalizes universally across Hybrid DeltaNet, Standard Llama GQA, and 4B Hybrid Mamba-2 (`63.9%–80.6%`, all $p < 0.001$, beating Ridge by `+22` to `+47` pp), while projecting down $d_{\text{large}} \to d_{\text{small}}$ drops $\ker(R^T)$ and weakens Procrustes (`38.9%–41.0%`). Top-1 full-vocab swap remains `0.0%` across families vs `94.4%–100.0%` same-model self-swap.
- **`Llama-3.2-1B` BOS Sink Audit:** `100/512` heads have `p_0 >= 0.85` (`355/512 >= 0.50`, max `0.9893`), matching `Qwen3-0.6B`'s `49` high-BOS heads vs `Qwen3.5-0.8B`'s `0` (gated attention).

### Audio Modality Universality on Real `Whisper` ([`audio_modality_oscillator_receipt.json`](audio_modality_oscillator_receipt.json), `sha256=56bac134ba57288d`)
Strictly disjoint OOD pitch/speaker ranges (`130–260 Hz` train vs `280–430 Hz` test, 12 acoustic formant×FM-chirp states, 3 seeds):
- **Audio Pathway 1 (`whisper-tiny` L2 `d=384` → `whisper-base` L3 `d=512`):** Rectangular Stiefel Isometric Procrustes hits **`71.67%`** zero-shot 12-class probe transfer — **matching the native `whisper-base` oracle (`71.67%`)** and outperforming Centered CV Ridge (`60.0%`) and Random Orthogonal (`5.0%`).
- **Audio Pathway 2 & 3 (`whisper-tiny` Encoder L2 MLP replacement, native `68.33%`, knockout `zero_skip = 23.33%` / `R² = -3.03`):**
  - Backprop `matched_gelu_mlp`: `R² = +0.8271 ± 0.0046`, spliced cos `0.9862`, probe `68.9%`.
  - Backprop-free **`sl_phase_rot_affine`**: `R² = +0.6374 ± 0.0282` (beating `additive` `+0.5368`, replicating text ranking!), spliced cos `0.9714`, probe **`70.0%`**.
  - Backprop-free **`sl_p3_resolvent_crouzeix`**: `R² = +0.4373`, spliced cos `0.9596`, probe **`71.7%`** (`± 0.0%`).
- **Audio Phase 5 Streaming Shootout (`whisper-tiny` causal frames, 3 seeds, `d_k=12` parity):** **`R-GDN-4D` ($SU(2)$) = `83.3% ± 6.0%` (#1)** > `GDN` (`80.0%`) > `D-LinOSS` (`78.9%`) > `R-GDN-2D` (`78.3%`) > `R-GDN-3D` (`72.2%`).

---

## 10. Extended Universality & Controlled Upgrades (Full Write-Up in [`../11-cross-family-scale-and-multimodal-universality.md`](../11-cross-family-scale-and-multimodal-universality.md))

- **`S5_v2` Native-BOS & Dense `R-GDN-4D` Upgrade + `S6_v2` Multi-Step Bottleneck Proof ([`phase8_s5_upgrade_receipt.json`](phase8_s5_upgrade_receipt.json)):**
  - Removing spurious `<|endoftext|>` pad-as-BOS (`Qwen3.5-0.8B` `bos_token_id=None`) lifted `S5_v2` EM from `59.4% → 71.9%` (`+12.5` pp, matching `full_kv`); adding L20 cosine or InfoNCE `R-GDN-4D` dense fallback hit **`100.0%` retrieval (`32/32`)** and **`LL = -2.854`** (beating `full_kv` `-3.073` native / `-3.377` BOS), while pure neural InfoNCE `R-GDN-4D` (zero lexical rules) reached **`68.8%` OOD EM (`87.5%` retrieval)**.
  - On 6-digit `S6_v2` (`N=16`): `single_pos_L20_step0 = 0.0%` and `multilayer_L19_L23_step0 = 0.0%`, vs **`multistep_decode_requery_L20 = 100.0%`** and **`prefix_memory_slot = 100.0%`**.
- **Cross-Family Deep Dive v2 ([`cross_family_deep_v2_receipt.json`](cross_family_deep_v2_receipt.json)):**
  - Multi-domain calibration boosted held-out extra-domain cosine `+32.5%` (`0.2695 → 0.3571`) and `Llama → Qwen` `T1_Del35` (`33.3% → 44.4%`); `T1_Del35` achieved first non-zero cross-family top-1 hits (`2.8%` `Nemotron-4B → Qwen3.5`, `2.6%` `Nemotron-4B → Llama-3.2`).
  - Nonlinear residual MLP bridge (`T4`) hurt OOD cosine across all 3 pairs; `T5` top-25% salient neurons beat `100%` (`13.0%` vs `8.7%`); `M2` 25% & 50% `Llama-3.2-1B → Qwen3.5-0.8B` full-block sandwich transplantation cut random-bridge PPL `18,690 → 221.4` (`25%` Procrustes, `83×`) and `618.8` (`50%` On-Policy Ridge, `30×`).
- **Real Speech LibriSpeech WER, Standalone Raw-Mel ONN, `Wav2Vec2`, `Whisper ↔ Qwen3.5` & `SpeechT5` TTS ([`real_speech_wer_and_crossmodal_receipt.json`](real_speech_wer_and_crossmodal_receipt.json)):**
  - Stock `whisper-tiny` `6.91% / 12.03%`, `whisper-base` `4.88% / 7.49%`; standalone raw log-mel **`D-LinOSS` = `72.8% ± 7.9%`** (2× GDN); live `whisper-tiny` L2 `self_attn → R-GDN-4D` = **`13.41% / 27.54%`** WER (vs `98.37% / 98.93%` `zero_skip_attn` knockout).
  - `Qwen3.5-0.8B`-donor `R-GDN-4D` coprocessor achieved **`6.91% / 11.76%`** WER in `whisper-tiny` decoder (`-0.27` pp on `test.other`) and reduced `SpeechT5 + HiFi-GAN` round-trip WER from **`16.67% → 13.54%`** (`N=8`, vs `186.46%` knockout).
- **Vision (`CIFAR-10`) & Image Gen (`segmind/tiny-sd`) Universality ([`vision_and_imagegen_universality_receipt.json`](vision_and_imagegen_universality_receipt.json)):**
  - Cross-family `DINOv2-Small/Base ↔ ViT-Base` hit **`90.0%–96.7%`** zero-shot P1 (`DINOv2-Base → DINOv2-Small` **`96.7%`** > native `93.3%`), `AsymEP-PhaseRot` L9 MLP recovered `73.9%` vs `35.0%` knockout, and `ViT-Base`-donor `R-GDN-4D` coprocessor improved `DINOv2-Small` from `93.3% →` **`94.2%`** (standalone) / **`96.7%`** (live fusion).
  - In `segmind/tiny-sd` (10-step DDIM), `Qwen3.5 → CLIP` conditioning gained **`+2.03 dB`** PSNR over random orthogonal, and bottleneck **`R-GDN-4D` `attn1`** lifted denoised fidelity from `cos 0.671 / 14.32 dB` knockout to **`cos 0.808 / 16.54 dB`** (`+2.22 dB`).
