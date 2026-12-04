# ONN Latent Geometry — Critical Audit & Validation Suite

A rigorous technical audit and staged empirical validation plan for bridging **Complex Stuart-Landau Oscillatory Neural Networks (ONNs)** with pretrained LLMs via **Asymmetric Equilibrium Propagation (AsymEP)**, **Deep Equilibrium (DEQ) root-finding**, and **Orthogonal Procrustes alignment ("Plato's Key")**.

**Source Note Audited:** [ONN latent geometry.md](./ONN%20latent%20geometry.md)

---

## Document Index

| File | Scope | Key Focus |
|---|---|---|
| [00-critical-review-and-fixes.md](./00-critical-review-and-fixes.md) | **Master Technical Audit** | All **18 identified flaws** (5 fatal, 5 critical, 4 high, 4 moderate), exact mathematical fixes, and the corrected `RealWidelyLinearStuartLandau` PyTorch core. |
| [01-lean4-formal-verification-plan.md](./01-lean4-formal-verification-plan.md) | **Lean 4 Proof Plan** | 6 Mathlib4 modules (**21 theorems & counterexamples**, Gates `L1`–`L4`) formally certifying the algebra, Jacobians, centered AsymEP, Procrustes, SwiGLU/resolvent, and infinite-horizon online stability. |
| [02-batter-comparison-and-synthesis.md](./02-batter-comparison-and-synthesis.md) | **`batter` Comparison & Synthesis** | Side-by-side analysis of `waffuruai/batter` (`Egg Bus v2.1` + `Egg-Timer V13` + ZSD `PreGate` + `DormantTriggerGate`) vs. Pathway 4, pros/cons, and cross-pollination plan. |
| [03-oscillator-models-and-prior-evidence.md](./03-oscillator-models-and-prior-evidence.md) | **Oscillator Models & Prior Audit** | Findings from `ekryski/oscillator-research` (Paper 1 Evidence Audit + Paper 2 Untrained Reservoirs), 5 mandatory attribution controls, injection/sparsity ablations, and 6-model physics ladder (`Stuart–Landau`, `D-LinOSS`, Triadic/Bipartite, Inertial/`coRNN`, Delay-Coupled, Winfree). |
| [04-eval-protocol-and-prompt-suites.md](./04-eval-protocol-and-prompt-suites.md) | **Eval Protocol & Prompt Suites** | Complete evaluation methodology (`-Base` checkpoints, 5 eval axes, 3 seeds, 6 known-bad fault checks, JSON receipt spec) and concrete prompt suites `S0`–`S7` with exact templates and filtering rules. |
| [ONN latent geometry.md](./ONN%20latent%20geometry.md) | **Original Source Note** | Unmodified source note audited in `00-critical-review-and-fixes.md`. |
| [src/onn_geometry/](./src/onn_geometry/) | **Phase 0 PyTorch Core & Verifier** | Corrected `RealWidelyLinearStuartLandau`, Stiefel/isometric `ProcrustesBridge`, `DormantTriggerGate`, `BipartiteStuartLandauMLP`, alternative physics models (`DLinOSS`, Triadic, Inertial, Delay, Leaky-Integrator, DeltaNet), and `phase0_verify.py` (Gates `G1.0`–`G4.0` + 6 known-bad controls). |
| [eval/README.md](./eval/README.md) | **Locked Eval Suites & Receipts** | Deterministic JSONL generator for `S1`–`S7` + `--include-hf` hooks, SHA-256 `manifest.json`, and `OnnEvalReceipt` validator. |
| [lean/README.md](./lean/README.md) | **Lean 4 Lake Project** | **100% kernel-checked (`0 sorry`, 31 theorems across Gates `L1`–`L4`)** on Lean `v4.36.0` + Mathlib4 `v4.36.0`; axiom receipt in [`proofs/lean4_axioms_receipt.txt`](./proofs/lean4_axioms_receipt.txt). |
| [proofs/README.md](./proofs/README.md) | **Verified Results Scorecard** | Complete Tier 1 (Lean 4), Tier 2 (Phase 0), and Tier 3 (`Qwen3-0.6B`, `Qwen3.5-0.8B`, and cross-model Procrustes swap) empirical receipts and verdicts across Pathways 1–4. |
| [pathway-1-procrustes-geometric-bridge.md](./pathway-1-procrustes-geometric-bridge.md) | **Pathway 1: Geometric Bridge** | Stiefel/isometric Orthogonal Procrustes, LLM anisotropy & massive-activation handling, Cartesian vs. toroidal `atan2` injection, cross-model Platonic transfer (`Qwen3-0.6B` $\leftrightarrow$ `Qwen3.5-0.8B`). |
| [pathway-2-latent-space-distillation.md](./pathway-2-latent-space-distillation.md) | **Pathway 2: Latent Distillation** | Offline training of Stuart-Landau ONNs via corrected centered AsymEP vs. exact IFT/BPTT oracles; single-layer MLP & multi-layer / DeltaNet macro-block distillation. |
| [pathway-3-analytical-weight-conversion.md](./pathway-3-analytical-weight-conversion.md) | **Pathway 3: Analytical Weight Map** | Fixed SwiGLU Ridge/Jacobian folding & resolvent inversion, lossless Bipartite Stuart-Landau MLP, head taxonomy (Dormant vs. Sink vs. Negative/Copy-Suppression), and `Qwen3.5` DeltaNet head-matched conversion. |
| [pathway-4-online-coprocessor-memory.md](./pathway-4-online-coprocessor-memory.md) | **Pathway 4: Online Coprocessor** | Same-layer Full-KV vs. SW-512 distillation, zero-init readout adapter, RLS-normalized chunkwise online AsymEP, spectral safeguards, and honest benchmarking against Linear TTT/DeltaNet. |

*(Note: The original note merged Pathways 1 and 2 as "Pathways 1–2." Separating **Geometric Alignment & Injection (Pathway 1)** from **Offline AsymEP Distillation (Pathway 2)** prevents confounding geometric bridge limits with AsymEP training dynamics.)*

---

## Model Progression & Verified Architecture Matrix

| Stage | Model | Layers ($L$) | Width ($D$) | MLP Width ($D_{\text{ffn}}$) | Attention / Sequence Mixing | Tied Emb / Vocab | Primary Experimental Role |
|---|---|---|---|---|---|---|---|
| **1 (Start)** | `Qwen/Qwen3-0.6B` | 28 | 1024 ($N=512$) | 3072 | Pure Dense GQA (`16Q/8KV`, `head_dim=128` → `2048`) + QK-RMSNorm | Yes / 151,936 | Clean dense baseline; zero native recurrent memory when KV cache is truncated to 512. |
| **2 (Next)** | `Qwen/Qwen3.5-0.8B` | 24 | 1024 ($N=512$) | 3584 | `6 × [3 Gated DeltaNet (16H × 128×128 + conv1d) + 1 Gated Full Attn (8Q/2KV, head_dim=256)]` | Yes / multimodal wrapper | Tests hybrid recurrent architecture; compares ONN against 4.72M-float native Gated DeltaNet state. |
| **3 (Expand if promising)** | `Qwen3-1.7B`, `Qwen3-4B`, `Llama-3.2-1B/3B`, `Gemma-3-1B`, `SmolLM3-3B` | 16–36 | 1152–3072 | 6144–9728 | Dense GQA / GeGLU / Local-Global Attn | Mixed | Tests scale threshold for Platonic alignment ($\ge 1.5\text{B}$) and cross-family generalization. |

---

## Recommended Execution Order & Dependency DAG

Do **not** jump straight to Pathway 4 end-to-end. Follow this gated execution sequence so every foundational component is verified before building on top of it:

```mermaid
flowchart TD
    L1["Lean 4 Gates L1-L2 (Parallel)\nWidelyLinear, OnlinePlasticity,\nProcrustes, SwiGLUAndResolvent"]
    L3["Lean 4 Gates L3-L4\nStuartLandauJacobian & AsymEP\n(0 sorry, standard axioms)"]
    P0["Phase 0: Core Numerical Oracle Tests\n(Corrected AsymEP vs IFT > 0.9999 cos,\nAnderson tol < 1e-5, Zero-Loss = 0)"]
    P1_0["Pathway 1 (Phase 0-1)\nQwen3-0.6B Geometry, Self-Swap,\nCartesian vs atan2 Round-Trip"]
    P3_0["Pathway 3 (Phase 0)\nSwiGLU Linearization R^2 Ceiling &\nHead Taxonomy on Qwen3-0.6B"]
    P2_1["Pathway 2 (Phase 1)\nQwen3-0.6B Layer 14 & Span Distillation\n(AsymEP vs IFT vs Linear-Ridge)"]
    P3_1["Pathway 3 (Phase 1)\nQwen3-0.6B Analytical Init vs Random\n(Compressed vs Bipartite SL-MLP)"]
    P4_0["Pathway 4 (Phase 0-1)\nSynthetic MQAR Capacity +\nQwen3-0.6B SW-512 vs Full-KV & Linear-TTT"]
    Q35["Phase 2: Port Passing Pathways\nto Qwen3.5-0.8B\n(DeltaNet vs Gated Attn Taps)"]
    EXP["Phase 3: Multi-Model Expansion\n(Qwen3-1.7B/4B, Llama-3.2, Gemma-3)"]

    L1 --> P0
    L1 --> L3
    L3 --> Q35
    P0 --> P2_1
    P0 --> P4_0
    P1_0 --> P2_1
    P1_0 --> P4_0
    P3_0 --> P3_1
    P2_1 --> P3_1
    P2_1 --> P4_0
    P3_1 --> Q35
    P4_0 --> Q35
    P1_0 --> Q35
    Q35 --> EXP
```

### Milestone Priority Summary
1. **Week 1 — Formal & Numerical Sanity Gates (CPU / 1 GPU, hours of compute):**
   - **Lean 4 Gates `L1`–`L2`:** Install `elan`, pull Mathlib4 cache, and close `0 sorry` proofs in `WidelyLinear`, `OnlinePlasticity`, `Procrustes`, and `SwiGLUAndResolvent` ([01-lean4-formal-verification-plan.md](./01-lean4-formal-verification-plan.md)).
   - Run **Pathway 2 Phase 0** (verify corrected `RealWidelyLinearStuartLandau` + centered AsymEP matches exact IFT to $> 0.9999$ cosine and zero-loss yields zero update).
   - Run **Pathway 1 Phase 0–1.1** (`Qwen3-0.6B` residual anisotropy, effective rank, optimal tap layer $l^*$, Cartesian vs. `atan2` round-trip).
   - Run **Pathway 3 Phase 0** (`Qwen3-0.6B` per-layer SwiGLU linear $R^2$ ceiling and 4-bucket head taxonomy).
2. **Week 2 — Core `Qwen3-0.6B` Proof-of-Concept (+ Lean 4 Gates `L3`–`L4`):**
   - Complete `StuartLandauJacobian` and `AsymEP` Lean 4 proofs (`0 sorry`) in parallel with `Qwen3-0.6B` experiments.
   - **Pathway 2 Phase 1:** Confirm ONN-AsymEP beats `Linear-Ridge` on Layer 14 MLP and matches exact IFT within 5%.
   - **Pathway 3 Phase 1:** Confirm corrected Ridge+Resolvent / Bipartite analytical init beats random init by $\ge 3\times$ in AsymEP convergence.
   - **Pathway 4 Phase 0–1:** Run synthetic MQAR capacity + `Qwen3-0.6B` SW-512 long-document PPL & episodic recall benchmark against **Full-KV**, **SW-512**, and **Linear DeltaNet / TTT-Linear** controls.
3. **Week 3 — `Qwen3.5-0.8B` Hybrid Validation:**
   - Port only Pathways that cleared `Qwen3-0.6B` gates to `Qwen3.5-0.8B`, directly testing DeltaNet vs. Gated Full-Attention tap layers, head-matched DeltaNet $\to$ Stuart-Landau mapping, and long-horizon distractor state-tracking beyond DeltaNet's decay horizon.
4. **Week 4+ — Multi-Model Expansion:**
   - Scale winning techniques to `Qwen3-1.7B/4B`, `Llama-3.2-1B/3B`, and `Gemma-3-1B` (and optional semantic audio alignment only if text Pathway 1 passes).
