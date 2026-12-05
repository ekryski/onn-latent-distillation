# 06 — Full-Model ONN Replacement Roadmap (Rungs A, B & C)

So far, our experiments have replaced at most **1 MLP layer** (Pathways 2–3) or attached an **additive sidecar at 1 layer** (Pathway 4). This document specifies the exact three-rung experimental ladder to test whether a **fully oscillatory sequence-mixer hybrid** — or a **100% end-to-end ONN** — can match or outperform `Qwen3.5-0.8B` in quality, long-horizon state tracking, and speed.

---

## Overview of the Three Rungs

| Rung | What Gets Replaced | Training Method | Estimated Compute | Core Question Answered |
| --- | --- | --- | --- | --- |
| **Rung A** *(Surgical Transplant)* | All **18 GDN layers** of `Qwen3.5-0.8B` $\to$ winning `R-GDN` (`2D`/`3D`/`4D`) | 2-stage MOHAWK/RADLADS distillation (layerwise MSE $\to$ end-to-end KL) | **~4–12 hrs** on 1× RTX 5090 (or overnight staged on M1 Max at 10–50M tokens) | Can oscillatory mixers replace all 18 GDN layers in a real pretrained LLM at `< 0.1%` pretraining cost, with equal/better PPL, speed, and stronger state tracking? |
| **Rung B** *(100% Pure ONN Stack)* | **24 SwiGLU MLPs** (Bipartite SL-MLP) + **18 GDN layers** (`R-GDN`) + ablation dropping the **6 Attention layers** | Analytical MLP conversion (`KL=0.00044`/layer) + multi-layer compounding recovery + end-to-end KL | **~1–2 days** on 1× RTX 5090 | Does a 100% ONN stack survive 24-layer compounding without collapsing, and what is the exact accuracy cost of removing the last 6 full-attention layers? |
| **Rung C** *(From-Scratch Shootout)* | **Entire `~125M` model** trained from random init on identical tokens | Compute-matched Chinchilla pretraining (`~2B` tokens, FineWeb-Edu + synthetic state mix) | **~1.5–3 days** on 1× RTX 5090 (for all 3 arms) | Without inheriting Qwen's weights, does an oscillatory architecture beat `Qwen3.5`'s 3:1 GDN+Attn architecture head-to-head? |

---

## Rung A — Surgical 18-Layer GDN Transplant (`Qwen3.5-0.8B`)

### Architecture Map (`Qwen3.5-0.8B`, 24 Layers)
* **Frozen:** `embed_tokens`, `lm_head`, all 24 `SwiGLU` MLPs, all 24 `RMSNorm` layers, and the **6 Gated Full-Attention layers** (`L3, L7, L11, L15, L19, L23`).
* **Replaced (`18` layers):** `L0–2, L4–6, L8–10, L12–14, L16–18, L20–22` (every Gated DeltaNet block) $\to$ **Oscillatory / Rotational GDN (`R-GDN-2D` or `R-GDN-4D`)** initialized directly from `Qwen3.5`'s pretrained `(W_Q, W_K, W_V, W_O, α, β)` weights plus near-identity zero-initialized rotation generators ($\theta_0 \approx 0$ / $u_0 \approx (1, 0, 0, 0)$) so **Step-0 behavior starts bit-close to stock `Qwen3.5-0.8B`**!

### 3-Stage Training Protocol
1. **Stage A1 — Layerwise Hidden-State Distillation (`~10M` tokens, parallelizable across layers):**
   * Freeze all layers except the target `R-GDN` block $\ell$; minimize normalized MSE $\|h_{\text{R-GDN}}^{(\ell)} - h_{\text{GDN}}^{(\ell)}\|_2^2 / \|h_{\text{GDN}}^{(\ell)}\|_2^2$ with **strict `f32` control-path math** and **Complete Crouzeix penalty** $\lambda_{\text{crx}} \max(0, w(A') - r_0)^2$.
   * **Gate A1:** Per-layer cosine similarity `>= 0.985` on held-out validation prose before assembling the 18-layer stack.
2. **Stage A2 — End-to-End Logit KL Distillation (`~100M–500M` tokens):**
   * Unfreeze all 18 `R-GDN` layers jointly (keep 6 Attention layers + MLPs frozen first, then optionally add `1 / sqrt(choke)` PreGate ZSD adapters on `L19/L23`).
   * Minimize forward KL $\mathcal{L}_{\text{KL}} = \text{KL}(P_{\text{Qwen3.5}} \| P_{\text{R-GDN}})$ over a balanced mix: `70%` FineWeb-Edu/Wiki prose, `15%` chat-formatted instructions (`apply_chat_template`), `15%` long-context / code / synthetic state tracking (`mod-N`, $S_5$ permutations, multi-entity updates).
3. **Stage A3 — Targeted State-Tracking & Chat Alignment (`~10M` tokens, optional):**
   * Train with counterfactual state-tracking pairs + chat-formatted SFT while auditing **both** base retention (GSM8K, held-out Wiki PPL, strict formatting) and state-tracking gains.

### Rung A Evaluation & Go/No-Go Gates
Compare **Stock `Qwen3.5-0.8B`** vs. **Transplanted `Qwen3.5-R-GDN`** (strictly matched token budget, `>= 3` seeds on small evals, full verbatim transcripts):
* **Gate A-Quality:** Held-out Wiki/FineWeb PPL within **`<= +3%`** of stock `Qwen3.5-0.8B`; GSM8K and strict formatting within `<= 2 pp` of stock.
* **Gate A-Expressivity:** Beats stock `Qwen3.5-0.8B` by **`>= +20 pp`** on `S7b` state tracking (`mod-N` + $S_5$ swaps) and improves `S5`/`S6` at `2K–8K` context.
* **Gate A-Speed:** Decode `tok/s` and prefill `ms/tok` within **`<= 1.15×`** of stock `Qwen3.5` (and faster once fused Triton/Metal chunkwise scan is enabled).
* **Gate A-Chat:** `100%` clean ChatML turn handling (`<|im_start|>`/`<|im_end|>`, multi-turn carry, zero EOS loops).

---

## Rung B — 100% Pure ONN Stack (MLPs + Mixers + Attention-Drop Ablation)

### Step B1: Multi-Layer Compounding Check on Bipartite SL-MLPs (Pathway 3)
Before converting all 24 MLPs, measure compounding drift across **`1 -> 4 -> 8 -> 16 -> 24`** converted SwiGLU layers using our certified Bipartite Stuart-Landau MLP (`KL = 0.00044` on single layer `L12`):
* Log `ΔPPL`, `KL`, and DEQ convergence rate (`deq_converged_pct` must stay `100.0%` — diagnose and fix the `27.5%` convergence dip seen in `sl_p3_resolvent_asymep` first!).
* Add **Anderson Acceleration ($m=4$)** + **Radial Newton preconditioner** so multi-layer wall-clock stays practical.

### Step B2: Assemble & Compare Two Full-ONN Variants
1. **Variant B-Hybrid (`18 R-GDN + 24 Bipartite SL-MLP + 6 Gated Attention`):** Every MLP and every recurrent mixer is an oscillator; keeps only the 6 sparse global attention layers (`25%`) as verbatim associative lookup ports.
2. **Variant B-Pure (`24 R-GDN + 24 Bipartite SL-MLP`, 0 Attention layers):** Distills the final 6 attention layers into `R-GDN` (optionally backed by a dormant-gated discrete 3D paraboloid memory bank for verbatim recall).

### Expected Scientific Outcome (Pre-Registered Prediction)
* **B-Hybrid** should match stock `Qwen3.5-0.8B` closely across prose, chat, and `S6` verbatim recall while beating it on periodic/non-commutative state tracking.
* **B-Pure (0 Attention)** is expected to match on local perplexity and `S7` state tracking while showing an explicit information-theoretic drop on long-context verbatim `S6` (`K=32`) — quantifying the exact value of hybrid attention vs. pure fixed-state recurrence.

---

## Rung C — From-Scratch Compute-Matched Pretraining Shootout (`~125M` Params)

Distilling from `Qwen3.5` proves compatibility; **only from-scratch pretraining proves architectural superiority**.

### Experimental Design (Strict Parameter, FLOP & Data Parity)
* **Scale:** `~125M` parameters (`d_model = 768`, `12` layers, `12` heads, `Qwen3.5` tokenizer, context `2048`).
* **Training Data:** `2.0B` tokens from `FineWeb-Edu` (locked deterministic shard order) + `2%` interleaved synthetic state-tracking curriculum (`mod-N`, $S_5$ swaps, `MQAR`).
* **3 Matched Arms (3 seeds for key ablations, identical lr schedule / AdamW / `f32` control path / Crouzeix guard):**
  1. **`Arm C1` — `Qwen3.5-Style` Baseline:** `9` standard real GDN layers + `3` Gated Full-Attention layers (`3:1` hybrid) + SwiGLU MLPs.
  2. **`Arm C2` — `Oscillatory-Hybrid` (`R-GDN-4D`):** `9` Quaternionic $SU(2)$ `R-GDN` layers + `3` Gated Full-Attention layers + SwiGLU MLPs.
  3. **`Arm C3` — `Pure-ONN` (Attention-Free):** `12` `R-GDN-4D` layers + `12` oscillatory/SwiGLU MLPs (`0` attention layers).
* **Optional `Arm C4`:** `R-GDN-2D` (Abelian complex) vs. `R-GDN-4D` (Non-Abelian quaternion) direct ablation at `125M`!

### Peer-Review Evaluation Matrix
1. **Language Modeling:** Held-out FineWeb-Edu & WikiText-103 validation perplexity at `2K`, plus zero-shot length extrapolation at `4K`, `8K`, `16K`.
2. **State Tracking & Algorithmic Reasoning:** Unseen `mod-N` (`N = 9, 11, 15`), unseen $S_5$ non-commutative permutations, multi-entity overwrites & rollbacks.
3. **Associative Recall:** `S5` semantic episodic & `S6` verbatim `MQAR` (`K = 1, 4, 16, 32`).
4. **Hardware Efficiency:** Measured prefill `tok/s`, decode `tok/s`, and peak VRAM at `2K / 8K / 16K` context.
5. **Oscillator X-Ray:** Learned $\omega_i / \boldsymbol{\Omega}_i$ spectra, numerical radius $w(A')$, coupling skew-symmetry, and counterfactual IIA on internal recurrent states.

---

## Recommended Execution Order
1. **Finish Tier-3 Pathway 4 Stage-2 v3** on `Qwen3.5-0.8B` (readout gain + CE loss + `8/8` known-bad controls + Crouzeix $w(W)$ + Oscillator X-Ray).
2. **Run Phase 5.1 Synthetic Shootout** (`GDN` vs. `D-LinOSS` vs. `R-GDN-2D/3D/4D` on `mod-N`, $S_5$, `MQAR`) to pick the single best oscillatory mixer.
3. **Execute Rung A** (18-layer surgical transplant into `Qwen3.5-0.8B`) — fastest path to a real, chat-capable oscillatory LLM!
4. **Execute Rung C** (`125M` from-scratch shootout) for publication-grade architectural proof, then **Rung B** (full 24-layer ONN + hardware-target validation).
