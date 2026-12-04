# Evaluation Protocol & Prompt Suites (`S0`–`S7`)

**Repository:** `ekryski/onn-latent-distillation`  
**Target Models:** `Qwen/Qwen3-0.6B-Base` → `Qwen/Qwen3.5-0.8B-Base` → Expansion Models (optional Instruct/no-think verification pass)  
**Verification Heritage:** Combines `waffuruai/batter`'s 7-gate Juke verification (counterfactual IIA, zero-bypass, `f32`-vs-`f64`, known-bad fault injection, SHA-256 receipts) with `ekryski/oscillator-research`'s 5 mandatory attribution controls and multi-seed rigor.

---

## 1. Core Evaluation Rules (Preventing Mirages Before They Happen)

1. **Use `-Base` Checkpoints First (`Qwen3-0.6B-Base`, `Qwen3.5-0.8B-Base`):**
   - Instruct checkpoints inject chat templates and `<think>...</think>` reasoning tokens that distort single-token next-token logit probes, factual swaps, and sliding-window distances.
   - Run all core Pathways 1–4 evals on **`-Base`** checkpoints using raw zero-shot completion prompts. Only after a Pathway clears all `-Base` gates, run a secondary chat-mode check on the Instruct checkpoint with thinking disabled (`enable_thinking=False`) to verify zero instruction-following regression.
2. **Capability-Filter Every Knowledge Prompt to the Base Model:**
   - A 0.6B model cannot recall obscure trivia. For any factual-swap or episodic-recall suite (`S1`, `S5`, `S7`), filter candidate items so the **unmodified Full-KV base model** achieves top-1 exact match with $P_{\text{base}}(y^* \mid x) \ge 0.50$. Otherwise you measure noise, not ONN fidelity.
3. **Strict Train / Val / Locked-Test Disjointness (Zero Entity or Document Overlap):**
   - Calibration/distillation (`S0`), threshold/hyperparameter selection (`val`), and final reported scores (`test`) must share **zero documents, zero entities, and zero prompt templates** (same discipline as held-out speakers in `oscillator-research` Paper 2).
   - Every prompt file is frozen on disk as JSONL with a recorded **SHA-256 hash** inside the run receipt.
4. **Greedy Decoding + Exact Teacher-Forced Log-Probabilities + 3 Seeds:**
   - Use **exact log-probabilities / KL / NLL** for all continuous metrics (deterministic, zero sampling variance) and **greedy decoding (`temperature = 0.0`)** for generation/QA exact-match metrics.
   - Run every trained arm across **3 random seeds (`0, 1, 2`)** and report `mean ± std` (plus paired differences against controls).
5. **Five Orthogonal Evaluation Axes (No Single-Metric Mirages):**
   Every run receipt logs all five axes:
   - **Axis 1 — Dynamical & Numerical Health:** DEQ convergence rate (`% < 1e-5`), mean Anderson iters, spectral abscissa $\alpha(J)$, `f32`-vs-`f64` parity ($\le 1.5 \times 10^{-5}$), Step-10 live gradient/update guard (`n_dead == 0`), zero-loss zero-update invariance.
   - **Axis 2 — Honest Geometric Fidelity:** Centered cosine similarity, Linear & RBF CKA, kNN@10 overlap, explained variance $R^2$ on **residual delta** $\Delta h = h_{l+k} - h_l$ (never raw uncentered cosine on anisotropic $h_l$).
   - **Axis 3 — Functional LM & Off-Task Preservation:** Full-vocab $D_{\text{KL}}(p_{\text{base}} \| p_{\text{onn}})$, in-window vs. post-window streaming PPL, **Long-Range Antecedent Token PPL**, Dormant Zero-Bypass (`0.000000` max logit diff), and 4-gram repetition / ECE calibration.
   - **Axis 4 — Direct Causal Obedience (Counterfactual IIA):** Byte-for-byte identical prompt suffix while swapping ONLY the ONN state/memory; proves the frozen LLM causally reads the ONN rather than shortcutting.
   - **Axis 5 — Systems & Scaling Efficiency (Time-to-Result / TTR):** Peak GPU VRAM (MB) at $T \in \{512, 2048, 8192, 32768\}$, prefill tok/s (`C=1` vs `C=64`), decode TPOT (ms/tok), dormant off-task latency tax (`<= 0%`), and iso-parameter scaling curves ($N \in \{64, 128, 256, 512, 1024\}$).

---

## 2. The Eight Prompt Suites (`S0`–`S7`)

### Suite `S0`: Calibration, Geometry & Distillation Corpus (`eval/s0_calib_geometry.jsonl`)
- **Size & Source:** 512 passages × 512 tokens (~262K tokens) from `FineWeb-Edu` + `WikiText-103` train split (strictly disjoint from `S3`/`S4`), plus 64 short BOS/punctuation sink-probe prompts (`"\n\nThe"`, `"1. A"`, `"Hello, world."`).
- **Role:** Fits Stiefel/isometric Procrustes (`P1`), trains offline AsymEP distillation (`P2`), fits SwiGLU Ridge/Jacobian folding & `wbatter` head anatomy scans (`P3`), and calibrates Stage 2 Full-KV vs. SW-512 interfaces (`P4`). Never used for final scoring.

---

### Suite `S1`: Factual Entity Recall & Cross-Model Swap (`eval/s1_factual_swap.jsonl`)
- **Primary Target:** **Pathway 1** (Procrustes bridge & Plato's Key transfer), **Pathway 3** (spliced factual preservation).
- **Size & Source:** $\ge 1,000$ clean entity-relation facts drawn from CounterFact / ParaRel / LAMA across 6 relation families (*country→capital, landmark→city, author→work, company→HQ, element→symbol, country→language*), filtered to `P_base(y* | x) >= 0.50` on **both** `Qwen3-0.6B-Base` and `Qwen3.5-0.8B-Base`. Split **800 fit / 200 locked test** with **disjoint subject entities**.
- **Exact Prompt Format (Zero-Shot Completion):**
  ```text
  # Donor prompt A (tap residual h_l at final token of subject "France"):
  The capital of France is

  # Recipient prompt B (splice rotated h_l(France) over "Germany", expect " Paris"):
  The capital of Germany is
  ```
  - **Paraphrase invariance subset (50 pairs):** `"Paris is the capital of"` vs. `"The city of Paris is located in"` (tests semantic vs. surface token alignment).
  - **Controls:** Self-swap ceiling ($A \to B$ within same model), random orthogonal rotation $R_{\text{rand}}$ (floor), and unconstrained Ridge map (non-orthogonal ceiling).
- **Primary Metrics:** Top-1 factual swap accuracy (%), target token probability lift $\Delta P(y_A)$, and top-5 hit rate.

---

### Suite `S2`: Copy-Suppression, Repetition & Calibration Stress (`eval/s2_copy_suppression.jsonl`)
- **Primary Target:** **Pathway 3** (verifying Negative / Copy-Suppression Heads are protected), **Pathway 2** (verifying spliced ONN blocks don't cause repetition loops).
- **Size:** 200 prompts (100 curated non-copy syntactic traps + 100 high-entropy WikiText-103 continuations).
- **Exact Prompt Examples:**
  ```text
  # Anti-copy trap (naive induction copies "president" or "Alice" repeatedly):
  The committee chair met the committee chair from the northern district, who explained that the
  
  # Proper-noun disambiguation (suppressing overconfident repeat of first entity):
  When Maya handed the blue ledger to Lucas, she reminded him that
  
  # Repetition-loop generation probe (generate 64 greedy tokens):
  In the winter of 1924, a small team of surveyors mapped three valleys along the river. First,
  ```
- **Primary Metrics:** Next-token NLL on ground-truth non-copy continuations, **4-gram repetition rate** over 64-token greedy rollouts, Expected Calibration Error (ECE), and exact comparison against ablating Negative vs. ZSD heads.

---

### Suite `S3`: General Language Modeling & Off-Task Preservation (`eval/s3_general_offtask.jsonl`)
- **Primary Target:** **All Pathways (P1–P4)** — general-language drift & `DormantTriggerGate` `0-HURT` check.
- **Size & Source:**
  - `S3a` (**256 passages × 512 tokens**): Locked `WikiText-103` validation split (strictly in-window $< 512$ tokens).
  - `S3b` (**100 short off-task prompts**, $< 256$ tokens): 34 `GSM8K` arithmetic completions, 33 Python function completions (`MBPP`/`HumanEval` style), 33 short general-knowledge completions.
- **Exact Prompt Examples (`S3b`):**
  ```text
  # Arithmetic (off-task dormant control for Pathway 4):
  A bakery packs 12 muffins per box. If a customer buys 7 boxes and eats 5 muffins, how many muffins remain? Answer: 12 * 7 = 84, and 84 - 5 =

  # Short code completion (off-task dormant control):
  def is_palindrome(s: str) -> bool:
      cleaned = s.lower().replace(" ", "")
      return
  ```
- **Primary Metrics:** $\Delta\text{PPL}$ vs. stock base, full-vocab $D_{\text{KL}}(p_{\text{base}} \| p_{\text{onn}})$ (target $\le 0.001$ forced-open; **`0.000000` max absolute logit diff** with `DormantTriggerGate` closed), and `0%` dormant decode latency overhead.

---

### Suite `S4`: Long-Document Unstructured Prose Streaming PPL (`eval/s4_long_prose_ppl.jsonl`)
- **Primary Target:** **Pathway 4's primary niche** (continuous unstructured prose where `batter` `Egg Bus v2.1` falls back to its flat cosine bank!).
- **Size & Source:** 64 locked long documents spanning **`4K` (32 docs), `8K` (20 docs), and `16K` (12 docs)** tokens from **PG-19** (narrative books with recurring characters/places/motifs) and **GovReport** (long technical reports with recurring programs/acronyms).
- **Exact Sliced Scoring Protocol (Critical — Prevents Averaging Away the Signal):**
  For every document, evaluate teacher-forced token NLL and report **four disjoint position slices**:
  1. **In-Window ($t \in [0, 512)$):** Sanity check — SW-512 and Full-KV are identical; Pathway 4 must stay within $\Delta\text{PPL} \le 0.05$.
  2. **Near Post-Window ($t \in [512, 2048)$):** First eviction horizon.
  3. **Far Post-Window ($t \in [2048, 8192)$ & $[8192, 16384)$):** Long-horizon stability & memory persistence.
  4. **Long-Range Antecedent Slice (`LR-Antecedent`):** Specifically tokens $w_t$ (content nouns/entities/rare tokens, excluding top-200 stopwords) that occurred at least once at $t' < t - 512$ and **zero times** inside the local window $[t - 512, t)$.
     - *Why this slice is decisive:* Full-KV sees the antecedent; SW-512 is mathematically blind to it. We measure **Gap Recovery %**:
       $$\text{Recovery} = \frac{\text{PPL}_{\text{SW-512}} - \text{PPL}_{\text{ONN}}}{\text{PPL}_{\text{SW-512}} - \text{PPL}_{\text{Full-KV}}}$$

---

### Suite `S5`: Fuzzy Semantic & Paraphrased Episodic Recall (`eval/s5_semantic_episodic.jsonl`)
- **Primary Target:** **Pathway 4** (testing associative semantic compression & noisy pattern completion where `Egg Bus v2.1`'s structured parser does not apply!).
- **Size:** 160 long-context items across distances $d \in \{256\text{ (in-window control)}, 768, 1536, 3072, 6144\}$ tokens (32 items per distance).
- **Construction:** Facts are embedded **strictly as natural unstructured prose** (no `key: value` formatting, no structured schemas), separated from the query by natural WikiText/PG-19 narrative filler, and queried via **two variants**:
  - **Clean Paraphrase Query (`S5a`):** Rewords the early fact using synonyms rather than exact surface keys.
  - **Noisy / Indirect Cue Query (`S5b`):** Introduces entity-name omission, minor spelling/descriptor noise, or associative indirect cues (specifically testing whether **nonlinear Stuart–Landau attractor cleanup** beats **Linear TTT / DeltaNet**!).
- **Exact Prompt Examples:**
  ```text
  # Early context (around token ~80, outside 512-token window at query time):
  During the autumn expedition across northern Hokkaido, Dr. Kenji Sato refused to use
  copper wiring in the weather station because salt fog corroded it within weeks;
  instead he insisted on gold-plated connectors sourced from Sapporo.

  # [ ... 1,500 to 6,000 tokens of unrelated natural prose filler ... ]

  # S5a (Clean Paraphrase Query):
  Based on the earlier expedition notes, what connector material did Dr. Sato specify
  to resist coastal salt corrosion?
  Answer: He specified
  # Expected greedy continuation: " gold-plated"

  # S5b (Noisy / Indirect Associative Cue Query):
  What metal coating did the weather-station researcher in northern Japan insist upon
  instead of copper?
  Answer: He insisted on
  # Expected greedy continuation: " gold-plated"
  ```
- **Primary Metrics:** Exact-match / substring answer accuracy (with sentence-boundary normalization), target answer log-prob lift $\Delta \log P(y^*)$ over SW-512, and **Noisy-vs-Clean retention ratio** (`S5b / S5a`, comparing Stuart–Landau vs. Linear TTT/DeltaNet).

---

### Suite `S6`: Verbatim Needle / Passkey & Capacity Stress (`eval/s6_verbatim_needle.jsonl`)
- **Primary Target:** **Pathway 4** (honestly mapping the exact associative capacity cliff of $N \in \{128, 256, 512\}$ pairwise vs. Higher-Order Triadic ONNs vs. Linear DeltaNet!).
- **Size:** 120 items crossing filler distance $d \in \{768, 1536, 3072, 6144\}$ with **embedded fact count per document** $K \in \{1, 4, 16, 32, 64\}$ (Multi-Query Associative Recall inside natural text).
- **Exact Prompt Example ($K=4$ facts, distance $d=2048$):**
  ```text
  # Embedded early in document (tokens 20..120):
  Record 1: The archive verification code for vault Alpha is 739241.
  Record 2: The archive verification code for vault Birch is 482915.
  Record 3: The archive verification code for vault Cedar is 905163.
  Record 4: The archive verification code for vault Delta is 218477.

  # [ ... 2,048 tokens of neutral prose filler ... ]

  # Query:
  The archive verification code for vault Cedar is
  # Expected greedy continuation: " 905163"
  ```
- **Primary Metrics:** Full-string exact match, first-digit / token-level accuracy, and capacity degradation curve (accuracy vs. $K$). *Explicitly expected to expose where fixed-size pairwise ONNs break down relative to `Egg Bus v2.1`'s exact `f64` paraboloid.*

---

### Suite `S7`: Counterfactual IIA & Long-Horizon Distractor State Tracking (`eval/s7_iia_and_state_tracking.jsonl`)
- **Primary Target:** **Pathway 4 Causality Gate (`G4.5`)** + **`Qwen3.5-0.8B` Native DeltaNet Decay Stress Test (`Phase 2.2`)**.
- **Part A — Counterfactual Interchange Intervention Accuracy (`S7a`, 60 paired prompts):**
  - Pairs $(C_A + S + Q,\; C_B + S + Q)$ share a **byte-for-byte identical 512-token suffix $S + Q$**, differing ONLY in an early-context fact outside the 512-token window (e.g., `C_A` sets Dr. Sato's connector material to `"gold-plated"` vs. `C_B` setting it to `"titanium"`).
  - **Intervention Protocol:** Prefill $C_A$ to produce ONN memory state $(s_A^*, W_A)$. Then run the final suffix $S + Q$ from context $C_B$ while injecting $(s_A^*, W_A)$ into the ONN!
  - **Pass Condition:** The frozen LLM flips its answer from `"titanium"` to `"gold-plated"` ($\ge 50\%$ IIA across all 60 pairs), proving direct causal readout rather than prompt heuristics.
- **Part B — Long-Horizon Distractor State Tracking (`S7b`, 60 items, `2K–16K` tokens — `Qwen3.5-0.8B` Stress Test):**
  - Tracks 2–4 discrete binary/4-way entity states (e.g., valve `OPEN/CLOSED`, room `OCCUPIED/EMPTY`, parity toggle) separated by long `500–4,000`-token irrelevant distractor blocks, designed specifically to test whether **Inertial / Split-Bank Stuart–Landau** retains pinned discrete attractors past `Qwen3.5-0.8B`'s exponentially decaying linear Gated DeltaNet horizon!
  - **Exact Prompt Example (`S7b`):**
    ```text
    System log initialized: Valve North is CLOSED. Valve South is OPEN.
    [ ... 1,200 tokens of unrelated weather/news filler ... ]
    Maintenance event 1: Toggle Valve North.
    [ ... 3,000 tokens of unrelated filler ... ]
    Maintenance event 2: Valve South remains unchanged. Toggle Valve North again.
    [ ... 2,500 tokens of unrelated filler ... ]
    Current status check — Valve North is currently
    # Expected greedy continuation: " CLOSED"
    ```

---

## 3. Pathway-to-Suite Execution Matrix

| Pathway | Phase 0 (No LLM) | `S0` (Calib) | `S1` (Factual Swap) | `S2` (Copy-Supp) | `S3` (Gen / 0-Hurt) | `S4` (Long Prose PPL) | `S5` (Semantic Episodic) | `S6` (Verbatim Needle) | `S7` (IIA & State Track) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Pathway 1 (Procrustes)** | Synthetic Stiefel/scale test | Fit | **Primary** | — | Round-trip $\Delta\text{PPL}$/KL | — | — | — | Swap IIA |
| **Pathway 2 (AsymEP Distill)** | AsymEP vs. IFT $> 0.9999$ cos + Zero-loss $= 0$ | Train | Fact retention | **Primary** | **Primary** (spliced $\Delta\text{PPL}$) | Multi-layer span | — | — | — |
| **Pathway 3 (Analytical Map)** | SwiGLU $R^2$ ceiling + Resolvent + `wbatter` probe | Fit + Scan | Fact retention | **Primary** (Head taxonomy) | **Primary** (spliced $\Delta\text{PPL}$) | — | — | — | — |
| **Pathway 4 (Online Memory)** | Spectral $T=60$ sweep + Synthetic MQAR | Stage 2 Calib | — | Repeat check | **Primary** (`0.000000` bypass) | **Primary** (`LR-Antecedent`) | **Primary** (`S5a` + noisy `S5b`) | **Capacity cliff** | **Primary** (IIA $\ge 50\%$ + `Qwen3.5` `S7b`) |

---

## 4. Automated Evaluation Harness & Receipt Contract (`onn_eval_receipt.json`)

Every experimental run emits a single tamper-evident JSON receipt (modeled on `batter`'s `juke_receipt.json`) so results across `Qwen3-0.6B`, `Qwen3.5-0.8B`, and alternative oscillator models (`D-LinOSS`, Triadic, Inertial, Delay-Coupled) are strictly comparable:

```json
{
  "schema": "onn.eval.receipt.v1",
  "pathway": "pathway-4",
  "model_id": "Qwen/Qwen3-0.6B-Base",
  "oscillator_family": "stuart_landau_real_widely_linear",
  "arm_type": "candidate | frozen_twin | uncoupled_retrained | uncoupled_zeroed | leaky_integrator | d_linoss | linear_ttt | sw512 | full_kv",
  "seed": 0,
  "lean_gate_status": {"L1": "pending", "L2": "pending", "L3": "pending", "L4": "pending"},
  "datasets": {
    "s3_general_offtask.jsonl": {"sha256": "...", "n_items": 356},
    "s4_long_prose_ppl.jsonl": {"sha256": "...", "n_items": 64},
    "s5_semantic_episodic.jsonl": {"sha256": "...", "n_items": 160},
    "s7_iia_and_state_tracking.jsonl": {"sha256": "...", "n_items": 120}
  },
  "axis1_dynamical_health": {
    "deq_converged_pct": 99.9,
    "mean_anderson_iters": 7.4,
    "max_spectral_abscissa": -0.14,
    "asymep_vs_ift_cos": 0.99994,
    "zero_loss_max_grad": 0.0,
    "step10_dead_tensors": 0,
    "f32_vs_f64_max_err": 4.2e-6
  },
  "axis2_geometry": {
    "delta_h_r2": 0.0,
    "centered_cosine": 0.0,
    "linear_cka": 0.0
  },
  "axis3_functional_lm": {
    "s3_in_window_delta_ppl": 0.0,
    "s3_dormant_max_logit_diff": 0.0,
    "s4_post512_gap_recovery_pct": 0.0,
    "s4_lr_antecedent_gap_recovery_pct": 0.0,
    "s2_4gram_repeat_rate": 0.0
  },
  "axis4_causality_and_recall": {
    "s5a_clean_paraphrase_acc": 0.0,
    "s5b_noisy_cue_acc": 0.0,
    "s6_verbatim_needle_k1_acc": 0.0,
    "s6_verbatim_needle_k16_acc": 0.0,
    "s7a_counterfactual_iia_pct": 0.0,
    "s7b_state_tracking_acc": 0.0
  },
  "axis5_systems_ttr": {
    "peak_vram_mb_at_4k": 0.0,
    "peak_vram_mb_at_16k": 0.0,
    "prefill_tok_s_c64": 0.0,
    "decode_tpot_ms": 0.0,
    "dormant_latency_tax_pct": 0.0
  },
  "known_bad_controls_rejected": "6/6",
  "verdict": "PASS | CAUTION | KILL"
}
```

### Mandatory 6 Known-Bad Fault-Injection Controls (Run Once Per Harness Revision)
Before trusting any positive run on `Qwen3-0.6B` or `Qwen3.5-0.8B`, the harness must run and **reject `6/6`** intentionally sabotaged controls (adapted directly from `batter-verify`):
1. `kb_buggy_curl_fix`: Re-enables the source note's original constant `curl_fix` → must FAIL `zero_loss_max_grad == 0` and `asymep_vs_ift_cos > 0.9999`.
2. `kb_hermitian_update`: Re-enables `pn @ pn^H - pf @ pf^H` → must FAIL synthetic skew-symmetric learning test.
3. `kb_choked_post_gate`: Hooks `Qwen3.5-0.8B` attention readout **post-gate** instead of `PreGate` → must FAIL transmission conservation unit-probe.
4. `kb_sink_dead_routing`: Routes ONN injection into `Sink-Dead` heads → must FAIL `S3`/`S5` causal lift & probe.
5. `kb_decorative_state_iia`: Scrambles ONN state $s^*$ during `S7a` → must drop IIA to chance (proving IIA detects decorative readouts).
6. `kb_live_head_drift`: Disables `DormantTriggerGate` + injects uncalibrated noise into Live heads → must FAIL `s3_dormant_max_logit_diff == 0.0` and `KL <= 0.001`.
