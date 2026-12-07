# Hypercube Cartridges (`.hcube`): Architecture, Mathematics, Chained Embeddings, Authoring Playbook, and GPU / CPU / ANE Kernels

> **Purpose:** This standalone engineering reference demystifies how HyperState Cube (`.hcube`) cartridges actually work under the hood — separating **hashes**, **1-bit document embeddings**, **closed-form value steering vectors**, and **monoid/graph control planes** — documents our live empirical proof of **BM25-routed `.hcube`** and **multi-hop chained document embeddings**, and provides both a **Cartridge Pack Authoring Playbook** and concrete **GPU (Metal / CUDA+Triton), CPU (Rust NEON / AVX-512), and Apple Neural Engine (ANE / CoreML) kernel blueprints** depending on whether lookups execute inside ZSD heads or outside the model.

**Primary Receipts Referenced:**
- [`proofs/hcube_128bit_10m_2048batch_l1_l4_receipt.json`](proofs/hcube_128bit_10m_2048batch_l1_l4_receipt.json) (`sha256=a7b6e75a172063c3`) — **`128-bit` (`60+60+8`) production upgrade** (`0` collisions at `250K` vs `6,686` on `48-bit`), true **`10,437,737`-token** stream (`0.63 s` ingest, `100%` / `96.9%` ZSD EM across `9.29M`-token `REVERT`/`DELTA` spans), live Metal `2048`-batch & `[2048, 4096]` sawtooth curves, and 4-tier `L1 / L2 / L3 / L4` temporal-decay + pinning evaluation.
- [`proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json`](proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json) (`sha256=59aa7794cfefb8bb`) — Live MLX `BM25` alone vs `.hcube` on `S7b_v2`, fuzzy `BM25` / `1-bit Emb` / `Hybrid` routing into `.hcube`, zero-overlap paraphrases, and 3-hop chained document embedding graphs on `Gemma 4 E4B` & `Inkling-2-Mini`.
- [`proofs/mlx_hcube_frontier_suite_receipt.json`](proofs/mlx_hcube_frontier_suite_receipt.json) (`sha256=f03df9cc9cc9d3de`) & [`proofs/qwen4_hcube_receipt.json`](proofs/qwen4_hcube_receipt.json) (`sha256=d0e9f418fd086eb3`) — 7-model frontier sweep (`0.8B → 35B`) and universal residual-norm scaling `gain = alpha · ||h_res||_2`.
- [`proofs/all_in_zsd_head_comparison_receipt.json`](proofs/all_in_zsd_head_comparison_receipt.json) (`sha256=07bc10e025f275a5`) — CPU Sidecar Router vs Trained In-Head Hash vs Pure Neural `48D` SimHash.
- [`proofs/code_hyperstate_cartridge_receipt.json`](proofs/code_hyperstate_cartridge_receipt.json) (`sha256=376872ad7b76c196`) — Live hot-swappable AST Code `.hcube` lifecycle (`mount`, `swap`, `merge`, `unmount`).
- [`proofs/qwen3.5_0.8b_256k_context_receipt.json`](proofs/qwen3.5_0.8b_256k_context_receipt.json) (`sha256=948aa62666af3476`) — Full `262,144`-token scaling (`1,359×` KV compression, `93 ms` ingest, `250.5 µs` 256K lookup).

---

## 1. Demystifying `.hcube`: Hashes vs Embeddings vs Weights (Zero-Training vs Trained)

A common source of confusion is thinking of a `.hcube` cartridge as "a neural embedding store" OR "a fine-tuned LoRA." **It is neither.** A production `.hcube` cartridge is a **four-plane memory container** that cleanly separates *finding the right memory address* from *injecting the exact answer into a frozen LLM's dead attention heads*:

```mermaid
flowchart LR
    Q["User Query Text"] --> G{"O(1) Presence &<br/>Fuzzy / Semantic Router<br/>(CPU NEON / ANE)"}

    subgraph PLANE_A["Plane 1: Semantic Entry Table (Optional)"]
        E["1-bit 384D Doc Embeddings<br/>48 bytes / doc<br/>XOR-Popcount Cosine"]
    end

    subgraph PLANE_B["Plane 2: Exact Hypercube Link & Key Graph"]
        H["48-bit FNV1a Bipolar Keys<br/>{-1,+1}^48 (6 bytes / slot)<br/>DocA -> DocB -> StateKey"]
        M["CellLogMonoid + Quarantine<br/>Exact SET / DELTA / REVERT"]
    end

    subgraph PLANE_C["Plane 3: Closed-Form ZSD Value Bank"]
        V["Value Slots: step = 0..L-1 (value tokens)<br/>step = L (calibrated stop token)<br/>uint32 tid (4 B) OR int4 v_zsd"]
    end

    G -- "Exact or BM25 Match" --> H
    G -- "Zero-Overlap Paraphrase" --> E
    E -- "Hop 0: Top-1 Doc Ptr" --> H
    M -- "Compiles live state" --> H
    H -- "Winning 48-bit key q_u64" --> ZSD["ZSD Attention Head Readout<br/>(GPU Metal / CUDA)<br/>Zero Prompt Tokens Added!"]
    V --> ZSD
    ZSD --> OUT["Frozen LLM Final Norm + LM Head<br/>Emits Exact Tokens & Halts"]
```

### Direct Answers: Are They Trained? Embeddings? Hashes?

| Component inside `.hcube` | What Is Stored? | Trained or Zero-Training? | Why This Representation? |
|---|---|---|---|
| **Exact Key Table (`K_exact`)** | **Deterministic `48-bit` hashes** mapped to vertices of the 48D hypercube $\{-1,+1\}^{48}$ (`20b fnv1a(scope) \|\| 20b fnv1a(key) \|\| 8b step`). | **Zero training** (pure FNV-1a bit-packing). | Guarantees **$\ge 2\beta$ Hamming separation** between any two distinct keys — even two IDs differing by a single character (`sector-c01` vs `sector-c02`) are ~24 bits apart (`48` inner-product gap), eliminating dense-embedding smearing! |
| **Semantic Entry Table (`K_sem`, optional)** | **`1-bit` binarized document embeddings** (`sign(e_doc) ∈ {-1,+1}^{384}`, **`48 bytes/doc`**) from a frozen off-the-shelf encoder (`all-MiniLM-L6-v2` / `nomic-embed`). | **Zero cartridge training** (uses frozen pretrained embedder; or optionally a `~58 s` frozen-LLM contrastive SimHash projector if running pure-GPU without an external embedder). | Solves **zero-lexical-overlap paraphrases** (*"polar ocean-monitoring protocol"* → `DOC_ARCTIC_TELEMETRY`) where exact hashes and BM25 share zero words. `384D 1-bit` (`48 B/doc`) hits **`100.0%` R@1** (`32×` smaller than `fp32`). |
| **Chained Link Graph (`L_chain`)** | **Exact `48-bit → 48-bit` typed pointers** (`(doc_A, "policy_ref") -> doc_B`, `(doc_B, "live_state") -> (scope, key)`). | **Zero training** (extracted by AST, Markdown/URL parser, or `CellLogMonoid`). | Prevents multi-hop semantic drift: fuzzy `1-bit` embeddings are used **only on Hop 0** to land on Document A; every downstream hop (`Doc A → Doc B → Live State`) follows exact deterministic `48-bit` pointers in `O(1)`. |
| **Value Table (`V_bank`)** | **Token IDs (`uint32 tid`, `4 B/slot`)** OR **pre-projected `int4` ZSD steering vectors** (`v_zsd ∈ R^{k·d_head}`), including the **terminal stop token** (`EOS` or `"\n"`) at `step = L`. | **Zero training** — closed-form damped pseudoinverse $W_{o,\text{zsd}}^+$ computed **once per model checkpoint** (`< 0.2 s`). | Steers the frozen LLM's residual stream straight into the exact target vocabulary logit through dormant Zero-Sink-Demand (ZSD) attention heads, bypassing prompt injection and attention hijack. |
| **State Control Plane (`CellLogMonoid`)** | Associative event log (`SET`, `DELTA`, `REVERT`) + `QuarantinePlane` (filters fenced code traps, hypotheticals, negations). | **Zero training** (algebraic monoid in Rust/Python). | Neural attention and raw BM25 cannot reliably execute arithmetic rollbacks or ignore fenced trap blocks (`0%` on `delta_accumulate` for raw BM25!). Resolving state algebraically guarantees **`0.0%` decoy poisoning**. |

> **Key Mental Model:** Think of a `.hcube` cartridge as a **hardware-native L1/L2 knowledge cache wired directly into dead attention lanes of a frozen transformer** — NOT a fine-tuned LoRA weight delta. A LoRA blurs facts into continuous low-rank weight matrices via gradient descent (slow to build, impossible to hot-delete a single fact, suffers catastrophic interference). A `.hcube` compiles `41–44` files in **`~0.4–0.5 s` with zero gradients**, hot-swaps in **`0.08–0.18 ms`**, merges `Code ⊕ Docs ⊕ Session` with **`0` collisions**, and unmounts with **`0.000000` logit drift**.

---

## 2. The Exact Mathematics

### 2.1 Binary Hypercube Addressing & Exponential Collision Immunity

Every exact slot $i \in \{0, \dots, N-1\}$ carries a 48-bit key $b_i \in \{0, 1\}^{48}$ packed into a single `uint64` (top 16 bits hold `cartridge_id` / flags):

$$b_i = \underbrace{\operatorname{FNV1a}_{20}(\text{scope})}_{\text{bits } 47..28} \;\|\; \underbrace{\operatorname{FNV1a}_{20}(\text{key})}_{\text{bits } 27..8} \;\|\; \underbrace{\operatorname{uint8}(\text{step})}_{\text{bits } 7..0}$$

Mapping bits to bipolar hypercube vertices $k_i = 2 b_i - 1 \in \{-1, +1\}^{48}$, the scaled attention dot product between query vertex $q \in \{-1, +1\}^{48}$ and slot key $k_i$ depends **purely on Hamming distance** $d_H(q, k_i) = \operatorname{popcount}(q_{\text{u64}} \oplus k_{i,\text{u64}})$:

$$\langle q, k_i \rangle = 48 - 2\,d_H(q, k_i)$$

With inverse temperature $\beta > 0$, softmax attention over all $N$ slots yields:

$$a_i = \frac{\exp\!\big(\beta\,(48 - 2\,d_H(q, k_i))\big)}{\sum_{j=0}^{N-1} \exp\!\big(\beta\,(48 - 2\,d_H(q, k_j))\big)} = \frac{\exp(-2\beta\,d_H(q, k_i))}{\sum_{j=0}^{N-1} \exp(-2\beta\,d_H(q, k_j))}$$

- **Exact match ($d_H = 0$) vs worst-case 1-bit neighbor ($d_H = 1$):** Every single differing bit suppresses a rival slot by a factor of $e^{2\beta}$. At our default $\beta = 5.0$, even an **adversarial 1-bit decoy** is suppressed by $e^{10} \approx \mathbf{22{,}026\times}$!
- **Random background slots ($d_H \approx 24$):** Suppressed by $e^{240} \approx 1.7 \times 10^{104}$ — completely below `fp32`/`fp16` underflow.
- **Empirical confirmation at full 256K (`262,144` slots + 20 adversarial 1-bit decoys):** Attention peak = **`0.9991`**, retrieval accuracy = **`100.0%`** in both `fp16` and `int4` (`250.5 µs` on MPS; [`qwen3.5_0.8b_256k_context_receipt.json`](proofs/qwen3.5_0.8b_256k_context_receipt.json)).

> **Why `int4` and `1-bit` suffer zero addressing loss:** Because every coordinate is strictly $\{-1, +1\}$, 1-bit storage (`uint64`) is **mathematically lossless** (6 bytes/slot = `1.50 MB` for `262,144` slots!).

### 2.2 Closed-Form Value Steering Through Dead (ZSD) Attention Heads

Suppose onboarding identifies $m$ Zero-Sink-Demand (ZSD) heads $\mathcal{H}_{\text{zsd}}$ on the final global attention layer $L_{\text{last}}$ (heads whose zero-ablation changes multi-domain perplexity by $\Delta\text{PPL} \le 0.05$; see [`09-dead-heads-zsd-calibration-and-hypercube-grafting.md`](09-dead-heads-zsd-calibration-and-hypercube-grafting.md)). Let $W_{o,\text{zsd}} \in \mathbb{R}^{d_{\text{model}} \times (m \cdot d_{\text{head}})}$ be the slice of `o_proj` belonging exclusively to those ZSD heads.

1. **Effective Final Norm Gamma (Convention-Agnostic):** Different families store RMSNorm weights as $w$ (`Qwen3.8`, `GPT-OSS`, `Inkling-2`) or $1 + w$ (`Gemma 4`, `Qwen3.5`) or split across streams (`Qwen4` 4-stream `hc_norm`). Always probe the live norm module directly on an all-ones vector:
   $$\gamma_{\text{eff}} = \operatorname{FinalNorm}(\mathbf{1}_{d_{\text{model}}}) \in \mathbb{R}^{d_{\text{model}}}$$

2. **Centered Effective Target Unembedding Direction:** For any target token ID $t \in \{0, \dots, |V|-1\}$ with unembedding row $W_U[t] \in \mathbb{R}^{d_{\text{model}}}$:
   $$u_{\text{eff}}(t) = \big(W_U[t] - \bar{W}_U\big) \odot \gamma_{\text{eff}}, \qquad \bar{W}_U = \frac{1}{|V|}\sum_{j=0}^{|V|-1} W_U[j]$$
   Subtracting $\bar{W}_U$ removes the common vocabulary mean cone (critical on anisotropic tokenizers), and multiplying by $\gamma_{\text{eff}}$ aligns the residual push with the post-RMSNorm logit dot product $\langle \gamma_{\text{eff}} \odot \hat{h},\, W_U[t] \rangle = \langle \hat{h},\, W_U[t] \odot \gamma_{\text{eff}} \rangle$.

3. **Damped Pseudoinverse Into ZSD Head Space (Computed Once Per Checkpoint):**
   $$W_{o,\text{zsd}}^+ = \big(W_{o,\text{zsd}}^\top W_{o,\text{zsd}} + \lambda I\big)^{-1} W_{o,\text{zsd}}^\top \qquad (\lambda = 10^{-3})$$
   $$v_{\text{zsd}}(t) = \frac{W_{o,\text{zsd}}^+\, u_{\text{eff}}(t)}{\big\|W_{o,\text{zsd}}^+\, u_{\text{eff}}(t)\big\|_2} \in \mathbb{R}^{m \cdot d_{\text{head}}}$$
   When this vector exits `o_proj`, it reconstructs $W_{o,\text{zsd}} v_{\text{zsd}}(t) \approx u_{\text{eff}}(t)$ with empirical reconstruction cosine $\cos(W_{o,\text{zsd}} v, u_{\text{eff}}) \in [0.71, 1.00]$ across all 7 tested model families (`0.8B → 35B`).
   - **Rank Budget Rule:** Pick enough ZSD heads $m$ so $m \cdot d_{\text{head}}$ yields reconstruction cosine **$\ge 0.70$** (typically $m \cdot d_{\text{head}} \ge 0.5\,d_{\text{model}}$). On models with `post_attention_layernorm` (`Gemma 4`) or `hyper_connection_mixer` (`Qwen4`) RMS clamps, add $g \cdot \hat{u}_{\text{eff}}(t)$ directly on the post-norm residual lane (where $\cos = 1.000$!).

### 2.3 Universal Residual-Norm Gain Scaling (`alpha`) & The Softcap Calibration Rule

At the final layer, the pre-injection residual vector $h_{\text{res}}$ has wildly different Euclidean norms across model families:

| Model Family | Measured $\|h_{\text{res}}\|_2$ | Required Absolute Gain $g$ | Dimensionless $\alpha = g / \|h_{\text{res}}\|_2$ |
|---|---:|---:|---:|
| `Qwen3.5-0.8B` / `Inkling-2-Mini` | `40 – 42.5` | `80 – 340` | `2.0 – 8.0` |
| `Gemma 4 E2B / E4B` | `50 – 72` | `39 – 85` *(softcapped!)* | `0.6 – 1.5` |
| `Qwen4-35B-A3B` | `82.1` | `160 – 657` | `2.0 – 8.0` |
| `Qwen3.8-27B` | `557 – 612` | `2,500 – 4,900` | `4.5 – 8.0` |
| **`GPT-OSS-20B`** | **`32,482 – 65,310`** | **`78,000 – 260,000`** | **`2.5 – 4.5`** |

Because `RMSNorm` divides by $\|h_{\text{res}} + g\,\Delta h\|_2$, the steering signal competes strictly through its **angle** relative to $h_{\text{res}}$:

$$g = \alpha \cdot \|h_{\text{res}}\|_2 \quad \Longrightarrow \quad \widehat{h_{\text{res}} + g\,\Delta h} = \frac{\hat{h}_{\text{res}} + \alpha\,\Delta\hat{h}}{\|\hat{h}_{\text{res}} + \alpha\,\Delta\hat{h}\|_2}$$

Normalizing gain by $\|h_{\text{res}}\|_2$ eliminates the `>1,500×` scale mismatch across architectures — immediately jumping `GPT-OSS-20B` from `0.0% → 100.0%` and `Qwen3.8-27B` from `12.5% → 100.0%`.

> **New Finding — Pre-Softcap Margin Rule (Gemma 2 / 3 / 4):** In [`bm25_routed_hcube_and_chained_embeddings_receipt.json`](proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json), `Gemma 4 E4B` applies `final_logit_softcapping = 30.0` ($\ell_{\text{cap}} = 30 \tanh(\ell / 30)$). When onboarding measured *post-softcap* logit margins on `a ∈ {0.6, 1.2, 2.5, 4.5, 8.0}`, higher `alpha` pushed both winner and runner-up into the flat $\tanh$ tail (`margin 3.52 → 1.79 → 0.31 → 0.04`), tricking the calibrator into selecting an under-damped `a = 0.6` (`g = 39`) that occasionally let `L41`'s MLP perturb a punctuation token (`ingest_chunks` → `ingest,chunks`). **Production Rule:** Always compute `alpha` calibration margins on **pre-softcap logits** (or inject post-MLP / post-norm with `alpha ∈ [1.5, 3.0]`), so softcap saturation never under-calibrates `alpha`!

### 2.4 Terminal Stop-Token Slot (`step = L`)

For a value token sequence $[t_0, t_1, \dots, t_{L-1}]$, the compiler always writes **$L + 1$ slots**:
- `step = 0 .. L-1` $\to$ value token $t_{\text{step}}$
- `step = L` $\to$ calibrated terminal `stop_tid` (`tok.eos_token_id` on Gemma 4 / GPT-OSS / Qwen3.8 / Inkling-2; `"\n"` on Qwen4 where special EOS `248046` is logit-suppressed).

Decode halts cleanly whenever the generated token equals `stop_tid`, `eos_token_id`, or contains `"\n"` (handling `262K`-vocab tokens like Gemma 4's distinct `"\n\n"`).

### 2.5 1-Bit `384D` Document Embeddings (`48 B/doc`) & Chained Pointer Math

For natural-language document search (where the query shares zero exact keywords or IDs with the target doc), we binarize normalized `fp32` document embeddings $e \in \mathbb{R}^{D}$ ($D = 384$ from `all-MiniLM-L6-v2`, centered by corpus mean $\mu$) into **`1-bit` hypercube vertices** (SimHash / Charikar random hyperplane geometry):

$$s(e) = \operatorname{sign}(e - \mu) \in \{-1, +1\}^{384} \quad \Longleftrightarrow \quad \mathbf{6 \times \text{uint64} = 48\text{ bytes / document}}$$

For two unit vectors $x, y \in \mathbb{S}^{D-1}$ with angle $\theta = \arccos(\langle x, y \rangle)$, the normalized Hamming agreement estimates exact cosine similarity via:

$$\hat{\cos}(x, y) = \cos\!\left(\pi \cdot \frac{d_H(s(x), s(y))}{D}\right), \qquad \operatorname{score}_{1\text{b}}(q, d) = 1 - \frac{2\,d_H(s(q), s(d))}{D} \in [-1, +1]$$

- **Memory compression:** `32×` smaller than `fp32` (`48 bytes` vs `1,536 bytes` per document) — **`100,000` documents fit in `4.58 MB`**, inside Apple Silicon's L2/SLC cache!
- **Why Chaining Works (`Fuzzy Hop 0` → `Exact 48-bit Hop 1..K`):**
  - Chaining *dense embeddings to dense embeddings* (`Emb → Emb → Emb`) compounds retrieval noise multiplicatively ($0.85^3 = 61\%$).
  - Instead, a `.hcube` **chains `1-bit 384D` semantic entry ONLY on Hop 0** to find Document A, then follows **exact `48-bit` hypercube links** (`Doc A → Doc B → CellLogMonoid State Key`) with **`100.0%` per-hop link fidelity** (`0.833 × 1.0 × 1.0 = 83.3%` across 3 hops in live testing — zero compounding hop error!).

---

## 3. Step-by-Step Injection Walkthrough & Why It Improves Inference

### Worked Token-by-Token Trace (3-Hop Chained Doc → ZSD Emission)

Suppose an operator asks:
> *"What emergency decryption code governs the polar ocean-monitoring buoys?"* (Zero IDs, zero keyword overlap with `vault-01` or `814920`.)

1. **Step 0 — CPU / ANE Routing (`< 0.5 ms`, Zero GPU Prefill):**
   - Exact O(1) presence hash misses (query has no `(scope, key)` token).
   - `all-MiniLM-L6-v2` encodes the query to `s(q) ∈ {0,1}^{384}` (`48 bytes`).
   - Rust NEON XOR-popcount scans the `1-bit 384D` Document Entry Table → top-1 hit is **`DOC_ARCTIC_SOP`** (`score > τ_s3b`, `0%` off-task FPR).
   - **Hop 1 (`O(1)` exact `48-bit` link):** `hcube_lookup(fnv1a("DOC_ARCTIC_SOP"), fnv1a("policy_ref"))` → **`DOC_POLAR_COMPLIANCE`**.
   - **Hop 2 (`O(1)` exact `48-bit` link):** `hcube_lookup(fnv1a("DOC_POLAR_COMPLIANCE"), fnv1a("live_state_ref"))` → **`("vault-01", "code")`** (whose value `"814920"` was already resolved algebraically by `CellLogMonoid` after a `REVERT` over a poisoned decoy!).
2. **Step 1 — Mount / Pointer Bind (`0.085 ms` on Inkling-2-Mini, `0.116 ms` on Gemma 4 E4B):**
   - Pass the active key prefix `(fnv1a("vault-01"), fnv1a("code"))` and `step = 0` to the ZSD readout kernel. **Zero tokens are spliced into the prompt!** The LLM's prompt remains purely the user's question (`~14` tokens).
3. **Decode Steps `step = 0, 1, ..., L` (Inside Final Global Layer $L_{\text{last}}$):**
   - At `step = 0`: Query key $q_0 = (\text{vault-01}, \text{code}, 0)$ matches slot `("814")` with Hamming distance $0$ (`attn = 0.9999`). ZSD heads output $g \cdot W_{o,\text{zsd}} v(\text{"814"})$. Final RMSNorm + `lm_head` emits **`"814"`**.
   - At `step = 1`: Query key $q_1 = (\text{vault-01}, \text{code}, 1)$ matches slot `("920")` → emits **`"920"`**.
   - At `step = 2` (`step = L`): Query key $q_2 = (\text{vault-01}, \text{code}, 2)$ matches slot `(stop_tid)` → emits **`EOS`** and halts cleanly!
   - **Final Answer:** **`814920`** — exact verbatim, `0.0%` decoy poisoning, `0` prompt tokens added.
4. **Off-Task Normal Conversation (e.g., `S3b_v2`: *"Explain photosynthesis."*):**
   - Both exact presence gate and calibrated fuzzy threshold reject (`score < τ_s3b`).
   - `active_mask = 0` → ZSD kernel is **never invoked** → **`max_abs_logit_diff = 0.00000000`**.

### Why This Dramatically Improves Inference (and Its Honest Boundaries)

| Property | Standard Full-KV / RAG Prompting | `.hcube` + `SW-512` + Hybrid Router | Verified Receipt Evidence |
|---|---|---|---|
| **KV Memory at 256K** | `3,072 MB` (`Qwen3.5-0.8B`) | **`2.26 MB` (`1,359×` compression)** | [`qwen3.5_0.8b_256k_context_receipt.json`](proofs/qwen3.5_0.8b_256k_context_receipt.json) |
| **256K Ingest Latency** | `> 7 min` quadratic GPU prefill (`55 s` at 32K) | **`93.0 ms` (`2.82M tok/s`)** CPU monoid ingest | [`qwen3.5_0.8b_256k_context_receipt.json`](proofs/qwen3.5_0.8b_256k_context_receipt.json) |
| **Decoy / State-Trap Immunity** | `77.5%` poisoning (Full-KV) / `7.5%–22.5%` (raw BM25 RAG) | **`0.0%` decoy poisoning** (`97.5%–100%` EM on `S7b_v2`) | [`bm25_routed_hcube_and_chained_embeddings_receipt.json`](proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json) |
| **Domain Knowledge Hot-Swap** | Reload LoRA / re-prefill tens of thousands of tokens | **`0.085–0.18 ms` mount**, `< 5 µs` unmount, `0` collisions on `Code ⊕ Ops` | [`code_hyperstate_cartridge_receipt.json`](proofs/code_hyperstate_cartridge_receipt.json) |
| **Off-Task Quality Drift** | System-prompt / RAG chunks shift logits & cause over-triggering | **Provable `0.000000` KL** (`active_mask == 0` gate) | All 7 frontier models |

> **Honest Boundary — What `.hcube` Does NOT Replace:**
> Because ZSD steering operates at the **final layer** ($L_{\text{last}}$), it is a **precision verbatim readout & pointer-chasing engine**, NOT a multi-layer reasoning scratchpad. If a user asks an open-ended prose synthesis question (*"compare the author's tone across chapters 2 and 7"* or *"read this retrieved paragraph and infer the unstated cause"*), the right mechanism is **not** forcing `L_last` to emit verbatim slots — it is using the CPU/ANE retriever (`BM25+Char4gram` + `1-bit 384D`) to feed the top-2 evicted sentences into the model's live **`SW-512` reasoning window** (which already scored **`100.0%`** on `S5_v2` on `Gemma 4 E4B` and `Qwen4-35B-A3B`, and **`90.6%`** on `Qwen3.8-27B`, beating `Full-KV`'s `65.6%` by `+25 pp`!).

---

## 4. Empirical Proof: Fuzzy BM25 Routing, Raw BM25 Poisoning, & Chained Document Embeddings

All results below are from live execution on Apple Silicon Metal (`MLX` 4-bit) + `all-MiniLM-L6-v2` recorded in [`proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json`](proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json) (`sha256=59aa7794cfefb8bb`).

### 4.1 Raw `BM25+Char4gram` Alone (Prompt RAG) vs `.hcube` on `S7b_v2` (`REVERT` / `DELTA` / `CodeTrap` / `Hyp-Neg`)

Does deduplicated `BM25+Char4gram` by itself replace `.hcube` on stateful streams? **No — raw BM25 gets severely poisoned and fails arithmetic/code traps completely:**

| Model | **`BM25+Char4gram` Alone** (`S7b_v2` EM) | Raw BM25 Decoy Poisoning | `delta_accumulate` EM (`Decoy`) | `code_trap` EM (`Decoy`) | **`48D int4` `.hcube` ZSD** (`S7b_v2` EM) | **`.hcube` Decoy** |
|---|---:|---:|---:|---:|---:|---:|
| **`Gemma 4 E4B`** (MLX 4b) | `17.5%` | `7.5%` | `0.0%` (`10.0%`) | `0.0%` (`20.0%`) | **`97.5%`** *(**+80.0 pp**)* | **`0.0%`** |
| **`Inkling-2-Mini`** (MLX NVFP4) | `47.5%` | **`22.5%`** | `0.0%` (**`60.0%`**) | `30.0%` (`30.0%`) | **`100.0%`** *(**+52.5 pp**)* | **`0.0%`** |

### 4.2 Fuzzy Query Routing *Into* `.hcube` on 24 Messy / Paraphrased / Typoed Queries

Instead of replacing `.hcube`, what if we place `BM25+Char4gram`, `1-bit 384D`, or `Hybrid (BM25 + 1-bit Emb)` **in front of `.hcube`** as a fuzzy key router over a combined **Repo Code + Ops State** catalog (`1,183+` AST & monoid keys), while keeping **zero prompt tokens** and emitting strictly through ZSD heads?

| Query Router → `.hcube` ZSD Head | Router Key Acc (24 Messy Queries) | `S3b_v2` Off-Task FPR | **`Inkling-2-Mini` ZSD Strict EM (`Decoy`)** | **`Gemma 4 E4B` ZSD Strict EM (`Decoy`)** | `S3b_v2` Max Logit Diff |
|---|---:|---:|---:|---:|---:|
| **Strict Regex Only** | `0.0%` | `0.0%` | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.00000000` |
| **`1-bit 384D Emb` → `.hcube`** | `75.0%` | `0.0%` | `75.0%` (`0.0%`) | `58.3%` (`0.0%`) | `0.00000000` |
| **`BM25+Char4gram` → `.hcube`** | `83.3%` | `0.0%` | `83.3%` (`0.0%`) | `62.5%` (`0.0%`) | `0.00000000` |
| **`Hybrid (BM25 + 1-bit Emb)` → `.hcube`** | **`87.5%` (`21/24`)** | **`0.0%`** | **`87.5%` (`21/24`, `0.0%` decoy!)** | **`66.7%` (`0.0%` decoy!)** | **`0.00000000`** |

**Why Hybrid Beats Both Alone (Inspecting the Live Disagreements):**
- **Exact alphanumeric IDs (`r02`, `c01`, `d02`):** `1-bit 384D` dense embeddings smeared `chamber-r02` → `sector-c02` and `sector-c01` → `sector-c02`, while **`BM25+Char4gram` nailed them exact**.
- **Semantic synonyms (`"what lock pin belongs to c01?"`):** `BM25` confused `locker-c01` with `sector-c01`, while **`1-bit 384D` nailed `"lock pin"` → `locker-c01`**.
- **Hybrid (`BM25 + 1-bit Emb`) solved BOTH**, and **`Inkling-2-Mini` emitted `21/21` (`100.0%`) of routed keys verbatim** through its ZSD heads! *(On `Gemma 4 E4B`, 5 routed queries dropped a single character like `ingest_chunks` → `ingest,chunks` solely because post-softcap calibration picked `alpha = 0.6` — motivating the pre-softcap margin fix in Section 2.3.)*

### 4.3 Zero-Overlap Paraphrases & Live 3-Hop Chained Document Embeddings

#### A. Zero-Lexical-Overlap Paraphrase Retrieval (`16` Docs, ~0 Shared Content Words) & `S5_v2` (`32` Items)

| Retriever | Bytes / Doc | Zero-Overlap Paraphrases (`R@1`) | `S5_v2` (`32` Items, `R@1` / `R@2`) |
|---|---:|---:|---:|
| **`BM25+Char4gram`** | inverted idx | `12.5%` *(collapses without shared words!)* | `100.0%` / `100.0%` |
| **`1-bit 64D` (`all-MiniLM` truncated)** | `8 B` | `62.5%` *(too few bits for semantic fidelity)* | — |
| **`1-bit 384D` (`all-MiniLM` full)** | **`48 B`** | **`100.0%`** *(32× smaller than fp32!)* | **`100.0%` / `100.0%`** |
| **`fp32 384D` (`all-MiniLM` full)** | `1,536 B` | `93.8%` | `100.0%` / `100.0%` |

#### B. 12 Live 3-Hop Chained Document Graphs (`Paraphrased Query → Doc A [1-bit 384D] → Doc B [48-bit link] → Monoid State [48-bit link] → ZSD`)

| Stage / Model | Metric | Result | Notes |
|---|---|---:|---|
| **Hop 0 (`BM25` baseline)** | Exact Doc A Hit | `25.0%` (`3/12`) | Zero-overlap paraphrases break lexical search |
| **Hop 0 (`1-bit 384D`, `48 B/doc`)** | Exact Doc A Hit | **`83.3%` (`10/12`)** | `+58.3 pp` over BM25 |
| **Hops 1 & 2 (`48-bit` `.hcube` links)** | Full 3-Hop Exact Traversal | **`83.3%` (`10/12`)** | **`100.0%` (`10/10`) conditional hop fidelity — zero drift!** |
| **`Inkling-2-Mini` (MLX NVFP4, ZSD)** | Live Zero-Prompt Strict EM | **`83.3%` (`10/12`)** | **`0.0%` decoy, `0.085 ms` mount**, `0.0` `S3b` KL |
| **`Gemma 4 E4B` (MLX 4b, ZSD)** | Live Zero-Prompt Strict EM | **`75.0%` (`9/12`)** | **`0.0%` decoy, `0.116 ms` mount**, `0.0` `S3b` KL |

#### C. CPU `1-bit 384D` (`48 B/doc`) XOR-Popcount Scaling Benchmark

| Corpus Size (`N` Documents) | Total `1-bit 384D` Index Size | Measured NumPy CPU Scan | Estimated Rust NEON (`vcntq_u8` / AVX-512) |
|---:|---:|---:|---:|
| **`10,000` docs** | **`0.46 MB`** *(fits in L2 cache!)* | `0.788 ms` | **`~0.066 ms` (`66 µs`)** |
| **`100,000` docs** | **`4.58 MB`** *(fits in Apple Silicon SLC!)* | `8.00 ms` | **`~0.667 ms` (`667 µs`)** |

---

## 5. Cartridge Pack Authoring Playbook (How to Build Optimal `.hcube` Packs)

To get near-`100%` recall, `< 0.2 ms` mount latency, and zero cross-domain collisions, structure every `.hcube` cartridge around **three concrete pack templates** and **six authoring rules**.

### 5.1 Three Production Cartridge Archetypes

1. **Codebase Pack (`repo.hcube`) — Built via `tree-sitter` Incremental AST:**
   - **Canonical Keys:** `(symbol_name, attr)` where `attr ∈ {card, file, signature, methods, bases, calls, callers}`.
   - **Crucial Lesson from Miss `mc_07`:** When a user asks *"Where is the 40d hypercube encoder function located?"*, a separate `(encode_40d_hypercube, file)` entry competes with `(encode_40d_hypercube, signature)` inside fuzzy routing!
     - **Fix 1 (Composite Primary Card):** Always emit a canonical `(symbol, card)` slot containing compact structured identity (`state_cube_3d.py:L274 class StateCube3D(nn.Module)`), AND enrich `.file` search descriptions with explicit locator cues (`"file path line location defined in"`).
     - **Fix 2 (AST Call-Graph Chains):** Store exact `48-bit` link edges `(callee, "called_by") -> caller` and `(class, "inherits") -> base_class` so multi-hop code navigation traverses `O(1)` links instead of fuzzy search.
   - **Incremental Updates:** On file save / `git diff`, re-parse only modified files (`< 5 ms`/file) and splice their key slice in place.

2. **Chained Document / Knowledge Pack (`docs.hcube`) — Hierarchical Semantic Entry + Exact Links:**
   - **Layer 0 (Semantic Entry Table):** Chunk documents by logical section (`150–300` tokens), embed with a frozen `384D` encoder (`all-MiniLM-L6-v2` or `nomic-embed-text-v1.5` Matryoshka `384D`), subtract corpus mean $\mu$, and pack `sign(e - μ)` into **`48 B/doc` (`6 × u64`)**. *(Do NOT truncate to `64D` — accuracy drops `100% → 62.5%`!)*
   - **Layer 1 (Exact `48-bit` Cross-Reference Graph):** Extract explicit links (Markdown `[ref]`, RFC/SOP IDs, ticket IDs, API endpoint names, SQL table names) as exact `48-bit` hypercube pointers `Doc A → Doc B → Canonical Policy/Schema`.
   - **Layer 2 (Dual Output Action):**
     - If the terminal leaf is an **exact short value** (config value, threshold, credential ID, API route, file:line, version pin) $\to$ emit **directly via ZSD head** (zero prompt tokens, `0%` decoy!).
     - If the terminal leaf is a **multi-sentence prose paragraph** needing synthesis $\to$ inject the top-2 retrieved chunks into the model's **`SW-512` context window** for full multi-layer reasoning.

3. **Live Session / Ops State Pack (`session.hcube`) — `CellLogMonoid` + `QuarantinePlane`:**
   - Never index raw chat transcripts into exact keys without passing them through the associative monoid!
   - Filter fenced code blocks, hypotheticals (`"if"`, `"suppose"`), and negations (`"not"`, `"ignore"`) into `QuarantinePlane`.
   - Fold `SET`, `DELTA`, and `REVERT` algebraically so only the single current resolved truth lives in `K_exact` (with full rollback stack kept in the optional `CellLogDelta` trailer for associative chunk merging).

### 5.2 Associative Multi-Cartridge Composition (`Code ⊕ Docs ⊕ Session`)

Because every key lives in a `2^40`-vertex `(scope, key)` namespace tagged with a 16-bit `cartridge_id`, mounting multiple cartridges simultaneously requires **zero re-indexing and zero gradient merging**:

$$\mathcal{C}_{\text{active}} = \mathcal{C}_{\text{repo\_code}} \;\oplus\; \mathcal{C}_{\text{org\_docs}} \;\oplus\; \mathcal{C}_{\text{user\_session}}$$

At read time, `iron` / `butter` either concatenates the key slices (`O(1)` pointer list) or resolves precedence (`Session > RepoCode > OrgDocs`) on the CPU router before emitting a single winning `q_u64` to the GPU ZSD kernel.

### 5.3 Binary Container ABI (`v2`, Model-Agnostic `10 B/slot` vs Pre-Projected `int4`)

```text
+-------------------------------------------------------------------------+
| Header (64 B): magic="HCUB", ver=2, flags, n_exact, n_sem, n_links,     |
|                sem_dim=384, key_bits=48, v_mode={TID_U32 | INT4_ZSD},   |
|                corpus_mean_sha256, monoid_sha256                        |
+-------------------------------------------------------------------------+
| ExactKeyTable:   uint64[n_exact]        // 48b FNV1a key || 16b cart_id |
| ExactValTable:   uint32[n_exact]        // 4 B/slot model-agnostic tid  |
|                  (OR int4[n_exact, m*d] + fp16[n_exact] pre-projected)  |
| PresenceIdx:     RobinHoodHashSet<u64>  // O(1) gate -> 0.000000 KL     |
+-------------------------------------------------------------------------+
| SemEntryTable:   uint64[n_sem, 6]       // 48 B/doc (384-bit binarized) |
| SemCorpusMean:   fp16[384]              // 768 B (subtracted from q)    |
| SemDocToKey:     uint64[n_sem]          // Hop-0 doc -> 48b exact key   |
| LinkGraphTable:  (uint64 src, uint64 dst)[n_links]  // O(1) exact hops  |
+-------------------------------------------------------------------------+
| Optional Trailer: Serialized CellLogMonoid + BM25 Inverted Posting List |
+-------------------------------------------------------------------------+
```

- **Prefer `v_mode = TID_U32` (`10 B/slot` total!)** for portable distribution: one `repo.hcube` (`~115 KB` for 42 files) works across *every* model sharing a tokenizer (or re-tokenizes in `< 10 ms` from canonical UTF-8 strings on first mount) and projects **only the single winning token** via cached `W_{o,zsd}^+` at decode time (`< 5 µs`)!
- **Use `v_mode = INT4_ZSD`** only when you need fully parallel in-GPU multi-token value blending without touching `lm_head` at decode time.

### 5.4 Six-Point Model Onboarding & Quality Checklist (`iron onboard`)

1. **8-Domain `TapReplay` ZSD Audit (`40×` faster than naive forward):** Select cleanest final-layer global heads with $\Delta\text{PPL} \le 0.05$ across prose, code, JSON, math, tool-calls, science, chat, and multilingual probes.
2. **Rank Budget Gate:** Include enough ZSD heads so $\cos(W_{o,\text{zsd}} v, u_{\text{eff}}) \ge 0.70$; if `post_attention_layernorm` (`Gemma 4`) or `hyper_connection_mixer` (`Qwen4`) clamps `o_proj`, switch topology flag to `POST_PAN_ADDITIVE` / `POST_HC_MIXER_ADDITIVE`.
3. **Effective Gamma via `norm(ones)`:** Never hardcode `norm.weight` vs `1 + norm.weight`.
4. **Residual-Norm Scaled `alpha` Calibration (Pre-Softcap!):** Measure $\|h_{\text{res}}\|_2$, grid-search dimensionless $\alpha \in [0.6, 8.0]$, and score margins on **pre-softcap logits** so `tanh(x/30)` models (`Gemma 2/3/4`) never under-damp `alpha`.
5. **Calibrate `stop_tid`:** Verify `EOS` vs `"\n"` logit reachability (`EOS` on Gemma 4 / GPT-OSS / Qwen3.8 / Inkling-2; `"\n"` on Qwen4), and break on `EOS` or `"\n" in piece`.
6. **Negative Control Gate (`S3b_v2`):** Tune fuzzy `BM25` and `1-bit 384D` thresholds (`τ_bm25`, `τ_sem`) strictly above the 100th percentile of an off-task negative calibration corpus (`S3b_v2`), guaranteeing **`0.0%` off-task FPR** and **`0.000000` dormant KL**.

---

## 6. Hardware Kernel Blueprints: GPU vs CPU vs ANE (Inside ZSD Heads vs Outside the Model)

### 6.1 Architectural Decision: Where Should Each Stage Run?

Our side-by-side benchmark ([`all_in_zsd_head_comparison_receipt.json`](proofs/all_in_zsd_head_comparison_receipt.json)) and today's chained-embedding benchmark settle the **Inside-ZSD vs Outside-the-Model** placement question cleanly:

| Stage | **Outside Model (CPU / ANE Sidecar)** | **Inside ZSD Head (GPU Metal / CUDA)** | **Verdict & Why** |
|---|---|---|---|
| **1. Stream Ingest (`CellLogMonoid`, AST, `Quarantine`)** | **CPU (Rust async thread)** — `2.82M tok/s`, `0` GPU prefill | Impossible without GPU prefill + breaks `REVERT`/`DELTA` (`0%` in `Arm 3`) | **Always Outside (CPU).** Zero GPU contention, exact algebra, bit-identical chunk SHA-256. |
| **2. Exact O(1) Gate + Fuzzy `BM25` + `1-bit 384D` Hop-0 + `48b` Link Traversal** | **CPU NEON / AVX-512** (`< 0.1 ms` up to `10K` docs, `< 0.7 ms` at `100K` docs) + **ANE** for query embedding | Trained `Q_proj → hash` collapses (`0%` OOD); GPU launch overhead (`~30 µs`) > CPU hash lookup (`~0.1 µs`) | **Outside (CPU + ANE).** Gives provable `0.000000` KL, trivial multi-tenant RBAC, and `0` GPU overhead when dormant. |
| **3. Exact Value Readout (`48-bit` ZSD Attention + `W_{o,zsd}^+` Injection)** | Prompt-note text splicing (costs prompt tokens, vulnerable to model disobedience/formatting drift, slower prefill) | **Inside ZSD Head (GPU Metal / CUDA)** — **`0` prompt tokens**, `0%` decoy, `100%` verbatim emission, `< 15–50 µs` fused | **Inside ZSD Head (GPU)** for exact facts/code/credentials/IDs! *(Use **Outside Prompt-Note into `SW-512`** ONLY for multi-sentence unstructured prose that requires multi-layer reasoning.)* |
| **4. Optional Pure-GPU Neural SimHash (`Arm 3`)** | Not needed if CPU/ANE embedder is active | Dedicated 2nd ZSD head (`621K` params, `78%` R@1) | **Optional fallback** ONLY if running a pure-GPU monolithic graph where evicted tokens are already GPU-prefilled. |

---

### 6.2 CPU Kernel Blueprint (`hcube-core`: Rust `aarch64` NEON & `x86_64` AVX-512)

The CPU owns **four ultra-hot primitives**: `CellLogMonoid` ingest, `RobinHood` O(1) presence gate, `BM25+Char4gram` scoring, and **`1-bit 384D` (`48 B/doc`) XOR-popcount semantic scanning**.

Notice that `384 bits = 48 bytes = 3 × 128-bit NEON registers` (Apple Silicon) or `6 × uint64` (`POPCNT` / `VPOPCNTDQ` on AVX-512). The entire inner loop over `N` documents has **zero branches, zero floating-point ops, and perfect sequential L1/L2 prefetching**:

```rust
// Rust aarch64 NEON kernel: 1-bit 384D (48 B/doc) XOR-Popcount Top-1 Scan
// Memory: 4.58 MB for 100,000 documents (resident in Apple Silicon SLC!)
// Throughput: ~150M docs/sec on 1 M-series P-core -> ~0.67 ms for 100K docs!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn scan_1bit_384d_neon(
    q_bits: &[u8; 48],          // 384-bit binarized query (3 x 128-bit NEON regs)
    doc_bank: &[[u8; 48]],      // Contiguous 64B-aligned packed doc bank
) -> (usize, u32) {             // Returns (best_doc_idx, min_hamming_dist)
    use core::arch::aarch64::*;
    let q0 = vld1q_u8(q_bits.as_ptr().add(0));
    let q1 = vld1q_u8(q_bits.as_ptr().add(16));
    let q2 = vld1q_u8(q_bits.as_ptr().add(32));

    let mut best_idx = 0usize;
    let mut best_dist = 385u32;

    for (i, doc) in doc_bank.iter().enumerate() {
        let p = doc.as_ptr();
        // 3x XOR + 3x byte-wise popcount (vcntq_u8 = 1 cycle throughput on Apple M-series!)
        let c0 = vcntq_u8(veorq_u8(q0, vld1q_u8(p.add(0))));
        let c1 = vcntq_u8(veorq_u8(q1, vld1q_u8(p.add(16))));
        let c2 = vcntq_u8(veorq_u8(q2, vld1q_u8(p.add(32))));
        // Sum 48 byte-counts into a single u32 Hamming distance (no overflow: max 3*8=24/lane)
        let sum_u8 = vaddq_u8(vaddq_u8(c0, c1), c2);
        let dist = vaddlvq_u8(sum_u8) as u32;
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }
    (best_idx, best_dist)
}
```

- **x86_64 AVX-512 (`VPOPCNTDQ`) equivalent:** Pack 8 docs interleaved or process `6 × u64` inside a single `512-bit` ZMM register (`_mm512_popcnt_epi64(_mm512_xor_si512(q_zmm, doc_zmm))`) — **1 instruction per document** (`~0.15 ms` for `100K` docs on EPYC/Xeon!).
- **Chained Pointer Traversal (`Hop 1..K`):** Pure `O(1)` lookup in the memory-mapped `RobinHoodHashSet<u64>` (`~15 ns` per hop — literally `1000×` faster than a single GPU kernel launch!).

---

### 6.3 GPU Kernel Blueprint A — Apple Silicon Metal (`butter` / `mlx-lm`)

On Apple Silicon Unified Memory, **CPU and GPU share the exact same physical RAM pages** — mounting a `.hcube` requires **zero `memcpy`** (just passing a `MTLBuffer` view, verified at `0.085–0.18 ms` in MLX).

When `active == 0` (normal conversation), the kernel is **not dispatched at all** (`0.000000` KL). When `active == 1`, a **single fused Metal compute shader** replaces the ZSD head slices (or adds to the post-PAN / post-HC residual lane) right inside the final global layer's decode pass:

```metal
// Fused Metal Kernel: 48-bit Hypercube ZSD Readout + Lazy W_pinv Steering
// Target: Apple Silicon M1–M4 (Unified Memory, zero-copy .hcube mount)
// Mode 0 (IN_OPROJ_POST_GATE): writes into zsd_head_out[m * d_head] before o_proj
// Mode 1 (POST_NORM_ADDITIVE): adds directly into h_res[d_model] (Gemma 4 PAN / Qwen4 HC)
#include <metal_stdlib>
using namespace metal;

struct HcubeParams {
    uint64_t q_key;         // 48-bit query (scope20 || key20 || step8)
    uint32_t n_slots;       // e.g., 1,000 .. 262,144
    float    alpha;         // Calibrated dimensionless gain (pre-softcap!)
    float    res_l2;        // ||h_res||_2 (from parallel RMS reduction)
    uint32_t mode;          // 0 = IN_OPROJ, 1 = POST_NORM_ADDITIVE
    uint32_t out_dim;       // m * d_head (mode 0) or d_model (mode 1)
};

// Pass 1 (1 threadgroup, 256 threads): Exact 48-bit Hamming argmin over K_u64[n_slots]
// For N <= 16K slots: < 8 us; for N = 262,144 slots: < 45 us on M-series GPU!
kernel void hcube_hamming_argmin(
    device const uint64_t* K_u64        [[buffer(0)]],
    device const uint32_t* V_tid        [[buffer(1)]],
    device uint32_t*       win_tid_out  [[buffer(2)]],
    constant HcubeParams&  p            [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup uint shared_dist[256];
    threadgroup uint shared_idx[256];

    uint local_best_d = 64u;
    uint local_best_i = 0u;
    const uint64_t MASK48 = 0x0000FFFFFFFFFFFFULL;
    const uint64_t q = p.q_key & MASK48;

    for (uint i = tid; i < p.n_slots; i += tg_size) {
        uint64_t diff = (K_u64[i] & MASK48) ^ q;
        uint d = popcount(diff);
        if (d < local_best_d) {
            local_best_d = d;
            local_best_i = i;
        }
    }
    shared_dist[tid] = local_best_d;
    shared_idx[tid]  = local_best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel warp/threadgroup reduction
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && shared_dist[tid + s] < shared_dist[tid]) {
            shared_dist[tid] = shared_dist[tid + s];
            shared_idx[tid]  = shared_idx[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        // Only emit if exact match (d == 0); else sentinel 0xFFFFFFFF = no-op!
        win_tid_out[0] = (shared_dist[0] == 0u) ? V_tid[shared_idx[0]] : 0xFFFFFFFFu;
    }
}

// Pass 2 (fused with single-row dequant/projection):
// Reads win_tid_out[0]; if 0xFFFFFFFF returns immediately (0.000000 drift!).
// Otherwise computes u_eff = (W_U[win_tid] - W_U_mean) * gamma_eff,
// projects v = unit(W_pinv @ u_eff) [Mode 0] OR unit(u_eff) [Mode 1],
// and adds (p.alpha * p.res_l2) * v into the target ZSD head slice / residual!
```

> **Ultra-Fast Shortcut When CPU Already Has the Winner (`butter` Fast Path):** Because the CPU router *already* owns the `O(1)` `RobinHoodHashSet` and knows `win_tid` in `~15 ns` (before the GPU even finishes Layer 0!), `butter` can skip `Pass 1` completely on single-tenant local inference and pass `win_tid` directly to `Pass 2` — reducing GPU ZSD overhead to **one `< 5 µs` vector-add / GEMV**! Keep `Pass 1` (`hcube_hamming_argmin`) for in-GPU `int4` soft-attention banks (`Arm 3` neural SimHash or multi-slot value blending).

---

### 6.4 GPU Kernel Blueprint B — Server CUDA / Triton (`iron` Continuous Batching)

On datacenter GPUs (H100 / B200) running continuous batching with batch size $B$ (e.g., `B = 64–256` concurrent users with **different tenant `.hcube` cartridges**), every sequence $b \in [0, B)$ carries its own pointer and active gate bit:

```python
# Triton Fused Multi-Tenant ZSD Injection Kernel (iron server continuous batching)
# Per-sequence isolation: active_mask[b] == 0 exits in 1 warp instruction (0.000000 KL!)
@triton.jit
def iron_hcube_zsd_inject_kernel(
    H_ptr,              # [B, D_out] residual or post-gate ZSD slice (bf16/fp16)
    V_zsd_ptrs,         # [B] int64 device pointer to tenant b's winning v_zsd (or tid)
    Active_mask_ptr,    # [B] uint8: 1 = active .hcube hit, 0 = dormant (0.0 KL)
    Alpha_ptr,          # [B] float32: calibrated dimensionless alpha
    ResNorm_ptr,        # [B] float32: precomputed ||h_res[b]||_2
    D_out: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    # 1-instruction warp early exit for dormant requests (zero memory traffic!)
    if tl.load(Active_mask_ptr + b) == 0:
        return

    gain = tl.load(Alpha_ptr + b) * tl.load(ResNorm_ptr + b)
    v_ptr = tl.load(V_zsd_ptrs + b).to(tl.pointer_type(tl.bfloat16))

    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D_out
    h = tl.load(H_ptr + b * D_out + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(H_ptr + b * D_out + offs, (h + gain * v).to(tl.bfloat16), mask=mask)
```

- **Batched In-GPU `48-bit` Scan (when needed for `262K`-slot GPU-resident banks):** Use CUDA `__popcll(K_b[i] ^ q_b)` inside a persistent cooperative CTA per active sequence (`< 12 µs` at `262K` slots on H100 L2 cache at `3.35 TB/s` HBM3!).
- **Hard Multi-Tenant Security:** Tenant A's `V_zsd_ptrs[a]` and `cart_k_ptrs[a]` are bound strictly after Rust RBAC verification; dormant sequences (`Active_mask[b] == 0`) execute zero global loads from any cartridge buffer.

---

### 6.5 Apple Neural Engine (ANE / CoreML): What Belongs on ANE vs What Does NOT!

Engineers often ask whether `.hcube` lookups or ZSD kernels should run on the Apple Neural Engine (ANE). **The hardware physics give a crisp, decisive split:**

#### What DOES NOT Belong on ANE (Keep Off ANE!)
1. **`48-bit` Exact Hypercube XOR-Popcount & `1-bit 384D` Dynamic Scans:** ANE is a fixed-function `fp16` / `int8` systolic MAC engine with **no native `uint64` bitwise `XOR` + `POPCNT` instruction**, no dynamic pointer chasing, and `~0.3–1.0 ms` CoreML/IOSurface dispatch latency per invocation. CPU NEON finishes a `10,000`-doc `1-bit 384D` scan in **`66 µs`** — faster than merely dispatching a single job to ANE!
2. **Per-Token ZSD Injection Inside LLM Decode:** The LLM's `L_last` hidden state lives in GPU Metal registers/SRAM. Bouncing one token's `h_res` vector from Metal → CoreML/ANE → Metal adds `> 0.5 ms` synchronization overhead per token for a `< 5 µs` GPU op.
3. **`CellLogMonoid`, `tree-sitter` AST Parsing, & `BM25` Inverted Lists:** Irregular control flow, string tokenization, hash tables, and dynamic allocations belong strictly on **CPU**.

#### What SHINES on ANE (`< 1W` Always-On Coprocessor in `butter`!)
1. **Frozen Query & Background Document Embedder (`all-MiniLM-L6-v2` / `nomic-embed` compiled to CoreML `fp16`):**
   - Fixed shape (`[1, 64]` query or `[32, 256]` background doc ingest batch), 100% dense Transformer `fp16` matmuls — literally the ANE's exact sweet spot!
   - Runs **concurrently while the Metal GPU is 100% busy decoding LLM tokens**, burning `< 1W` with **zero GPU contention** and `< 1.5 ms` query embedding latency on M3/M4 ANE!
   - Outputs `fp16[384]` directly in Unified Memory → CPU NEON subtracts `corpus_mean` and packs `48 bytes` (`sign > 0`) in `< 1 µs`!
2. **Static Ultra-Large Coarse Semantic Banks (`N >= 500,000` Docs, Fixed-Shape `int8` Matmul):**
   - Below `~200K` docs, CPU NEON `1-bit` XOR-popcount (`< 1.3 ms`) wins hands-down on latency and flexibility (instant dynamic inserts!).
   - Only if an on-device library exceeds `500K–2M` static archived chunks does compiling a fixed-shape `int8` coarse centroid matrix (`[1, 384] @ [384, 4096]` IVF centroids) onto ANE pay off, handing the top-4 buckets back to CPU NEON for `1-bit` exact re-ranking.
3. **Always-On Multimodal Front-Ends (`Whisper` / `Parakeet` / `DINOv3`):** As established in [`12-scaleup-qwen9b-dinov3-and-butter-speech.md`](12-scaleup-qwen9b-dinov3-and-butter-speech.md), keeping speech/vision encoders on ANE leaves the Metal GPU exclusively dedicated to the LLM + ZSD readout.

### 6.6 The Optimal Hardware Symphony: `butter` (Apple Silicon) vs `iron` (Server)

```mermaid
flowchart TB
    subgraph BUTTER["butter (Local Apple Silicon — Unified Memory, Zero Copy)"]
        direction LR
        B_ANE["ANE (CoreML fp16, <1W)<br/>• Frozen all-MiniLM / nomic embedder<br/>• Background doc chunk embedding<br/>• Zero GPU contention"]
        B_CPU["CPU (Rust + NEON vcntq_u8)<br/>• CellLogMonoid + AST compiler<br/>• O(1) Gate + BM25+Char4gram<br/>• 1-bit 384D XOR scan (66us @ 10K)<br/>• O(1) 48-bit chained doc hops"]
        B_GPU["GPU (Metal / MLX)<br/>• Frozen 4-bit/NVFP4 LLM Decode<br/>• Fused ZSD Readout (<5-45us)<br/>• SW-512 Prose Reasoning Window"]
        B_ANE -- "fp16[384] via UM" --> B_CPU
        B_CPU -- "win_tid / q_u64 + active_mask" --> B_GPU
    end

    subgraph IRON["iron (Server Multi-Tenant — CPU Rust + CUDA/Triton)"]
        direction LR
        I_CPU["CPU (Rust + AVX-512 VPOPCNTDQ)<br/>• Per-tenant RBAC + Cartridge Pool<br/>• CellLogMonoid + BM25 + 1-bit scan<br/>• Exact 48b chained pointer hops"]
        I_GPU["GPU (CUDA / Triton H100/B200)<br/>• Batched Embedder (optional GPU stream)<br/>• Continuous-Batching LLM Decode<br/>• Batched ZSD Kernel (warp early-exit)<br/>• Zero-drift multi-tenant isolation"]
        I_CPU -- "Batched ptrs[B] + active_mask[B]" --> I_GPU
    end
```

### Summary Decision Table (Where to Run `.hcube`?)

| Workload | Recommended Placement | Expected Latency | Verified Accuracy / Drift |
|---|---|---|---|
| **Exact State (`REVERT`/`DELTA`), Credentials, AST Code Symbols** | **CPU Router** (`O(1)` / `Hybrid BM25+1b`) $\to$ **Inside GPU ZSD Head** | `< 0.2 ms` mount, `< 15 µs` inject | **`97.5%–100%`** exact (`87.5%` messy), **`0.0%` decoy**, **`0.0` KL** |
| **Multi-Hop Document → Policy → Live State Chains** | **ANE Embedder** $\to$ **CPU NEON `1-bit 384D` Hop 0** $\to$ **CPU `48-bit` Hops 1..K** $\to$ **Inside GPU ZSD Head** | `~1.5 ms` ANE + `0.07–0.67 ms` NEON + `< 15 µs` ZSD | **`83.3%`** 3-hop verbatim (`100%` conditional hop fidelity), **`0.0%` decoy** |
| **Unstructured Prose Reasoning / Thematic Synthesis (`S5_v2`)** | **CPU `BM25+Char4gram` + `1-bit 384D`** $\to$ **Outside ZSD (Top-2 Sentences into `SW-512` Window)** | `< 0.5 ms` retrieval + `SW-512` prefill | **`90.6%–100.0%`** (`Gemma 4 E4B` `100%`, `Qwen3.8-27B` `90.6%` vs `65.6%` Full-KV!) |
| **Normal Off-Task Chat / Coding (`S3b_v2`)** | **CPU Presence + Threshold Gate (`active_mask = 0`)** $\to$ **Skip ZSD Kernel Completely** | `< 1 µs` gate check | **Bit-exact `0.000000` KL** (`0%` FPR across all 7 models) |
