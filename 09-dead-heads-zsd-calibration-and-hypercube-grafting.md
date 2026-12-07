# 09 — Dead Attention Heads (ZSD), Multi-Domain Calibration Protocol, and Quantized Hypercube Grafting

> **CRITICAL PRODUCTION WARNING — MANDATORY ZERO-ABLATION PROBES BEFORE MODEL SURGERY**
>
> **NEVER certify a head as "dead" or safe for grafting using residual coherence ($\operatorname{coh}$) and BOS sink mass ($p_0$) alone — and NEVER calibrate on English prose (WikiText-2) alone.**
>
> Live zero-ablation on `Qwen/Qwen3.5-0.8B` proved that early-layer head **`L03.H04`** passes the $(\operatorname{coh}, p_0)$ ZSD filter (`coh = -0.0068`, `p_0 = 0.0013`), yet zeroing it causes catastrophic model collapse (**`+53.35 ΔPPL`** on WikiText-2, **`+66.73 ΔPPL`** on Science, **`+216.38 ΔPPL`** on Multilingual, `KL = 1.04`). Furthermore, heads that look harmless on WikiText-2 wake up on specialized domains: **`L23.H05`** (`+0.281` WT2 → **`+4.521` Multilingual**) and **`L23.H06`** (`-0.189` WT2 → **`+0.742` Tool Calling**).
>
> **Hard Production Gate:** Every candidate graft head MUST pass **multi-domain zero-ablation probes** across all 8 calibration domains (Section 3) before pruning or permanent weight surgery. For additive online memory grafts, always place the graft behind a **hard dormant gate (`evicted_len == 0` → `0.000000` KL)** so even sleeper heads remain 100% untouched on normal prompts.

---

## 1. Taxonomy: What "ZSD" Means & Why Dead Heads Form

**ZSD** stands for **Zero-Sink-Dead** (adopted from `waffuruai/batter`'s head anatomy and combined with McDougall et al.'s negative/copy-suppression protection in [`src/onn_geometry/swiglu_resolvent.py`](src/onn_geometry/swiglu_resolvent.py)):

| Head Species | Formal Criterion ($\tau_{\text{death}}(d) = 0.96025 / \sqrt{d}$) | Role & Graft Admissibility |
|---|---|---|
| **`Live-Positive`** | $\operatorname{coh}(h) \ge +\tau_{\text{death}}(d)$ | Active feature-writing head — **DO NOT TOUCH** |
| **`Live-Negative`** | $\operatorname{coh}(h) \le -\tau_{\text{death}}(d)$ | Copy-suppression / anti-repetition head — **PROTECTED** |
| **`Sink-Dead`** | $\|\operatorname{coh}(h)\| < \tau_{\text{death}}(d)$ AND $p_{\text{sink}}(h) \ge \tau_{\text{sink}}$ (`0.85` BOS / `0.10` virtual) | Attention-sink chute — **BLOCKED (`kb8`)**; hijacking breaks base calibration (`+3.35` WT2 ΔPPL on `Qwen3-0.6B`) |
| **`ZSD` (Candidate)** | $\|\operatorname{coh}(h)\| < \tau_{\text{death}}(d)$ AND $p_{\text{sink}}(h) < \tau_{\text{sink}}$ | Candidate "empty room" — **MUST pass 8-Domain Zero-Ablation Certification (Section 3) before surgery** |

### Why Do ZSD Heads Form? (Four Distinct Mechanisms)

ZSD heads do **not** evolve to serve as pre-built memory bays; they emerge from overparameterized optimization and attention geometry via four distinct mechanisms:

1. **Redundancy, Symmetry Breaking, & Training Scaffolds (True Empty Rooms):**
   Every layer initializes $H$ symmetric heads. Early in pretraining, winning heads lock onto high-leverage circuits (induction, syntax, copy-suppression) and capture the loss gradient. Redundant sibling heads receive weak/noisy gradients, and weight decay (`AdamW`) shrinks their residual-aligned contribution toward zero. Some mid/late heads acted as early training scaffolds whose function was later absorbed by MLPs or downstream layers — explaining why zeroing `L15.H05` on `Qwen3.5-0.8B` actually **improves** perplexity across 7 of 8 domains (`-0.42` WT2, `-1.38` Science, `-5.16` Multilingual).
2. **Gated Attention Converting "Sink-Dead" into "Zero-Sink-Dead":**
   In standard softmax attention (`Qwen3-0.6B`: `49` high-BOS heads; `Llama-3.2-1B`: `100` high-BOS heads), $\sum_j \alpha_j = 1$ forces idle heads to dump attention onto token 0 (BOS) with a near-zero value vector. In **gated attention** (`Qwen3.5-0.8B`: `0` high-BOS heads), an idle head simply closes its multiplicative sigmoid output gate $\sigma(g) \to 0$ (`2.8×–7.8×` choke, `p_0 = 0.0000`), creating ZSD heads instead of BOS sinks. *(Consequence: any signal grafted into a `Qwen3.5` ZSD head MUST be injected **pre-gate** into `o_proj` to bypass the `~3×–8×` output-gate choke.)*
3. **Orthogonal Feature Writers (Early-Layer False Positives!):**
   Residual coherence $\operatorname{coh}(h) = \mathbb{E}[\cos(c_{h,t}, H_{\text{pre},t})]$ measures alignment with the *incoming* residual stream. An early-layer head whose job is to write **brand-new features into fresh orthogonal residual subspaces** is *by definition* orthogonal to $H_{\text{pre}}$ ($\operatorname{coh} \approx 0$). That is why `L03.H04` (`coh = -0.0068`) looked like ZSD yet blew up perplexity by `+53` to `+216` when ablated.
4. **Rare-Distribution / Domain-Specialist "Sleeper" Heads:**
   Heads sustained by gradients from specialized distributions (multilingual scripts, scientific notation, tool-calling JSON schemas, code syntax, or long-range retrieval) sit near-dormant on short English Wikipedia prose (`WikiText-2`) and wake up only when their specialty workload appears.

---

## 2. Production 8-Domain Calibration Protocol ("The Intersection Rule")

Implemented in [`src/onn_geometry/exp_multidomain_zsd_and_hypercube_stress.py`](src/onn_geometry/exp_multidomain_zsd_and_hypercube_stress.py) and verified in [`proofs/multidomain_zsd_and_hypercube_stress_receipt.json`](proofs/multidomain_zsd_and_hypercube_stress_receipt.json) (`sha256=7d7851f4ac6894c4`).

### Mandatory 8 Calibration Buckets
Always run calibration with explicit BOS tokens across **all 8 workload buckets**:
1. **`prose_wikitext2`** — General English encyclopedic prose (`>= 128` tokens).
2. **`code_python_rust`** — Multi-language source code (indentation, brackets, generics, identifiers).
3. **`math_reasoning`** — Symbolic algebra, calculus, word problems, inequalities.
4. **`long_context_1k`** — Long-distance retrieval & coreference (`1K–4K` tokens; protects induction/copy heads).
5. **`multilingual`** — Non-English & non-Latin scripts (CJK, Japanese, French, German, Spanish).
6. **`chat_json_format`** — ChatML roles (`<|im_start|>`), strict JSON/YAML schema adherence.
7. **`science_stem`** — Physics, chemistry, biology, equations, units, Greek/subscript notation.
8. **`tool_calling`** — Multi-step `<tool_call>` JSON function calls & structured tool observations.

### 3-Stage Certification Pipeline (Before Any Model Surgery)
1. **Stage 1 — Multi-Domain Coherence & Sink Scan (Eager Attention, `t >= 8`):**
   Compute $(\operatorname{coh}_d(h),\, p_{\text{sink}, d}(h),\, \text{choke}_d(h))$ for every full-attention head $h$ on every domain $d \in \{1..8\}$. Reject any head with $\max_d p_{\text{sink}, d}(h) \ge \tau_{\text{sink}}$.
2. **Stage 2 — Mandatory Per-Domain Zero-Ablation Probe (Fast SDPA, All 8 Domains):**
   Zero head $h$'s slice at `o_proj` input and measure exact $(\Delta\text{PPL}_d(h),\, \text{KL}_d(h))$ against the unmodified baseline on **every** domain $d$.
3. **Stage 3 — Tiered Admissibility Decision (Intersection Rule):**
   - **Tier 1 (Safe for Permanent Weight Surgery / Pruning):** $\max_d \Delta\text{PPL}_d(h) \le 0.05$ AND $\max_d \text{KL}_d(h) \le 0.01$ AND $\max_d p_{\text{sink}, d}(h) < \tau_{\text{sink}}$ across all 8 domains (upper/mid layers only).
   - **Tier 2 (Safe for Additive Dormant-Gated Grafting Only):** Low worst-case ablation hurt ($\max_d \text{KL}_d(h) \le 0.10$, upper layers), **strictly wrapped behind a zero-bypass dormant gate** (`evicted_len == 0` → exact `0.000000` KL; base head weights untouched).
   - **Rejected (Do Not Graft):** Any early-layer orthogonal writer or high-impact specialist ($\max_d \Delta\text{PPL}_d(h) > 1.0$ or $\max_d \text{KL}_d(h) > 0.10$).

---

## 3. Live 8-Domain Calibration Findings (Science & Tool Calling Make a Real Difference!)

Source: [`proofs/multidomain_zsd_and_hypercube_stress_receipt.json`](proofs/multidomain_zsd_and_hypercube_stress_receipt.json).

### A. `Qwen/Qwen3.5-0.8B` (`48` Full-Attention Heads Across 6 Layers: `L3, L7, L11, L15, L19, L23`)
- **WikiText-2 prose alone** flagged `9` ZSD heads (`L03.H04, L07.H04, L07.H05, L15.H00, L15.H05, L15.H07, L19.H05, L23.H05, L23.H06`).
- **8-Domain coherence intersection** collapsed `9` → **only `1` head (`L15.H05`)**.
- **Per-Domain Zero-Ablation `ΔPPL` (Proving Science, Tool Calling, & Multilingual Catch Hidden Sleepers):**

| Head | WT2 Prose | **Science** | **Tool Call** | Code | Math | Long 1K | **Multilingual** | Worst Domain (`ΔPPL` / `KL`) | Production Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `L03.H04` | `+53.350` | **`+66.733`** | `+7.215` | `+1.847` | `+4.466` | `+0.953` | **`+216.380`** | `multilingual` (`+216.4` / `1.040`) | ❌ **REJECT** (Orthogonal writer!) |
| `L07.H04` | `+1.665` | **`+11.423`** | `+0.401` | `+0.491` | `+1.505` | `+0.034` | **`+23.259`** | `multilingual` (`+23.3` / `0.245`) | ❌ **REJECT** |
| `L07.H05` | `+2.331` | **`+6.499`** | `+0.180` | `+0.284` | `+0.767` | `+0.098` | **`+6.835`** | `multilingual` (`+6.84` / `0.114`) | ❌ **REJECT** |
| **`L15.H05`** *(8-dom int.)* | `-0.416` | `-1.378` | `+0.128` | `-0.116` | `-0.151` | `-0.009` | `-5.160` | `tool_calling` (`+0.128` / `0.059`) | ✅ **Cleanest Global ZSD** |
| `L15.H00` | `+0.004` | `-0.611` | `-0.225` | `+0.191` | `+0.250` | `+0.007` | `-7.014` | `math_reasoning` (`+0.250` / `0.055`) | ✅ Tier 2 (Additive gated) |
| `L19.H05` | `+0.280` | `-2.401` | `-0.149` | `-0.084` | `-0.201` | `-0.059` | `-5.753` | `prose_wikitext2` (`+0.280` / `0.074`) | ✅ Tier 2 (Additive gated) |
| `L15.H07` | `-0.516` | `-0.675` | `-0.097` | `-0.020` | `-0.325` | `+0.181` | `-7.426` | `long_context_1k` (`+0.181` / `0.102`) | ⚠️ Borderline (`KL 0.102`) |
| `L23.H05` | `+0.281` | `+0.203` | `-0.154` | `+0.049` | `-0.017` | `+0.090` | **`+4.521`** | `multilingual` (`+4.52` / `0.049`) | ⚠️ **Additive Gated ONLY** (sleeper!) |
| `L23.H06` | `-0.189` | `+0.215` | **`+0.742`** | `+0.145` | `+0.222` | `+0.088` | `-1.411` | `tool_calling` (`+0.742` / `0.098`) | ⚠️ **Additive Gated ONLY** (tool sleeper!) |

### B. `unsloth/Llama-3.2-1B` (`L11` & `L15`, `64` Heads Scanned, `d=2048, d_head=64`)
- **WikiText-2 prose alone** flagged `21/64` ZSD heads; **Science dropped the ZSD count to `14/64`** (tightest single domain!), and the **8-domain intersection** kept `3/64` (`L11.H16, L11.H17, L15.H18`).
- **Larger head counts yield much cleaner Tier-1 empty rooms:** Every top `L15` ZSD head on `Llama-3.2-1B` had `worst_domain_kl <= 0.013` across all 8 domains — e.g., `L15.H18` (`max KL = 0.0017`, `max ΔPPL = +0.051`), `L15.H28` (`KL 0.0020`), `L15.H31` (`KL 0.0035`, worst = **Science** `+0.049`), `L15.H16` (`KL 0.0035`, worst = **Science** `+0.111`). Meanwhile, `L15.H20` (`WT2 +0.031 → Tool +0.191`) and `L15.H21` (`WT2 +0.003 → Tool +0.116`) again proved **Tool Calling & Science catch sleeper heads invisible on WikiText-2**.

---

## 4. Quantized Key-Addressing & In-Head Hypercube Grafting (`fp64 → int4 / 1-bit`)

Sources: [`proofs/quantized_index_and_zsd_graft_receipt.json`](proofs/quantized_index_and_zsd_graft_receipt.json) (`sha256=759bc2105a32737f`) and [`proofs/multidomain_zsd_and_hypercube_stress_receipt.json`](proofs/multidomain_zsd_and_hypercube_stress_receipt.json) (`sha256=7d7851f4ac6894c4`).

### A. Why `40D Binary Hypercube` Beats Paraboloids Under Compression (`Adv 20-bit / 10K Scale`)

| Key Geometry (`d`) | `fp64` | `fp32` | `fp16` | `bf16` | `fp8_e4m3fn` | `int8` | `int4` | MPS Latency (`N=10K, Q=64`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3D_paraboloid` (`d=3`) | `100% / 100%` | `3% / 99.8%` | `1% / 0%` | `1% / 5.9%` | `0% / 0.4%` | `1% / 0%` | `1% / 0%` | `5.21 µs/q` *(CPU `f64` only)* |
| `7D_radix128` (`d=7`) | `100% / 100%` | `100% / 100%` | `57% / 100%` | `26% / 94.1%` | `12% / 23.8%` | `18% / 0.6%` | `3% / 0%` | `2.77 µs/q` (`fp32`) |
| `15D_radix8` (`d=15`) | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `52% / 96.5%` | `100% / 70.9%` | `3% / 0.6%` | — |
| **`40D_binary_hypercube` (`d=40`)** | **`100% / 100%`** | **`100% / 100%`** | **`100% / 100%`** | **`100% / 100%`** | **`100% / 100%`** | **`100% / 100%`** | **`100% / 100%`** | **`1.26 µs/q` (`fp16`) / `1.52 µs` (`bf16`) / `1.79 µs` (`fp8`)** |
| **Integer `uint64` `O(1)` dict** | — | — | — | — | — | — | **`100%`** | **`0.043 µs/q` (CPU, `8 B/key`)** |

### B. Live In-Head ZSD Graft Results (`ZERO` Prompt Text Injected, `0.000000` `S3b_v2` Dormant KL)
1. **Standard `S6_v2` (48 6-digit passkeys) & `S7b_v2` (40 `REVERT`/`DELTA`/`CodeTrap`/`HypNeg` items) on `Qwen3.5-0.8B` (`L23.H5+H6`):**
   - **`40D` Hypercube (`+ 8D` step):** **`100.0%` `S6_v2` EM & `100.0%` `S7b_v2` EM (`0.0%` decoy poisoning, `attn_peak = 0.999`)** across **ALL 5 formats: `bf16`, `fp16`, `fp8_e4m3fn`, `int8`, AND `int4`**! (`1` head `L23.H5`: `100% / 100%` in `bf16`, `100% / 95%` in `int4`.)
   - **`7D Radix-128`:** `100% / 100%` in `fp32`, collapses to **`0.0% / 0.0%`** in `bf16`.
   - **`3D Paraboloid`:** collapses to **`0.0% / 0.0%`** in `bf16`.
2. **Tough `17,159`-Slot + 20 1-Bit-Adversarial Hamming-Decoy Stress Test (24 hard payloads: 18-char API keys, JSON tool calls, scientific constants, `REVERT`/`DELTA`/traps; STRICT exact match with `\n` stop slot):**
   - **Key addressing never broke — even at `17,159` slots + 20 1-bit-flipped decoys + `int2`:** `mean_attn_peak = 0.9998`, **`0.0%` decoy hits** across every format (`bf16`, `fp8`, `int8`, `int4`, `int2`) on BOTH `Qwen3.5-0.8B` and `Llama-3.2-1B`!
   - **`Qwen3.5-0.8B` (`2` ZSD heads, `rank 512 / 1024`, `recon_cos = 0.758`):** `bf16`/`fp8`/`int8` = `66.7%` strict exact match (`83.3%` science & traps), **`int4` = `75.0%` strict exact match** (**`100.0%` `science_formula`**, `83.3%` `revert_and_traps`, `66.7%` `tool_json_payload`; exact verbatim `sk-orion-9482-xf71`, `{"op":"drain","ttl":45}`, `6.62607015e-34 J*s`, `alpha-7741-zeta`, `745`!). The `V`-bank quantization cliff finally hits at **`int2` ternary (`45.8%`)**.
   - **Larger-Model Scaling Limit Exposed (`unsloth/Llama-3.2-1B`, `d=2048, d_head=64`):** `48D` hypercube keys still fit natively inside `d_head = 64` with `attn_peak = 0.9998` at `17,159` slots (`int4`), **but** frozen `W_{o,h}` pseudoinverse Value steering hits a subspace-rank bottleneck (`cos = 0.158` at 1H → `0.443` at 8H `512/2048`): `Llama-1B` recovers ~90–95% of payload characters (`{"op":"drain","ttl":45} 1`, `alpha-7741-zeta 1`, exact `6.62607015e-34 J*s` in `int4`), yet strict exact match plateaus at `12.5%–16.7%` because the remaining `75%` orthogonal residual dims occasionally override punctuation/stop tokens.
   - **Production Design Implication for `2B–70B+` Models:** Keep the **`40D–48D` `1-bit`/`int4` Binary Hypercube** for exact key addressing (scales effortlessly to `100K+` slots and any `d_head >= 64`), and pair it either with (a) a **trained PreGate ZSD reader LoRA** (instead of frozen `W_{o,h}^+`) or (b) **slice/token-pointer injection into a short `512–2K` sliding window** (`StateCube3D` / `Egg Bus`) — delivering **`> 1,000×` KV compression for committed long-horizon facts** (`~1.6 MB` for `1,000` 6-token `int4` facts vs `2,048 MB` raw `64K` `bf16` KV cache on `Llama-3.2-1B`).

---

## 5. True Full-Max-Context 256K (`262,144` Tokens) Scaling on `Qwen/Qwen3.5-0.8B`

Code & receipt: [`src/onn_geometry/exp_256k_long_context_benchmark.py`](src/onn_geometry/exp_256k_long_context_benchmark.py) → [`proofs/qwen3.5_0.8b_256k_context_receipt.json`](proofs/qwen3.5_0.8b_256k_context_receipt.json) (`sha256=948aa62666af3476`, Apple Silicon MPS `bfloat16`, native `max_position_embeddings = 262,144`).

### A. Dense `262,144`-Slot `48D` Hypercube Lookup on MPS GPU (1 Slot Per Token Across 256K + 20 1-Bit Decoys)

| Hypercube KV Slots (`N`) | `1-bit` Key Size | `int4` Key Size | `fp16` / `int4` Exact Acc | `int4` 1-Bit-Adv Attn Peak | MPS Lookup (`Q=1` / `Q=16` per q) |
|---:|---:|---:|---:|---:|---:|
| `4,096` | `0.02 MB` | `0.09 MB` | **`100% / 100%`** | `0.9991` | `61.9 µs` / `10.8 µs` |
| `16,384` | `0.09 MB` | `0.38 MB` | **`100% / 100%`** | `0.9991` | `147.5 µs` / `10.5 µs` |
| `65,536` | `0.38 MB` | `1.50 MB` | **`100% / 100%`** | `0.9991` | `263.7 µs` / `26.0 µs` |
| `131,072` | `0.75 MB` | `3.00 MB` | **`100% / 100%`** | `0.9991` | `187.9 µs` / `51.0 µs` |
| **`262,144` (Full 256K)** | **`1.50 MB`** | **`6.00 MB`** | **`100% / 100%`** | **`0.9991`** | **`250.5 µs` (`0.25 ms`)** |

### B. End-to-End `4K → 256K` (`262,144` Tokens) Multi-Needle, >200K-Span `REVERT`/`DELTA`, & Trap Evaluation

Real `Qwen/Qwen3.5-0.8B` documents (`4,096` up to `262,144` tokens) planting 32 needles across `1%–96%` depth (`8` 6-digit passkeys, `8` complex API/JSON/science payloads, `8` `REVERT`/`DELTA` chains spanning up to `~230,000` intervening tokens, `8` late `CodeTrap`/`Hypothetical`/`Negation` poisoning traps):

| Context Length (`T`) | `StateCube` Ingest (`tok/s`) | Chunk SHA-256 (`17==128==Full`) | `int4` Bank vs Full-KV (`Compression`) | `SW-512` Base | `StateCube` Prompt-Note | **`48D int4` ZSD Graft (`L23.H5+H6`, 0 Prompt Tokens)** |
|---:|---:|---:|---:|---:|---:|---:|
| `4,096` (`4K`) | `2.4 ms` (`1.71M/s`) | `True` (`32/32`) | `0.11 MB` vs `48 MB` (`445×`) | `0.0%` | `87.5%` | **`100.0%` strict** (`peak 0.9999`) |
| `16,384` (`16K`) | `5.7 ms` (`2.86M/s`) | `True` (`32/32`) | `0.21 MB` vs `192 MB` (`912×`) | `0.0%` | `87.5%` | **`100.0%` strict** (`peak 0.9999`) |
| `65,536` (`64K`) | `24.7 ms` (`2.65M/s`) | `True` (`32/32`) | `0.62 MB` vs `768 MB` (`1,238×`) | `0.0%` | `87.5%` | **`100.0%` strict** (`peak 0.9999`) |
| `131,072` (`128K`) | `52.7 ms` (`2.49M/s`) | `True` (`32/32`) | `1.17 MB` vs `1,536 MB` (`1,316×`) | `0.0%` | `87.5%` | **`100.0%` strict** (`peak 0.9999`) |
| **`262,144` (`256K`)** | **`93.0 ms` (`2.82M/s`)** | **`True` (`32/32`)** | **`2.26 MB` vs `3,072 MB` (`1,359×`)** | **`0.0%`** | **`90.6%`** | **`93.8%` strict (`30/32`) / `96.9%` sub (`0%` decoy!)** |

- **256K Per-Category Strict Exact Match (`48D int4` ZSD Graft):** `passkey_6digit = 100.0%`, `cross_256k_revert_delta = 100.0%`, `complex_payload = 87.5%`, `poison_traps = 87.5%` (exact verbatim `849201` at `1%` depth, `263841` at `96%` depth, `sk-orion-9482-xf71`, `{"op":"drain","ttl":45}`, `6.62607015e-34 J*s`, `518392`, `745`, `639148`, `405829`).
- **Stock Chunked `Full-KV` Comparison (`Qwen3.5-0.8B`, MPS):** Prefill scaled `3.22 s` (`4K`) → `16.45 s` (`16K`) → **`55.11 s` (`32K`)**, KV cache grew `48 MB → 192 MB → 384 MB` (`3,072 MB` at `256K`), decode dropped `13.7 → 6.5 → 5.4 tok/s`, and the late fenced `CodeTrap` blocks hijacked raw `Full-KV` into emitting ```` ```python ```` (`0.0%` EM on 1-line stop). By contrast, `SW-512` + `StateCube3D` + `48D int4` Hypercube ZSD Graft stayed flat at `SW-512` decode cost across the entire **`262,144`-token** max context window.

---

## 6. Anatomy of `.hcube` Slot Storage: Stop Tokens, Zero-Training Math & Optional Neural Plane

### What Gets Stored Inside Each Hypercube Slot?
For any committed fact `(scope, key) -> value` whose tokenized value has length $L$ (`[t_0, t_1, ..., t_{L-1}]`), the `.hcube` compiler writes **$L + 1$ slots** into the ZSD head KV bank:
- **Slots `step = 0 .. L-1`:** The exact value tokens `t_0 .. t_{L-1}`.
- **Slot `step = L` (Terminal Stop Slot):** Stores **`EOS`** (`tok.eos_token_id`; or `"\n"`). **Yes, stop tokens live right inside the hypercube** so the model halts autonomously after emitting the last token of the value without trailing hallucinated digits.
  - **Multi-Vocab Stop Rule (verified on Gemma 4 E4B `262K` vocab):** Always store `tok.eos_token_id` at `step = L` and break decoding on **either** `EOS` **or** any token containing `"\n"` (fixes Gemma 4 E4B emitting the distinct `"\n\n"` token instead of `"\n"`, raising strict `S7b_v2` EM from `17.5% → 97.5%`!).
- **Exact Per-Slot Payload (`K[slot]`, `V[slot]`):**
  1. **Key `K[slot]` (`48 bits = 6 bytes`):** `20-bit fnv1a(scope) || 20-bit fnv1a(key) || 8-bit step`, mapped to $\{-1, +1\}^{48}$.
  2. **Value `V[slot]` (two ABI formats):**
     - *Pre-projected `int4`* (`~258 B/slot` for `512D` ZSD slice): $v(t) = \operatorname{unit}\big(W_{o,\text{zsd}}^+ \cdot [(W_U[t] - \bar{W}_U) \odot \gamma_{\text{norm}}]\big)$ quantized to symmetric per-row `int4` (`preserve_small_ints=False`).
     - *Compact model-agnostic `uint32 tid`* (`4 B/slot` → **`10 bytes/slot` total**; `115.8 KB` for 42 Python files!): stores only `tid` on disk and evaluates $W_{o,\text{zsd}}^+ u_{\text{eff}}(t)$ on the single winning slot at read time.

### Are Hypercubes Trained?
- **Exact Symbolic / AST `.hcube` Cartridges (`Arm 1` & Hot-Swappable Code/Ops Cartridges): ZERO TRAINING.** Zero gradient steps, zero backprop, zero fine-tuning dataset. `W_{o,zsd}^+` is computed analytically in closed form (`< 0.2 s` once per checkpoint), and a single dimensionless scale **`alpha = gain / ||h_res||_2`** is auto-calibrated on 5 synthetic tokens (`< 0.5 s`). Compiling an entire 42-file codebase (`1,077–1,183` AST entries, `~11,860` KV slots) takes `~0.4–0.5 s` on CPU!
- **Optional Neural SimHash Plane (`Arm 3` inside a second ZSD head, e.g. `L23.H5`): YES, lightweight frozen-backbone training.** While keeping 100% of LLM weights frozen, a tiny dual-encoder (`621K` params: `Q_zsd(h_query) -> R^48`, `K_zsd(h_evicted) -> R^48`, plus a 64D open/close gate `g(h)`) is trained in `~58 s` with **symmetric InfoNCE contrastive loss** on `(h_evicted_sentence, h_query)` pairs + a bit-polarization regularizer (for crisp `1-bit`/`int4` keys) + BCE gate loss against off-task prompts.

---

## 7. Permanent Architectural Trade-Off Record

### 7.1 CPU Symbolic Ingest (`93 ms / 262K`) + GPU `512`-Token Prefill — Pros & Cons
- **Pros:**
  1. **Orders-of-magnitude TTFT & KV memory compression:** `2.82M tok/s` ingest + `1,359×` KV compression (`2.26 MB` vs `3,072 MB` at `256K`), keeping decode speed flat at `SW-512` latency instead of `O(T^2)` prefill stalls (`55 s` at `32K`) and KV bandwidth collapse.
  2. **Provably immune to attention-hijack / context-rot:** Associative `CellLogMonoid` + `QuarantinePlane` executes exact `REVERT` rollback, `DELTA` arithmetic, and `CodeTrap` quarantine (`0.0%` decoy poisoning vs `77.5%` on un-evicted `Full-KV`), with bit-identical chunk invariance (`SHA-256` identical across chunk sizes).
  3. **Bit-exact zero off-task drift (`0.000000` KL):** When a query misses the indexed key table or `evicted_len == 0`, the model runs completely unmodified.
- **Cons:**
  1. **No global latent synthesis across evicted prose:** Because evicted tokens bypass neural attention, implicit thematic questions (*"how did the narrator's tone evolve across chapters 1–8?"*) require a separate summarization or dense semantic pass.
  2. **Extractor coverage boundary:** Pure symbolic regex/AST parsers only index structured facts (state ops, code AST symbols, JSON/tool logs); unstructured paraphrased narratives require pairing with our **`0.5 ms` CPU BM25+Char4gram** retriever (or neural SimHash).
  3. **Latency asymmetry if dense neural eviction is enabled:** The `93 ms` speed is strictly CPU symbolic/lexical; adding dense GPU neural encoding over `262K` evicted tokens re-introduces GPU prefill throughput (`~1,400 tok/s` eager PyTorch, `~15–30 s` fused Metal/MLX).

### 7.2 Hypercube Query Construction on CPU (Sidecar Router) vs 100% Inside the ZSD Head — Pros & Cons
Empirically benchmarked side-by-side in [`proofs/all_in_zsd_head_comparison_receipt.json`](proofs/all_in_zsd_head_comparison_receipt.json) (`sha256=07bc10e025f275a5`):

| Dimension | **CPU Sidecar Query Router → ZSD KV Bank (`Arm 1`)** | **All-In-ZSD Trained `Q_proj` → Hash (`Arm 2`)** | **All-In-ZSD Pure Neural `48D` SimHash (`Arm 3`)** |
|---|---|---|---|
| **Unseen OOD Exact Keys (`S6_unseen`)** | **`100.0%`** | **`0.0%`** *(neural net cannot eval `fnv1a` zero-shot!)* | `55.0%` (`int4`) / `65.0%` (`1-bit`) |
| **Seen Keys (`S6_seen`)** | **`100.0%`** | `12.5%` *(3–4 flipped bits miss sharp peak)* | `12.5%` |
| **`REVERT` / `DELTA` / `CodeTrap` (`S7b`)** | **`100.0%`** (`0.0%` decoy) | `0.0%` | **`0.0%`** *(no rollback stack / math / quarantine)* |
| **Unstructured Paraphrased Prose (`S5` Unseen)** | `0.0%` alone *(**`90.6%–100%`** with `0.5 ms` CPU BM25 combo!)* | — | **`78.1%` R@1 (`81.3%` noisy) / `46.9%` EM on `0.8B`** |
| **Dormant Off-Task Drift (`S3b_v2`)** | **Provable `0.000000` KL** (exact O(1) presence gate) | `0.000000` (learned gate — statistical, not provable) | `0.000000` (learned gate — statistical, not provable) |
| **4K-Slot Query + Attn Latency (MPS)** | **`203.2 µs`** (`< 15 µs` fused Rust+Metal) | `548.9 µs` (`2.7×` slower) | `673.3 µs` (`3.3×` slower) + GPU prefill on evicted text |
| **Training Cost / Extra Params** | **`0` training, `0` params** | `342K` params (fails OOD) | `621K` params (~58 s contrastive fit) |
| **Multi-Tenant Security / Hot-Swap** | **Trivial RBAC & `< 0.15 ms` pointer swap per request** | Tied to single trained key schema | Requires shared projection space; harder tenant audit |
| **Graph Simplicity** | Hybrid CPU router + GPU ZSD attention kernel | Pure GPU graph (broken on unseen hashes) | Pure GPU graph (no CPU parser/regex at all) |

**Design Rule:** Keep **exact state, arithmetic, rollback, and AST code lookup on the CPU Sidecar Router → `48D` ZSD head (`Arm 1`)** — never train a neural `Q_proj` to predict cryptographic hashes. Pair it with **`0.5 ms` CPU BM25+Char4gram** (zero evicted GPU prefill, `100%` R@2 on `S5_v2`) or an optional second ZSD head (`Arm 3`) for pure-GPU neural semantic retrieval.

---

## 8. Universal Residual-Norm Scaling Law (`alpha`) & Cross-Family Frontier Results (`0.8B → 35B`)

Sources: [`proofs/gemma4_swa_hypercube_and_s5_ceiling_receipt.json`](proofs/gemma4_swa_hypercube_and_s5_ceiling_receipt.json) (`sha256=78f47c64bef156eb`), [`proofs/mlx_hcube_frontier_suite_receipt.json`](proofs/mlx_hcube_frontier_suite_receipt.json) (`sha256=f03df9cc9cc9d3de`), and [`proofs/qwen4_hcube_receipt.json`](proofs/qwen4_hcube_receipt.json) (`sha256=d0e9f418fd086eb3`).

### Critical Discovery: Universal Dimensionless Gain (`gain = alpha · ||h_res||_2`)
Final-layer residual norm `||h_res||_2` varies by **>1,500×** across architectures (`~40` on `Qwen3.5-0.8B` / `42.5` on `Inkling-2-Mini`, `~50–72` on `Gemma 4`, `82` on `Qwen4-35B-A3B`, `557–612` on `Qwen3.8-27B`, **`32,482–65,310` on `GPT-OSS-20B`**). Hardcoding scalar `gain ∈ [30..280]` failed completely (`0.0%` on `GPT-OSS-20B`, `12.5%` on `Qwen3.8-27B`); normalizing `gain = alpha · ||h_res||_2` (`alpha ∈ [1.2, 8.0]`) immediately unlocked **`100.0%` strict EM** strictly inside `o_proj` across `20B`, `27B`, and looped MoE models!

### Frontier `.hcube` + Unified Combo Scorecard (`48D int4`, Fixed Stop Token, Zero Prompt Text for `S6`/`S7b`/`Code`)

| Model (Runtime / Arch) | ZSD Heads (`cos`) | `||h_res||_2` | `S6_v2` Strict | `S7b_v2` Strict (`Decoy`) | Repo Code `.hcube` (`42–44` files, mount) | `S5_v2` Unified Combo (`vs Full-KV`) | `S3b_v2` KL |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-0.8B`** (MPS bf16, GDN+Global) | `L23` `2H` (`0.758`) | `~40` | **`100.0%`** | **`100.0%`** (`0%`) | **`90.0%`** (`2.62 ms`) | `71.9%` *(vs `75.0%`, `0.8B` oracle=`56.3%`)* | **`0.0`** |
| **`Gemma 4 E2B`** (MPS bf16, Native `SW-512`) | `L34` `2H` (`0.814`) | `72` | **`100.0%`** | **`100.0%`** (`0%`) | — | **`90.6%`** *(vs `93.8%`)* | **`0.0`** |
| **`Gemma 4 E4B`** (MLX 4b, Native `SW-512`) | `L41` `3H` (`0.782`) | `~50` | **`100.0%`** | **`97.5%`** (`0%`) | **`100.0%`** (`0.11 ms`) | **`100.0%`** *(beats `96.9%` Full-KV!)* | **`0.0`** |
| **`GPT-OSS-20B`** (MLX MXFP4, Native `SW-128`) | `L23` `24H` (`>0.71`) | **`32.5K–65.3K`** | **`100.0%`** | **`100.0%`** (`0%`) | **`100.0%`** (`0.11 ms`) | `28.1%` *(beats `21.9%` raw Harmony Full-KV)* | **`0.0`** |
| **`Qwen3.8-27B`** (MLX 4b, `64L` GDN+Swish) | `L63` `16H` (`0.901`) | **`557–612`** | **`100.0%`** | **`100.0%`** (`0%`) | **`100.0%`** (`0.13 ms`) | **`90.6%`** *(beats `65.6%` Full-KV by **`+25 pp`**!)* | **`0.0`** |
| **`Inkling-2-Mini`** (MLX NVFP4, Looped `SW-1024`) | `L23` `12H` (`0.813`) | `42.5` | **`100.0%`** | **`100.0%`** (`0%`) | **`95.0%`** (`0.18 ms`) | **`93.8%`** *(matches `93.8%` Full-KV!)* | **`0.0`** |
| **`Qwen4-35B-A3B`** (MPS int4-MoE+mmap PLE, `1M` HC) | `L39` `8H` (`1.000`) | `82.1` | **`100.0%`** | `66.7%` `in_oproj` / **`100%` post-HC** (`0%`) | `25.0%` `in_oproj` (`0.013 ms`) | **`100.0%`** *(matches `100.0%` Full-KV!)* | **`0.0`** |



