# 10. Production Performance Engineering for `batter` (Butter) and `iron`

> **Purpose:** Engineering specification for eliminating the eager-PyTorch decode bottleneck observed in our `Qwen/Qwen3.5-0.8B` MPS benchmarks (`43.4 → 23.4 → 9.8 tok/s`) when implementing Oscillatory Neural Network (ONN) layers, `R-GDN-4D`, `StateCube3D`, and Pathway 4 coprocessors in production engines (**`batter` / `butter`** in Rust/Metal/MLX and **`iron`**).

---

## 1. Root-Cause Diagnosis of the Eager-PyTorch Decode Slowdown

From our MPS-synchronized benchmark ([`proofs/qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json`](proofs/qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json)):

| Configuration (`Qwen3.5-0.8B`, MPS `bf16`, `T=512`) | Prefill (`tok/s`) | Cached Decode (`tok/s`) | Latency / Token (`ms`) | Delta vs Base (`ms/tok`) |
|---|---:|---:|---:|---:|
| Base `Qwen3.5-0.8B` (24L stock) | `1,435` | **`43.4`** | `23.0 ms` | `0.0 ms` |
| Pathway 1 Isometric Procrustes (`L21`) | `1,445` | **`43.6`** | `22.9 ms` | `-0.1 ms` |
| Pathway 4 Dormant Bypass (`L20`, closed gate) | `1,434` | **`43.1`** | `23.2 ms` | `+0.2 ms` |
| Pathway 4 Active ODE Readout (`L20`, 1 layer) | `1,340` | `26.2` | `38.2 ms` | `+15.2 ms` |
| Pathway 2/3 Single ODE/DEQ Layer (`L12`) | `1,256–1,276` | `22.0–23.4` | `42.7–45.5 ms` | **`+20.0 ms / layer`** |
| Pathway 2/3 Four ODE/DEQ Layers (`L10..L13`) | `922–1,002` | `9.8–10.3` | `97.1–102.0 ms` | **`+19.5 ms / layer`** |

### Why It Happens (Launch Overhead, NOT FLOPs)
- Stock `Qwen3.5-0.8B` executes all 24 layers in **`23.0 ms/tok`** (`~0.95 ms/layer`).
- A single `1024 × 1024` `bf16` matrix-vector multiply (`2M` FLOPs) on Apple Silicon M-series GPU memory bandwidth (`200–800 GB/s`) takes **`~10–15 µs`** (`0.015 ms`).
- Yet our eager PyTorch `bipartite_sl_iter25` (25 Euler steps) and `sl_asymep_dense` / `resolvent` (25–35 Anderson iterations) add **`~20 ms/tok` per layer** — **> 50× slower than the underlying arithmetic!**
- **Three concrete causes:**
  1. **Sequential Python-loop Metal kernel dispatch:** 25–35 iterations × 6–8 small ops/iter = **~200 separate Metal command buffer submissions per token per layer** (`~80–100 µs` dispatch latency each → `~18 ms`).
  2. **Host-device synchronization stalls (`.item()`):** Checking `if residual.item() < tol: break` inside the Anderson loop forces an explicit GPU→CPU pipeline drain on every iteration.
  3. **Memory-bandwidth thrashing at `B = 1, T = 1`:** Reading `W_real` (`1024 × 1024 × 2 B = 2 MB`) from unified DRAM 30 times per token instead of keeping state `s` in threadgroup SRAM/registers across iterations.
- Notice why **Prefill (`T = 512`) barely slowed down (`1,435 → 1,256 tok/s`, only `-12%`)**: batching 512 tokens amortizes the Python/Metal dispatch overhead across 512× more FLOPs.

---

## 2. Five Production Optimizations for `butter` (Rust/Metal/MLX) and `iron`

### Optimization 1 — Fused Single-Kernel Fixed-Point / ODE Solver (20 ms → < 0.25 ms)
- **Target:** `RealWidelyLinearStuartLandau` (`solve_free`, `anderson_solve`) and `BipartiteStuartLandauMLP` (`relax_euler`).
- **Implementation in Metal (`butter`) / Triton / CUDA (`iron`):**
  - Keep the oscillator state vector `s ∈ R^{2N}` (`2N = 1024` → `4 KB` in `f32`) **strictly resident in threadgroup shared memory / registers** for the entire fixed-point loop!
  - Unroll a fixed iteration budget (`K = 8–12` warm-started damped iterations from previous token `s_{t-1}` or `K = 6` Anderson steps with **zero host sync** — never call `.item()` inside the loop!).
  - For block-diagonal or low-rank-plus-diagonal coupling $W = D + U V^T$ (rank $r \in \{64, 128\}$ instead of dense $1024 \times 1024$): `W @ phi(s)` drops from `2.1M` B/iter to `262 KB`/iter, fitting entirely inside Apple Silicon L2 / SLC cache and cutting 12 fused iterations to **`< 0.15 ms/layer`** (`~41 tok/s` full 24L decode!).
  - **Strict `f32` control precision:** Keep `s`, `mu`, `omega`, and residual norms in `float32` registers while streaming weights in `bf16`/`fp16` (eliminating `kb7` BF16 decay cliff at zero bandwidth penalty).
  - **Physical / Backprop-Free AsymEP Training Rules (from [`proofs/whisper_p2_p3_full_fix_receipt.json`](proofs/whisper_p2_p3_full_fix_receipt.json)):**
    1. *Scale-Invariant Nudge Normalization:* Never pass raw MSE state gradients $g_s \sim 10^{-6}$ directly into `anderson_solve` at $\beta_{\text{nudge}} \sim 10^{-2}$ (`beta * g_s ~ 1e-8 << tol = 1e-3` triggers iteration-0 early exit and silently freezes `B_in` / `W_real`!). Always normalize $g_{\text{unit}} = g_s / \|g_s\|_{\text{rms}}$, run nudged fixed points at $\beta_{\text{eff}} = 1.5 \times 10^{-2} \gg \text{tol} = 10^{-4}$, and rescale $\hat{\lambda} = \|g_s\|_{\text{rms}}(s_+ - s_-)/(2 \beta_{\text{eff}})$ (certified `cos = 1.000000` vs central finite differences).
    2. *Odd-Symmetry Breaking & Crouzeix Stability:* Initialize drive bias `b_in ~ N(0, 1.5)` with `beta_cubic = 1.0` so Stuart-Landau oscillators sit on the asymmetric saturation knee (matching GELU/SwiGLU's even + odd harmonics instead of strictly odd $s^*(-x) = -s^*(x)$), damp `W_real` LR (`0.08×`), and project block-modular coupling blocks (`8 × 192` vs dense `1536 × 1536`) to Crouzeix radius $w(W) \le 0.85$ every 40 steps.

### Optimization 2 — Exact Algebraic Fixed-Point Fast Path for `BipartiteStuartLandauMLP`
- **Lean-verified Theorem (`ONNGeometry.SwiGLUAndResolvent.bipartite_swiglu_exact_equilibrium`):**
  The 2-stage leaky bipartite Stuart-Landau ODE has unique globally attractive fixed point:
  $$s_{\text{vis}}^* = x + W_{\text{down}}\big(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$$
- **Production rule:**
  - On **analog / photonic oscillator hardware** (`07-analog-oscillator-hardware-prototype.md`), the physical circuit relaxes naturally in `~10–50 ns` with zero clock cycles.
  - On **digital GPU/Metal (`butter` / `iron`)**, NEVER run a 25-step digital Euler loop at inference! Execute the exact 1-step algebraic fixed point during digital inference (`0.00 ms` overhead vs stock SwiGLU!) and reserve iterative Euler/AsymEP relaxation solely for hardware-in-the-loop verification or backprop-free physical training.

### Optimization 3 — Zero-Overhead Dormant Bypass & Event-Driven Eviction Trigger (Pathway 4)
- **Empirical baseline:** Our Pathway 4 Dormant Bypass already runs at **`43.1 tok/s` (`99.3%` of stock `43.4 tok/s`)** with **`0.00000` KL**.
- **Production architecture in `butter` / `iron`:**
  1. **Zero-cost runtime guard (`evicted_len == 0`):** If `total_tokens <= window_size`, skip ALL coprocessor dispatch (no hook, no tensor copy, `0.000 ms` overhead, `0.0%` FPR on short prompts).
  2. **Async eviction-side ingestion (off the decode critical path):** As tokens slide off the left edge of the ring buffer (`KV` eviction), asynchronously stream evicted chunks into:
     - `StateCube3D` (`CellLogMonoid` + `f64` elliptic paraboloid — pure CPU Rust, `< 20 µs` per chunk, lock-free associative merge across threads!), AND
     - `R-GDN-4D` dense semantic bank (gated by `CertifiedWriteGate("hard_ste_deadband")` — **exact `g_t == 0.0` short-circuit skips rotation & rank-1 update completely on ~70–100% of distractor tokens!**).
  3. **Query-boundary-only injection:** Inject retrieved memory ONLY on prefill / query boundaries (or sparse re-query every $k$ tokens if multi-token neural injection is active), NOT blindly on every decode token of casual chat.

### Optimization 4 — Fused Chunkwise Parallel Scan for `R-GDN-4D` (`SU(2)` Quaternion) & `R-GDN-3D`
- **Why naive Python loops are slow during prefill/training:** Our reference PyTorch `OscillatorySequenceMixer` steps `for t in range(T):` sequentially.
- **Production implementation (`butter` Metal / `iron` Triton):**
  - Because unit-quaternion multiplication $q_t \otimes q_{t-1}$ (for `R-GDN-4D`) and $SO(3)$ rotation matrices $R_t R_{t-1}$ (for `R-GDN-3D`) form **strict associative Lie groups**, the homogeneous transition across a chunk of $C = 64$ tokens reduces in **$O(\log C)$ parallel prefix-scan depth**:
    $$Q_{a:b} = q_b \otimes q_{b-1} \otimes \cdots \otimes q_a, \qquad \alpha_{a:b} = \prod_{t=a}^b \alpha_t$$
  - Inside a single fused chunk kernel (matching `flash-linear-attention`'s WY representation for Gated DeltaNet):
    - **Prefill (`T = 512..8192`):** Computes the intra-chunk Wy-Householder + quaternion-rotated matrix state `S` via Tensor Core / SIMD-group `MMA` GEMMs — achieving **within `5–10%` of fused Gated DeltaNet throughput** (`> 1,300 tok/s` prefill on M-series GPU!).
    - **Decode (`T = 1`):** A single fused threadgroup kernel loads `S ∈ R^{H × d_k × d_v}` (`4 × 12 × 12 × 4 B = 2.3 KB` — fits inside registers!), evaluates the Lemma A.1 deadband gate `g_t` in `f32`, early-returns `q_t^T S` if `g_t == 0.0`, otherwise applies the exact Hamilton product (`16` FMAs per 4-tuple!) + Householder delta update in **`< 8 µs`**.
  - **Hard-gate sparsity speedup:** Because `G4_hard_ste_deadband` snaps `100%` of distractor tokens to exact `0.0`, chunk kernels can bitmask-skip closed tokens completely, cutting memory writes by `5–10×` on long noisy streams.

### Optimization 5 — Reusable `TapReplayEngine` & Prefix-Cache Acceleration for Training / Auditing
- Verified in [`proofs/qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json`](proofs/qwen3.5_0.8b_all_pathways_ppl_and_throughput_receipt.json):
  - Caching frozen early layers (`L0..L19`) and replaying only the upper stack (`L20..L23 + norm + lm_head`) delivers **`5.94×` (`T=128`), `6.72×` (`T=512`), and `6.84×` (`T=768`)** exact speedup (`cos = 1.000000`, `<= 2 bf16 ULPs`).
- In `iron` training loops for Pathway 4 coprocessors or multi-layer bridges: pre-materialize `H_tap` on disk/RAM in `bf16` once per corpus, then train 100% of upper-stack Jacobian / contrastive / InfoNCE updates at **~7× throughput** with zero frozen-backbone recomputation.

---

## 3. Target Latency Budget Summary (`Qwen3.5-0.8B` Class on Apple Silicon Metal / CUDA)

| Component | Eager PyTorch Today | Fused `butter` (Metal) / `iron` (Triton) Target | Engineering Lever |
|---|---:|---:|---|
| Base `Qwen3.5-0.8B` decode (`24L`) | `23.0 ms/tok` (`43.4 t/s`) | `~6–8 ms/tok` (`125–165 t/s` in MLX/Metal) | Fused GDN + FlashAttn |
| `R-GDN-4D` layer decode (`1L`) | `~1.5 ms/tok` (PyTorch) | **`< 0.015 ms/tok`** | Register-resident `S` + Hamilton FMA + deadband skip |
| `RealWidelyLinearStuartLandau` (`1L`) | `~20.0 ms/tok` (Python loop) | **`< 0.20 ms/tok`** | Single fused SRAM fixed-point kernel, no `.item()` sync |
| `BipartiteStuartLandauMLP` (`1L`) | `~20.0 ms/tok` (25 Euler steps) | **`0.00 ms` delta** | Algebraic fixed-point fast path on digital; physical relaxation on analog |
| `StateCube3D` (`f64` paraboloid + monoid) | `< 0.1 ms` (Python) | **`< 0.02 ms`** (Rust SIMD) | Lock-free associative `CellLogMonoid`, `f64` paraboloid upper-hull |
| `48D` Hypercube ZSD lookup (`262K` slots) | `250.5 µs` (MPS `fp16`) | **`< 15 µs`** (`iron` Metal/CUDA) | `uint64` `1-bit` `XOR + popcount` + gather-only `int4` `V_bank` |
| `.hcube` Cartridge hot-swap / unmount | `0.66–2.62 ms` / `4.7 µs` | **`< 0.10 ms`** / **`< 1 µs`** | GPU pointer swap + pinned `1-bit K` / `uint32 tid` buffer |
| CPU BM25+Char4gram unstructured recall | `0.46–0.52 ms` (Python) | **`< 0.08 ms`** (Rust) | Deduplicated sentence table + SIMD IDF/char-4gram scorer |
| Pathway 4 Dormant off-task decode | `+0.2 ms/tok` | **`0.000 ms/tok`** | `evicted_len == 0` / O(1) presence-index branch guard before dispatch |

---

## 4. Fused `iron` Kernels for Hypercube ZSD Grafting, Native SWA Models & Hot-Swappable Cartridges

Empirical receipts governing this section:
- [`proofs/qwen3.5_0.8b_256k_context_receipt.json`](proofs/qwen3.5_0.8b_256k_context_receipt.json) (`sha256=948aa62666af3476`)
- [`proofs/gemma4_swa_hypercube_and_s5_ceiling_receipt.json`](proofs/gemma4_swa_hypercube_and_s5_ceiling_receipt.json) (`sha256=78f47c64bef156eb`)
- [`proofs/all_in_zsd_head_comparison_receipt.json`](proofs/all_in_zsd_head_comparison_receipt.json) (`sha256=07bc10e025f275a5`)
- [`proofs/code_hyperstate_cartridge_receipt.json`](proofs/code_hyperstate_cartridge_receipt.json) (`sha256=376872ad7b76c196`)
- [`proofs/mlx_hcube_frontier_suite_receipt.json`](proofs/mlx_hcube_frontier_suite_receipt.json) (`sha256=f03df9cc9cc9d3de`)
- [`proofs/qwen4_hcube_receipt.json`](proofs/qwen4_hcube_receipt.json) (`sha256=d0e9f418fd086eb3`)
- Pre-surgery ZSD certification protocol & permanent CPU-vs-ZSD trade-off record: [`09-dead-heads-zsd-calibration-and-hypercube-grafting.md`](09-dead-heads-zsd-calibration-and-hypercube-grafting.md)

### 4.1 Mandatory Pre-Surgery ZSD Probe Gate & Universal Residual-Norm Scaling (`alpha`)
- **Never hardcode ZSD head indices OR raw scalar `gain` values across checkpoints or model families.**
- **Universal Residual-Norm Scaling Law (`gain = alpha · ||h_res||_2`):** Final-layer residual norm `||h_res||_2` varies by **>1,500×** across model families (`~40` on `Qwen3.5-0.8B`, `42.5` on `Inkling-2-Mini`, `~50–72` on `Gemma 4`, `82.1` on `Qwen4-35B-A3B`, `557–612` on `Qwen3.8-27B`, **`32,482–65,310` on `GPT-OSS-20B`**). The onboarding CLI in both `butter` and `iron` MUST measure `||h_res||_2` on a single probe prompt and calibrate dimensionless **`alpha ∈ [0.6, 8.0]`** (hardcoding `gain = 280` yields `0.0%` on `GPT-OSS-20B` and `12.5%` on `Qwen3.8-27B`; switching to `gain = alpha · ||h_res||_2` immediately unlocked **`100.0%` strict EM** strictly inside `o_proj` across `GPT-OSS-20B`, `Qwen3.8-27B`, and `Inkling-2-Mini`!).
- **40×-Accelerated Last-Layer `TapReplay` Onboarding Probe:** Because zero-ablating a head in the final global attention layer never changes layers `0..L-2`, run the full backbone **once per calibration domain** (`6–8` forwards total), cache the exact tensors entering `layers[L-1]`, and replay only `layers[L-1] → final_norm → lm_head` across all `H` heads (verified bit-exact `9.8008 == 9.8008` WT2 PPL on `Qwen4-35B-A3B`, cutting 35B onboarding time from ~10 min to `< 15 s`!).
- Before `butter` or `iron` enables Hypercube grafting on any checkpoint, onboarding MUST run the **8-Domain Zero-Ablation ZSD Audit** (`WikiText-2`, `Code`, `Math`, `JSON`, `Ops/State`, `Science`, `Tool Calling`, `Multilingual` — see Doc `09`) and emit a signed `zsd_profile.json` manifest:
  - Certified `(layer_idx, zsd_head_indices)` with lowest multi-domain worst-case `ΔPPL` and injection topology (`in_oproj_post_gate`, `post_pan_additive`, or `post_hc_mixer_additive`).
  - Precomputed damped readout pseudoinverse `W_pinv = W_{o,zsd}^T (W_{o,zsd} W_{o,zsd}^T + 1e-2 I)^{-1}`, `final_norm_gamma` (measured via `norm(ones)` so `weight` vs `1 + weight` conventions never drift), `W_U_mean`, measured `||h_res||_2`, calibrated dimensionless `alpha`, calibrated `stop_tid` (testing both `EOS` and `"\n"`!), and `subspace_recon_cos`.
- **Subspace Rank Budget Rule (`cos ≈ sqrt(k · d_head / d_model)`):**
  - `Qwen4-35B-A3B` (`d_head=256, D=2048, 16H`): **`8H` = `100.0%` FULL RANK (`cos = 1.000`, `top4 max ΔPPL = 0.032–0.050`)**.
  - `Gemma 4 E2B` (`d_head=512, D=1536, 8H`): `2H` = `66.7%` (`cos = 0.814`); **`3H` = `100.0%` FULL RANK (`cos = 1.000`)**.
  - `Qwen3.8-27B` (`d_head=256, D=5120, 24H`): `16H` = `80.0%` (`cos = 0.901`, `top4 max ΔPPL = 0.006–0.055`); **`20H` = `100.0%` (`cos = 1.000`)**.
  - `Inkling-2-Mini` (`d_head=128, D=2304, 24H`): `12H` = `66.7%` (`cos = 0.813`, **`top4 max ΔPPL = 0.002–0.007`** — cleanest Tier-1 heads tested!).
  - `Gemma 4 E4B` (`d_head=512, D=2560, 8H`): `3H` = `60.0%` (`cos = 0.782`); `4H` = `80.0%` (`cos = 0.898`).
  - `GPT-OSS-20B` (`d_head=64, D=2880, 64H`): `24H` = `53.3%` (`cos > 0.71`, `top4 max ΔPPL = 0.005–0.023`).
  - `Qwen3.5-0.8B` (`d_head=256, D=1024, 8H`): `2H` = `50.0%` (`cos = 0.758`).
  - Narrow-head small models (`Llama-3.2-1B`, `d_head=64, D=2048, 32H`): `8H` = `25%` (`cos = 0.443`) → allocate across 2 upper layers or train a tiny `W_o` reader adapter.

### 4.2 Fused `1-Bit` XOR-Popcount (`48D`) + Lazy/Int4 `V_bank` Kernel
- **Key storage (`6–8 bytes / slot`):** Pack every `48D {-1,+1}` hypercube key (`20b scope || 20b key || 8b step`) into a single `uint64` (`48` payload bits + `16` bits cartridge/namespace tag). At `262,144` slots (`256K` tokens), the entire key bank is **`1.5–2.0 MB`**, fitting inside GPU L2 / Apple Silicon SLC cache!
- **Exact Hamming attention in 1 instruction:** Replace `fp16` GEMV (`K @ q`) with exact integer dot product:
  $$\langle k_i, q \rangle = 48 - 2 \cdot \operatorname{popcount}(K_i \oplus q)$$
  At $\beta = 5.0$, an exact match (`popcount = 0`, score `240`) suppresses even a **1-bit-flipped Hamming neighbor** (`popcount = 1`, score `230`) by $e^{10} \approx 22{,}026\times$ (`attn_peak = 0.9991` at `262K` slots).
- **Gather-only `V` readout (no dense `softmax @ V` GEMV!):**
  - When `min_popcount == 0` (exact match), short-circuit straight to **1 single row gather** (`V_bank[winner_idx]`), eliminating `99.999%` of memory bandwidth!
  - **Two `V` storage modes for `.hcube` cartridges:**
    1. *Pre-projected `int4` `V_bank`* (`~258 B/slot` for `512D` ZSD slice → `3.06 MB` for 41 Python files / `11,860` slots): zero matmul on decode, direct `int4 → bf16` dequant into the ZSD head slice.
    2. *Compact `uint32 tid` table* (`10 B/slot` = `6 B` `1-bit K` + `4 B` `tid` → **`115.8 KB`** for 41 Python files!): on exact match, gather `tid`, fetch `W_U[tid]` from the already-resident embedding table, multiply by `final_norm_gamma` and cached `W_pinv` (`1` tiny `D × k·d_head` matvec, `< 5 µs`!) — **26× smaller on disk and completely model-agnostic until mount time!**

### 4.3 Architecture-Specific Injection Kernels (`Qwen3.5` vs `Gemma 4` vs `GPT-OSS`)
Our cross-family experiments revealed three distinct attention output topologies that `iron` MUST dispatch cleanly per model family:

| Model Family | Native SWA? | Attention Output Topology | `iron` Fused ZSD Injection Rule | Verified `S6` / `S7b` (`int4`) |
|---|---|---|---|---|
| **`Qwen3.5` (`0.8B/2B/9B`)** | No (18 GDN + 6 Global) | **Gated Attention** (`q_proj` gate chokes `o_proj` input) | Inject **post-gate**, directly into ZSD head slice of `o_proj` input (additive before `W_o`) | **`100.0%` / `100.0%`** (`0.0` KL) |
| **`Gemma 4` (`E2B` / `E4B`)** | **Yes (`SW-512`, 4:1 / 5:1)** + `18–20` KV-shared layers | **`post_attention_layernorm` RMS clamp** (`||PAN(o)|| ≤ ~20` vs `||res|| ≈ 72`) | **Preferred:** Fused **post-PAN additive lane** (`res + PAN(o_live) + g · W_{o,zsd} v`) on top global layer (`L34`/`L41`), NEVER mutating `L14`/`L23` shared KV!<br>**Fallback:** Stack `2` global layers (`L29+L34` / `L35+L41`) strictly pre-PAN (`80%` strict on E4B) | **E2B:** `100% / 100%` (`0.0` KL)<br>**E4B (MLX):** `100% / 97.5%` / **`100%` RepoCode** (`0.11 ms` mount) / **`100%` `S5_v2`** |
| **`GPT-OSS-20B`** | **Yes (`SW-128`, 1:1)** (`64H × 64D`, `||res||=65,310`) | Standard Pre-Norm + learned sinks (`o_proj` direct to residual) | Inject strictly inside `L23.self_attn.o_proj` (`24` cleanest ZSD heads) with residual-scaled `gain = alpha · ||h_res||_2`! | **`100.0%` `S6` / `100.0%` `S7b` / `100.0%` RepoCode** (`0.11 ms` mount, `0.0` KL) |
| **`Qwen3.8-27B`** | No (`48` GDN + `16` Global, `||res||=557–612`) | **Swish-Gated Attention** (`o_proj(attn * swish(gate))`) | Inject **post-gate**, strictly inside `L63.self_attn.o_proj` (`16` ZSD heads, `cos=0.901`) with residual-scaled `gain = alpha · ||h_res||_2`! | **`100.0%` `S6` / `100.0%` `S7b` / `100.0%` RepoCode** (`0.13 ms` mount, `0.0` KL) / **`90.6%` `S5_v2`** *(beats `65.6%` Full-KV!)* |
| **`Inkling-2-Mini`** | **Yes (`SW-1024`, 5:1)** + `3×` Looped Core (`48` eff. layers) | **Sigmoid-Gated Attn + `post_attention_convolution`** + `BlockAttentionResidual` | Inject **post-gate**, strictly inside `L23.self_attn.o_proj` (`12` cleanest ZSD heads, `ΔPPL = 0.002–0.007`, `cos = 0.813`) with residual-scaled `alpha`! | **`100.0%` `S6` / `100.0%` `S7b` / `95.0%` RepoCode** (`0.18 ms` mount, `0.0` KL) / **`93.8%` `S5_v2`** *(matches `93.8%` Full-KV!)* |
| **`Qwen4-35B-A3B`** | No (`30` GDN + `10` Global, `1M` ctx, `256` experts) | **Sigmoid-Gated Attn + 4-Stream `hyper_connection_mixer`** (`hc_norm` clamp!) | **Preferred:** Fused **post-`hyper_connection_mixer` additive ZSD lane** (`margin +123`, `100%` `S7b` sub) on `L39` (`8` Tier-1 heads, `cos=1.000`).<br>**Fallback:** `in_oproj` (`alpha >= 8–12`, `100%` `S6`, `66.7%` `S7b`). | **`100.0%` `S6`** / `66.7%` `in_oproj` (`100%` post-HC) `S7b` (`0%` decoy, `0.0` KL) / **`100.0%` `S5_v2`** *(matches `100%` Full-KV!)* |

- **Universal Stop-Token Rule (Calibrate `EOS` vs `"\n"` in Onboarding):** Store the calibrated terminal stop token (`tok.eos_token_id` on Gemma 4 / GPT-OSS / Qwen3.8 / Inkling-2, or `"\n"` when special EOS IDs like Qwen4's `248046` have suppressed logits) in slot `step = value_len`, and terminate cartridge readout when the model emits `EOS` OR any token containing `"\n"` (handling Gemma 4's distinct `"\n\n"` token, raising E4B strict `S7b_v2` EM from `17.5% → 97.5%`!).

### 4.4 Dual-Plane Memory Routing in `iron` (Why NOT Put Hash Routing Inside Neural Weights)
Directly proven by [`all_in_zsd_head_comparison_receipt.json`](proofs/all_in_zsd_head_comparison_receipt.json):
- **Do NOT train `Q_proj` to predict cryptographic hashes:** Neural `Q_proj → 40-bit FNV1a` collapses to `12.5%` on seen scopes and **`0.0%`** (`47.3%` bit acc) on unseen OOD scopes.
- **Implement a 2-Tier / Dual-Plane Engine in `iron`:**
  1. **Exact State & Code Plane (Default ON, `2.82M tok/s` CPU Rust ingest, `0.000000` KL):**
     - Asynchronous Rust thread runs `CellLogMonoid` + `QuarantinePlane` (or `tree-sitter` AST compiler for code repos) over evicted tokens off the decode critical path.
     - Deterministic O(1) presence index checks whether the active query matches a mounted `(scope, key)` key; only on a hit does `iron` pass `q_u64` into the fused ZSD XOR-popcount kernel (`100%` on unseen `S6`/`S7b`, `0%` decoy, `0.000000` KL).
  2. **Unstructured / Paraphrased Prose Plane (Two Options):**
     - **Fast CPU Tier (`< 0.08 ms` Rust, zero evicted-stream GPU prefill):** Deduplicated BM25 + Char-4gram sentence index over evicted text; hit `100.0%` R@2 on `S5_v2` (both clean & entity-omitted paraphrases) → **`90.6%` on Gemma 4 E2B** and **`100.0%` on Gemma 4 E4B** (beating `Full-KV` `96.88%`!).
     - **Optional In-Head Neural SimHash Plane (`ZSD Head H5`, `48D` `1-bit`/`int4`):** When evicted streams are already prefilled on GPU, store contrastively projected `K_zsd(h_evicted)` in a dedicated second ZSD head for pure-neural semantic retrieval (`78.1%` R@1 `int4` / `71.9%` `1-bit` on unseen paraphrased prose), leaving exact rollback/arithmetic strictly to Plane 1.

### 4.5 Hot-Swappable `.hcube` Cartridge Lifecycle ABI
To support LoRA-like hot-swappable domain cartridges (verified in [`code_hyperstate_cartridge_receipt.json`](proofs/code_hyperstate_cartridge_receipt.json): `41` Python files compiled in `546 ms` with **zero gradient steps**, mounted in `2.6 ms`, hot-swapped in `0.66 ms`, associatively merged `Code ⊕ Ops` with `0` collisions, unmounted in `4.7 µs` with `0.000000` logit diff):
- **Standardize the `.hcube` v2 binary container in `iron` & `butter` (`128-bit` default — zero collisions at `10M+` scale; see Section 4.7):**
  ```text
  [Header: magic="HCUB", version=2, domain_tag, cartridge_id_u16, n_slots, key_bits=128, v_mode={tid_u32 | int4_preproj}, monoid_sha256]
  [KeyTable:   uint64[n_slots, 2]]       // 128-bit Hypercube key (60b blake2b(scope) || 60b blake2b(key) || 8b step; 16 B/slot)
  [ValueTable: uint32[n_slots]]          // 4 B/slot -> 20 B/slot total (OR int4[n_slots, k*d_head] + fp16[n_slots] scales)
  [PresenceIdx: RobinHoodHashSet<u128>]  // O(1) exact gate guaranteeing 0.000000 dormant KL
  [CellLogDelta: optional serialized CellLogMonoid] // Enables associative incremental git-diff updates!
  ```
- **Runtime Engine Operations:**
  - `iron.mount(slot_id, cartridge_ptr)` — `< 0.1–0.18 ms` GPU pointer bind; zero model reload, zero weight mutation, multi-tenant safe (per-request cartridge pointer in continuous batching!).
  - `iron.merge([cart_a, cart_b])` — O(1) slice concatenation in orthogonal `2^120` key space (`0` cross-domain interference even at `10M+` facts; supports stacking `L2 Session ⊕ L3 RepoCode/OrgDocs ⊕ L4 Episodic` simultaneously!).
  - `iron.apply_diff(cart, changed_files)` — incremental AST / `CellLogMonoid` re-index on `git diff` / file save (`< 5 ms` per edited file!).
  - `iron.unmount(slot_id)` — `< 1 µs` pointer clear; bit-exact `0.000000` logit restoration.

### 4.6 Production Implementation Roadmap: `butter` (Apple Silicon / Rust / Metal / MLX) vs `iron` (CUDA / Triton / Multi-Tenant Serving)

#### Complete 7-Model Verified Scorecard (`48D int4` `.hcube` + `0.5 ms` CPU BM25+Char4gram Unified Combo)

| Model | Backbone Quant / Runtime | ZSD Injection Mode | `S6_v2` Strict | `S7b_v2` Strict (`Decoy`) | Repo Code `.hcube` (`mount`) | `S5_v2` Unified Combo (`vs Full-KV`) | `S3b_v2` KL |
|---|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-0.8B`** | `bf16` (MPS) | `L23` `in_oproj` (`2H`) | **`100.0%`** | **`100.0%`** (`0%`) | **`90.0%`** (`2.62 ms`) | `71.9%` *(vs `75.0%`; `0.8B` oracle=`56.3%`)* | **`0.0`** |
| **`Gemma 4 E2B`** | `bf16` (MPS) | `L34` `post_pan_additive` (`2H`) | **`100.0%`** | **`100.0%`** (`0%`) | — | **`90.6%`** *(vs `93.8%`)* | **`0.0`** |
| **`Gemma 4 E4B`** | `4-bit` affine (MLX) | `L41` `post_pan_additive` (`3H`) | **`100.0%`** | **`97.5%`** (`0%`) | **`100.0%`** (`0.11 ms`) | **`100.0%`** *(beats `96.9%` Full-KV!)* | **`0.0`** |
| **`GPT-OSS-20B`** | `MXFP4 + Q8` (MLX) | `L23` `in_oproj` (`24H`, `||res||=32.5–65.3K`) | **`100.0%`** | **`100.0%`** (`0%`) | **`100.0%`** (`0.11 ms`) | `28.1%` *(beats `21.9%` raw Harmony)* | **`0.0`** |
| **`Qwen3.8-27B`** | `4-bit` affine (MLX) | `L63` `in_oproj` (`16H`, `cos=0.901`) | **`100.0%`** | **`100.0%`** (`0%`) | **`100.0%`** (`0.13 ms`) | **`90.6%`** *(beats `65.6%` by **`+25 pp`**!)* | **`0.0`** |
| **`Inkling-2-Mini`** | `NVFP4 + MXFP8` (MLX) | `L23` `in_oproj` (`12H`, `ΔPPL 0.002–0.007`) | **`100.0%`** | **`100.0%`** (`0%`) | **`95.0%`** (`0.18 ms`) | **`93.8%`** *(matches `93.8%` Full-KV!)* | **`0.0`** |
| **`Qwen4-35B-A3B`** | `int4`-MoE + mmap PLE (MPS) | `L39` `in_oproj` / `post_hc` (`8H`, `cos=1.000`) | **`100.0%`** | `66.7%` / **`100%` post-HC** (`0%`) | `25.0%` `in_oproj` (`0.013 ms`) | **`100.0%`** *(matches `100.0%` Full-KV!)* | **`0.0`** |

#### Concrete Implementation Checklist for **`butter`** (Local Edge: Rust + Metal + MLX)
1. **Shared Rust Core Crate (`hcube-core`, zero GPU dependency):**
   - `CellLogMonoid` + `QuarantinePlane` streaming ingestor (`> 16M tok/s` verified on `10.44M` tokens), lock-free associative chunk merge, and `blake2b_60bit` `u128` (`2 × uint64`) key packer (`0` collisions at `250K+` entities; single ARM NEON `veorq_u8 + vcntq_u8` register!).
   - `tree-sitter` incremental AST compiler for Code `.hcube` cartridges (`< 5 ms` per saved file diff; `20 B/slot` compact `128-bit` + `uint32 tid` binary container).
   - Deduplicated CPU BM25 + Char-4gram sentence index (`< 0.08 ms` in Rust) + `1-bit 384D` (`48 B/doc`) NEON XOR-popcount scanner serving unstructured prose fallback and L3/L4 routing.
   - Exact O(1) `RobinHoodHashSet<u128>` presence gate (`evicted_len == 0` OR key miss → zero GPU dispatch, provable `0.000000` KL).
2. **Metal / MLX Runtime Integration (`butter-metal` / `mlx-lm`):**
   - **Zero-copy unified-memory cartridge mount:** `.hcube` `KeyTable` (`uint64[N, 2]` / `u128[]`) and `ValueTable` (`uint32[]` or `int4`) live directly in Apple Silicon unified memory (`0.108–0.168 ms` mount verified live in MLX on `14K–24K` `128-bit` slots!).
   - **Quantized-weight native onboarding:** Compute `W_pinv` once from `mx.dequantize(o_proj)` and `W_U` rows from `mx.dequantize(lm_head)` — proven fully compatible with **4-bit affine, MXFP4, Q8, NVFP4, and MXFP8** backbones without ever dequantizing the full model!
   - **Fused Metal ZSD Kernel:** Single Metal compute shader running `128 - 2 * (popcount(K_hi ^ q_hi) + popcount(K_lo ^ q_lo))` across threadgroups + single-row winner gather + additive scatter into either `o_proj` ZSD head slices (Qwen3.5/3.8, GPT-OSS, Inkling-2) or post-PAN / post-HC-mixer residual lane (Gemma 4, Qwen4).
   - **Disk-backed mmap PLE / expert streaming pattern (for 35B+ edge models):** Keep multi-GB n-gram embedding tables (`Qwen4` 41 GB PLE) OS-mmapped with `unique()` row deduplication so 35B–55B MoEs run comfortably in `~22 GB` on 64 GB Macs.

#### Concrete Implementation Checklist for **`iron`** (Server: CUDA / Triton / Continuous Batching)
1. **Mandatory Onboarding CLI (`iron onboard --model <ckpt>`):**
   - Runs the 40×-accelerated `TapReplay` 8-domain ZSD zero-ablation probe, measures `||h_res||_2`, auto-calibrates dimensionless `alpha ∈ [0.6, 8.0]` and `stop_tid` (`EOS` vs `"\n"`), verifies `0.000000` dormant KL and `>= 95%` probe recall, and signs `zsd_profile.json` + cached `W_pinv` (`bf16`/`fp32`).
   - Automatically selects topology dispatch flag (`IN_OPROJ_POST_GATE` | `POST_PAN_ADDITIVE` | `POST_HC_MIXER_ADDITIVE`) from model config.
2. **Fused Triton / CUDA Kernel (`hcube_zsd_decode_kernel`):**
   - **Batched multi-tenant pointer table:** Continuous batching passes a `uint64* cart_k_ptrs[B]` (`[n_slots, 2]` `128-bit` keys), `uint32* cart_v_ptrs[B]`, `uint64 q_keys[B, 2]`, and `uint8 active_mask[B]` per sequence in the batch. Sequences with `active_mask[b] == 0` early-exit in 1 warp instruction (`0.000000` KL, zero bandwidth!).
   - Active sequences execute `__popcll(K_hi[i] ^ q_hi) + __popcll(K_lo[i] ^ q_lo)` in L2/SRAM (`< 20 µs` even at `262K` slots; or direct `O(1)` `win_tid` pass-through `< 5 µs`), gather only the winning `tid` (or `int4` `V` row), project lazily via cached `W_pinv`, and accumulate directly into the target ZSD head / post-norm residual tile.
3. **Multi-Tenant Cartridge Pool & Security Boundary:**
   - Because query presence gating and cartridge routing run deterministically in Rust/CPU before GPU dispatch, tenant A can NEVER attend to tenant B's `.hcube` (hard pointer isolation + RBAC check on `mount()`), and `iron.merge([org_code, team_docs, session_state, episodic_l4])` composes multiple `.hcube` cartridges per request in `< 0.17 ms` with zero cross-cartridge interference in `2^120` key space.
4. **Why Keep CPU Symbolic/Lexical Routing (Not Neural `Q_proj → Hash`) in Production:**
   - Proven in [`all_in_zsd_head_comparison_receipt.json`](proofs/all_in_zsd_head_comparison_receipt.json) and documented in Doc `09` Section 7: deterministic CPU routing delivers `100%` unseen OOD generalization, exact `REVERT`/`DELTA`/quarantine, provable `0.000000` KL, and `2.82M tok/s` ingest without GPU prefill over evicted tokens. Reserve in-head neural `48D` SimHash (`Arm 3` on a dedicated second ZSD head) strictly for deployments that already GPU-prefill evicted chunks and need zero-parser neural semantic matching.
5. **Deep-Dive `.hcube` Math, Chained Document Embeddings, & CPU/GPU/ANE Kernel Blueprints:**
   - See standalone playbook [`13-hypercube-cartridges-math-design-and-kernels.md`](13-hypercube-cartridges-math-design-and-kernels.md) and [`proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json`](proofs/bm25_routed_hcube_and_chained_embeddings_receipt.json) (`sha256=59aa7794cfefb8bb`) for: (a) raw `BM25` decoy collapse vs `.hcube` on `S7b_v2`, (b) `Hybrid (BM25 + 1-bit 384D Emb)` fuzzy routing into `.hcube` (`87.5%` verbatim on `Inkling-2-Mini`, `0%` off-task FPR), (c) 3-hop chained document embeddings (`1-bit 384D` `48 B/doc` Hop 0 → exact `48-bit` `.hcube` links → ZSD readout), (d) **pre-softcap** `alpha` margin calibration (using punctuation-bearing calibration probes like `ingest_chunks` on softcapped models such as `Gemma 2/3/4`), and (e) full Rust NEON/AVX-512, Metal, Triton/CUDA, and Apple Neural Engine (ANE CoreML embedder) kernel designs.

### 4.7 `10M+` Arbitrary Context Scaling (`128-bit` Keys), `[2048, 4096]` Sawtooth Peak Window, & `L1 / L2 / L3 / L4` Cache Hierarchy

Empirically verified end-to-end across **`10,437,737` real BPE tokens** (`4,883 × 2,048` exact strides, `69,097` WikiText-2 paragraphs) in [`src/onn_geometry/exp_128bit_10m_2048batch_l1_l4.py`](src/onn_geometry/exp_128bit_10m_2048batch_l1_l4.py) → [`proofs/hcube_128bit_10m_2048batch_l1_l4_receipt.json`](proofs/hcube_128bit_10m_2048batch_l1_l4_receipt.json) (`sha256=a7b6e75a172063c3`).

#### A. Three Mandatory Scaling Knobs for `1M → 10M+` Contexts
1. **Default Production Key Width = `128-bit` (`60b blake2b(scope) || 60b blake2b(key) || 8b step`, `2 × uint64 = 16 B` key + `4 B` `tid` = `20 B/slot`):**
   - Live empirical collision benchmark on `N` distinct entities sharing 4 attributes (`attr_0..attr_3`):
     | Unique Facts (`N`) | `48-bit` (`20+20+8`) Scope / Pair Collisions | `64-bit` (`28+28+8`) Scope / Pair Collisions | **`128-bit` (`60+60+8`) Scope / Pair Collisions** |
     |---:|---:|---:|---:|
     | `10,000` | `16` / `0` | `0` / `0` | **`0` / `0`** |
     | `50,000` | `1,172` / `200` | `8` / `1` | **`0` / `0`** |
     | `100,000` | `3,406` / `1,044` | `26` / `3` | **`0` / `0`** |
     | **`250,000`** | **`24,414` / `6,686`** *(silent overwrites!)* | **`133` / `31`** | **`0` / `0`** |
   - **Bonus:** A `128-bit` key fits inside **1 single `128-bit` ARM NEON register** (`veorq_u8 + vcntq_u8`), holds **`0.9991` softmax peak** even at **`10,000,000` dense slots (`152.6 MB`)** against 20 adversarial 1-bit decoys (`~0.71 ms` est. 1-core Rust NEON at `1M` slots, `~7.14 ms` at `10M`; `< 0.1 µs` via `O(1)` RobinHood presence gate), and pushes background separation from $e^{240} \to e^{640}$.
2. **Hierarchical Chained `.hcube` Trees for Unstructured `10M`-Token Prose:**
   - Partition long streams into `~256` chapters (`~40K` tokens/chapter) with a **Level-0 Chapter Inverted Index / `1-bit` Summary Table → exact `128-bit` pointers → Level-1 Paragraph `BM25+Char4gram` + `1-bit 384D`**.
   - Verified over **`10.44M` tokens (`69,097` paragraphs):** `Chap R@4 = 100.0%`, `Para R@1 = 90.6%`, **`Para R@2 = 93.8%`**, feeding L1 to hit **`90.6%` (`Gemma 4 E4B`)** and **`87.5%` (`Inkling-2-Mini`)** live `S5_v2` EM out of `10.44M` tokens!
3. **Two-Tier Async Indexing (`< 1 s` Ready + Background ANE Embeddings):**
   - **Tier 1 (Immediate, Synchronous):** CPU `CellLogMonoid` + `QuarantinePlane` + Chapter `BM25` ingests **`10,437,737` tokens in `0.63 s` single-core Python (`16.63M tok/s`)** with bit-exact associative SHA-256 invariance (`2048 == 4096 == Parallel-8c`, `9b21732e997f3927`) — ready for exact queries in under 1 second!
   - **Tier 2 (Asynchronous Background):** Stream `1-bit 384D` (`48 B/chunk`) semantic embeddings on ANE (`< 1W` in `butter`) or spare GPU batch (`iron`) for zero-overlap paraphrases, or mount pre-compiled `.hcube` packs directly from disk.

#### B. The 4-Tier `L1 / L2 / L3 / L4` Hierarchical Memory Cache Architecture (`butter` & `iron`)

| Cache Tier | What Lives Here | Storage & Hardware Plane | Eviction / Ranking Policy | Verified `10.44M` Live Performance |
|---|---|---|---|---|
| **L1 — Active GPU Window** | System prompt (`<bos>` + sinks pinned) + recent conversation + injected L2/L4 prose snippets | **GPU Live KV Cache (`[2048, 4096]` Sawtooth)** | Evict oldest `2048` tokens when buffer hits `4096` (keep `0..3` sinks) | Pinned in peak decode band (`52.6–56.4 tok/s` Gemma 4; peak `21.3 tok/s` @ `4K` Inkling-2) |
| **L2 — Longer Session Context** | Evicted `10M+` session history: exact `SET`/`DELTA`/`REVERT` cells + hierarchical prose chapters | **CPU Rust / Unified Mem `128-bit` `.hcube` (`20 B/slot`)** + Chapter Inverted Index | Lossless associative `CellLogMonoid` + `QuarantinePlane` (`0%` decoy); 2-level chapter→para prose lookup | **`100.0%`** (`Inkling-2`) / **`96.9%`** (`Gemma 4 E4B`) 32 needles across **`9.29M`-tok span** (`0%` decoy); **`87.5%–90.6%`** `10M` `S5_v2` |
| **L3 — Context-Tied Documents & Code** | Mounted `repo.hcube` (AST + call graph) & `docs.hcube` (SOPs, specs, PDFs tied to active task) | **ANE Embedder → CPU NEON `1-bit 384D` (`48 B/doc`) Hop 0 → `128-bit` exact links → GPU ZSD** | Hot-swappable per task/request (`0.11–0.17 ms` mount); associative `L2 ⊕ L3 ⊕ L4` (`0` collisions) | **`83.33%`** 3-hop verbatim strict EM on **BOTH** models (`10/10` Hop-0 hits emitted verbatim, `0%` decoy) |
| **L4 — Temporal-Decay & Pinned Episodic Memory** | Cross-session preferences, architecture decisions, & pinned permanent policies | **CPU NEON `1-bit 384D` + `BM25` → `128-bit` `.hcube` ZSD** | **Relevance-Gated Additive ACT-R + Pinning** (below!) — **NEVER** raw `rel * exp(-λ Δt)`! | **`100.0%` (`12/12`)** strict ZSD EM on **BOTH** models vs `25.0%` naive (`λ=0`) & `75.0%` unpinned decay (`0%` decoy) |

- **Mandatory L4 Ranking Formula (Empirically Proven Against Three Failure Modes):**
  - *Anti-pattern 1 (`Naive Relevance Only, λ = 0`):* Scored **`25.0%`** because stale `150-day`-old verbatim memories outscored fresher updates.
  - *Anti-pattern 2 (`Unbounded Multiplicative Decay, rel * exp(-λ Δt)`):* Scored **`50.0%`** because unrelated brand-new or pinned memories hijacked unrelated queries.
  - *Anti-pattern 3 (`Gated Decay Without Pinning`):* Scored **`75.0%`** — fixed all 9 temporal updates but **forgot all 3 pinned permanent policies**!
  - **Production L4 Formula (`100.0%` verified):**
    $$S_{\text{L4}}(q, m, t) = \underbrace{\big(0.65\,\operatorname{sim}_{1\text{b}}(q, m) + 0.35\,\tanh(\text{BM25}/6)\big)}_{\operatorname{rel}_{\text{bal}}(q, m)} \;+\; 0.50 \cdot \mathbb{I}\!\big[\operatorname{sim}_{1\text{b}} \ge \tau_{S3b}\ \lor\ \text{BM25} \ge 4.0\big] \cdot \begin{cases} 1.25 & \text{if } m \text{ is pinned} \\ e^{-\lambda \cdot \Delta t_{\text{days}}} & \text{otherwise } (\lambda = 0.03) \end{cases}$$

#### C. `[2048, 4096]` Sawtooth Window & `1024/2048` Optimal Prefill Batching — Live Metal Measurements

Measured live on Apple Silicon Metal (`hcube_128bit_10m_2048batch_l1_l4_receipt.json`, `sha256=a7b6e75a172063c3`):

| Model (4-bit MLX) | Prefill `256` / `512` / **`1024`** / **`2048`** / `4096` (`tok/s`) | Decode `@512` / **`@2048`** / **`@4096`** / `@8192` / `@16384` (`tok/s`) | `4096 → 2048` Re-Prefill Overhead (`butter` local) |
|---|---|---|---|
| **`Gemma 4 E4B`** | `537.5` / `545.9` / **`542.0`** / **`540.9`** / `513.6` *(drops past 2K!)* | `58.2` / **`56.4`** / **`52.6`** / `46.1` / `44.7` *(−23% by 16K!)* | `3.79 s` / 2K dec (`9.15%`) → **`0.0%`** with SWA global ring-buffer! |
| **`Inkling-2-Mini`** | `271.4` / `303.6` / **`310.0`** / `271.7` / **`331.9`** | `20.5` / `18.2` / **`21.3` (PEAK!)** / `20.9` / `20.4` | `7.54 s` / 2K dec (`6.74%`) → **`0.0%`** with SWA global ring-buffer! |

- **Production Eviction Dispatch Rule for `butter` vs `iron`:**
  1. **Hybrid GDN / Linear-Attention Models (`Qwen3.5`, `Qwen3.8`, `Qwen4`) & Server `iron` (H100/B200 where `2048` prefill is `~20–40 ms`, `< 0.5%` overhead):** Use **`[2048, 4096]` Sawtooth Stride Re-Prefill** — when live KV hits `4096`, evict oldest `2048` tokens to L2 `.hcube`, reset recurrent GDN state $S_t$, and re-prefill the fresh `2048`-token tail in **one peak-speed `2048` (or `2 × 1024`) batch** (100% exact native RoPE `0..2047` + permanently unsaturated GDN state!).
  2. **Local Edge `butter` on Native-SWA Models (`Gemma 4`, `Inkling-2`, `GPT-OSS`):** Native SWA layers already slide in hardware; keep global layers inside `[2048, 4096]` using **in-place StreamingLLM sink-preserving ring eviction** (pin positions `0..3`, evict oldest `2048` slots without re-prefill $\to$ **`0.0%` refresh overhead** while staying locked in the `2K–4K` peak decode band!), using `1024/2048` chunked prefill strictly for initial prompt / large L3 document ingestion!

#### D. Complete Live `10.44M`-Token `128-bit` L1–L4 Scorecard (`sha256=a7b6e75a172063c3`)

| Model (MLX 4-bit) | Unified `L2⊕L3⊕L4` Bank (`mount`) | L1 Base (`10M`) | **L2 `10M` 32 Needles (`128b` ZSD)** | **L2 `10M` `S5_v2` (Hier → L1)** | **L3 `128b` 3-Hop Chains** | **L4 Decay+Pin (`vs Naive`)** | `S3b_v2` KL (`10M` Mounted) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Inkling-2-Mini`** | `14,367` slots (`281 KB`, **`0.108 ms`**) | `0.0%` | **`100.0%`** (`32/32`, `0%` decoy, peak `0.9999`) | **`87.5%`** (`28/32`) | **`83.33%`** (`0%` decoy) | **`100.0%`** *(vs `25.0%`)* | **`0.00000000`** |
| **`Gemma 4 E4B`** | `24,536` slots (`479 KB`, **`0.168 ms`**) | `0.0%` | **`96.88%`** (`31/32`, `0%` decoy, peak `0.9999`) | **`90.62%`** (`29/32`) | **`83.33%`** (`0%` decoy) | **`100.0%`** *(vs `25.0%`)* | **`0.00000000`** |

### 4.8 Unified `CachePool` & Native MLA Support (`DeepSeek-V2 / V3 / V4`) in `butter` & `iron`

Because both `butter` and `iron` serve **MLA** models (including **DeepSeek-V4**) alongside GQA, SWA, and GDN/SSM hybrids, apply three hard architectural rules (audited against `huggingface/transformers#50801`):

1. **Adopt the Unified `CachePool` Slab Allocator (`butter` & `iron`):**
   - Pre-allocate **one unified raw-byte memory pool** sliced into fixed-size chunks (`sectors`) and hand slices to heterogeneous per-layer allocators sharing the same pool with zero inter-family fragmentation:
     - `FullAttentionAllocator` (standard K/V pages for GQA global layers)
     - `SlidingWindowAllocator` (fixed ring-buffer pages for SWA layers like `Gemma 4` / `GPT-OSS`)
     - `MLALatentAllocator` (1 packed row per token storing `[c_KV | k_rot]` side by side — e.g., `512 + 64 = 576` elements/token/layer on V3-class MLA, `~3.5×` smaller than 8-head GQA; note `57×` headlines only compare against 2017 128-head MHA)
     - `RecurrentStateAllocator` (fixed $O(1)$ matrix state slabs for GDN / Mamba-2 / ONN layers)
2. **NEVER Copy Naïve Decode-Time `kv_b_proj` Re-Expansion (`transformers#50801` Anti-Pattern):**
   - `transformers#50801` packs `[c_KV | k_rot]` in the pool, then runs `index_select` + `kv_b_proj` to re-materialize full multi-head K and V for *all* cached tokens on **every decode step** (`supports_block_table = False`), causing `57.9K–82.5K` peak activation elements per cached token, `156–161 GB` peak VRAM, and a `3×` decode slowdown from `1K → 8K` (`1,033 → 340 tok/s`).
   - **Mandatory `iron` / `butter` MLA decode path:** Use **weight absorption** (fold $W^{UK}$ into $W^Q$ so queries attend directly in compressed $c_{\text{KV}}$ space, and fold $W^{UV}$ into $W^O$ post-attention) paired with a **paged FlashMLA kernel** (CUDA/Hopper/Blackwell in `iron`) or **latent-space fused Metal MLA kernel** (`butter`) operating directly on block-tabled `[c_KV | k_rot]` rows—**zero full-KV materialization during decode**! (Keep non-absorbed expansion only for compute-bound long-prompt prefill where FlashAttention GEMM wins.)
3. **Composable Stacking of MLA + `L1–L4` `.hcube` ZSD Cartridges:**
   - MLA and `.hcube` solve completely orthogonal axes: **MLA** shrinks the *constant factor* of the $O(T)$ L1 GPU attention cache (`~3.5×` vs GQA) via a training-time low-rank bottleneck, while **`L1–L4` `.hcube`** keeps L1 **strictly $O(1)$ bounded (`[2048, 4096]` sawtooth)** across `10M+` tokens and stores exact state/code/memory at `20 B/slot` on CPU (`128-bit` keys, `0.000000` dormant KL).
   - **ZSD grafting on MLA (`DeepSeek-V4`):** Because MLA attention outputs still flow through multi-head `o_proj` (either pre-absorption `W_o` or absorbed `W_o @ W^{UV}`), certify ZSD heads via the standard 8-domain zero-ablation gate (Section 4.1) and inject the `.hcube` readout cleanly into the certified `o_proj` ZSD head slice (or post-attention residual-scaled additive lane) without touching the packed `[c_KV | k_rot]` latent cache.

---

## 5. Cross-Model Geometric Bridges & Onboarding Extensions (Research Notes to Dig Into)

Recorded from [`proofs/external_methods_shootout_receipt.json`](proofs/external_methods_shootout_receipt.json) (`sha256=cc7aae80ba5834e5`) and adversarial audits of `Latent-PG`, `Plato's Imprint`, `neural-pairing`, `FP-Solve`, and `@latakian_` (`I2M` pre-loop audio injection):

### 5.1 Global Polar-Geodesic Deformation $T(\gamma) = Q P^\gamma$ (Note for Future Deep-Dive)
- **What it is:** Instead of choosing between pure orthogonal Procrustes ($\gamma = 0$, $\kappa = 1$, cannot fix anisotropic spectral stretch) and unconstrained Ridge ($\gamma = 1$, ill-conditioned $\kappa > 2{,}000$, collapses unseen null directions), fit a null-space-preserving regularized linear map $A = (X^\top X + \lambda I)^{-1}(X^\top Y + \lambda Q_{\text{prior}})$ and take its polar decomposition $A = Q P$ ($Q \in O(K)$, $P \in \operatorname{SPD}(K)$), then walk along the SPD geodesic:
  $$T(\gamma) = Q P^\gamma, \qquad T(\gamma)^{-1} = P^{-\gamma} Q^\top, \qquad \gamma \in [0.5, 0.75]$$
- **Why keep it on the radar (and what to skip):**
  - **Keep Global ($M = 1$) $T(\gamma)$:** On unseen OOD `Flowers-102` species (`DINOv3-Large`, `ConvNeXt`, `SigLIP-2` → `DINOv3-Small`), moving from $\gamma = 0 \to \gamma \in [0.5, 0.75]$ lifted OOD retrieval by **`+3.2` to `+7.5 pp`** while holding $\kappa(T) \in [1.9, 3.5]$ and preserving exact closed-form invertibility.
  - **Skip Multi-Chart Local Atlases ($M > 1$) for general semantic spaces:** Partitioning into $M = 4, 8, 16$ local charts hurt or tied $M = 1$ on unseen OOD species and text LODO because chart routing misroutes out-of-distribution inputs.
- **Open items to investigate later:** Compare $T(\gamma)$ vs whitened Procrustes ($\alpha = 0.5$) on cross-family LLM multi-layer bands, cross-modal audio (`Whisper`/`Parakeet` → LLM), and image-gen (`DiT`/`UNet` → VLM) bridges; check exact closed-form round-trip drift $\|T(\gamma)^{-1} T(\gamma) x - x\|$.

### 5.2 Extending `iron`'s Onboarding Profile (`zsd_profile.json` → Unified Geometric Fingerprint)
Extend `iron`'s one-time model-onboarding probe (Section 4.1) to auto-detect four geometric properties alongside ZSD heads and `||h_res||_2`:
1. **BOS & Position-0 Attention-Sink Fingerprint:** Check tokenizer `has_auto_bos`, plus measure position-0 Participation Ratio (`PR`), anisotropy, and cosine to a reference anchor under `[no_bos, eot_bos, nl_bos ("\n")]`. On BOS-less models (`Qwen3`, `Qwen3.5`), auto-flag `sink_prefix = "\n"` whenever `no_bos` collapses `PR ≈ 1.0` (`anisotropy > 100`), preventing position-0 sink collision during extraction, probing, and cross-model transfer.
2. **Active Depth Band (`lo%..hi%`) & Loop-Boundary Discovery:** Profile layer-wise self-swap accuracy and CKA across depth to locate the semantic middle band (`~15%–80%` on standard transformers; pre-loop boundary like `L5` on looped architectures such as `Inkling-2-Mini`).
3. **Multi-Slot Pre-Middle Injection Width (`K = 4–8`):** When bridging non-text modalities (`Whisper` / `Parakeet` / `DINOv3` → frozen LLM), test `K = 4–8` placeholder token slots before the middle/loop stack rather than single-token injection.
4. **Canonical Hub vs Pairwise Bridges (Pending Red-Team Verification):** Prefer Generalized Orthogonal Procrustes Analysis (GPA) to a single denoised canonical hub $Z^*$ ($O(N)$ maps, no single-bridge bottleneck) over arbitrary transitive chains $A \to B \to C$ once verified under strict disjoint-anchor and multi-hop stress tests.

### 5.3 Where $D^\star$, Triangle Closure Residual, and Portable Embedding Hubs Fit (`Pathway 1` / `iron`)
- **Pathway placement:** These belong strictly in **Pathway 1 (Geometric Bridge & Embedding Portability Layer)** — **never** inside Plane-1 exact `.hcube` key-value lookups (`tid_u32` cartridges are already lossless and model-agnostic without Procrustes).
- **Economic & architectural rule for `iron`:** Raw text embeddings are a `< 1¢ / 1M` token commodity, while long-context agentic prefill burns compute-bound FLOPs and bloats memory-bandwidth-bound KV decode. Therefore:
  1. **Never hard-bind `iron` to one embedding vendor.** Store one lightweight Procrustes / Polar-Geodesic map $R_k: E_k \leftrightarrow Z^*$ ($O(N)$ maps to one canonical hub) so user memory/document vector stores migrate across OpenAI, Gemini, `EmbeddingGemma`, or local BGE/Nomic checkpoints with `97%–99.7%` retrieval retention and zero full-vault re-embedding.
  2. **Intrinsic Alignment Dimension ($D^\star \approx 63\text{–}134$):** During Pathway 1 calibration, sweep PCA rank $r$ on a validation split to find the model pair's intrinsic alignment dimension $D^\star$ (truncating high-frequency encoder-specific tail noise improves cross-family retrieval and cuts bridge matrix storage by `4×–12×`).
  3. **Triangle Closure Residual (Automated CI Health Gate):** Whenever `iron` onboards a new encoder $C$ into a hub alongside existing encoders $A, B$, compute the cycle consistency error:
     $$\varepsilon_{\triangle}(A, B, C) = \frac{\| R_{AB} R_{BC} R_{CA} - I_r \|_F}{\sqrt{r}}$$
     A low $\varepsilon_{\triangle}$ certifies geometric consistency with the hub; a spike immediately catches tokenization bugs, BOS/sink collisions, or modality mismatch before deployment.

### 5.4 `.hcube` Cartridge Economics & Practical Creation Playbook
Pre-compiling persistent context into **`116 KB` `.hcube` cartridges on CPU (`2.82M tok/s`)** eliminates both long-context prefill FLOPs and KV-cache decode bloat while keeping **`0.000000` dormant KL** on unrelated queries.

**What belongs where — Cartridge Design Decision Matrix:**

| Use Case | Plane 1 Exact `.hcube` ZSD (`tid_u32`, `10 B/slot`) | Plane 2 Semantic Front-Door (`BM25+Char4` / `Laya` / Portable Hub) | Why / Gotcha to Avoid |
|---|---|---|---|
| **Codebases** *(proven `100%` EM on 41 `.py` files)* | AST symbol table `(file::symbol → exact signature, constants, return types, body)` | Fuzzy query → candidate `file::symbol` IDs | Compile via `tree-sitter` + `CellLogMonoid`; incremental `< 5 ms` updates on `git diff`. |
| **Tool Calls & API Contracts** | Exact schemas `(tool::arg_spec, endpoint, auth_scope, error_code → verbatim JSON/flags)` | Fast intent/tool classifier (`Laya` / `EmbeddingGemma`) selects tool ID | Cuts system-prompt tool-schema bloat (`5K–30K` tokens → `0` prefill tokens) with zero hallucinated flag names. |
| **Language Rulesets & Org Policies** | Structured invariants `(lang::version::rule_id → exact syntax, migration diff, banned pattern)` | Retrieve relevant `rule_id`s from current file imports/AST + user task | Prevents API/version drift (e.g., Rust/Zig/Swift breaking changes); remember `.hcube` injects exact recall, while the base LLM supplies multi-step reasoning. |
| **Documents & User Memories** | Structured facts, preferences, entities, state ledgers with `REVERT`/`DELTA` history (`user::pref`, `doc::id::key_facts`) | Vendor-portable embedding hub + BM25 over doc chunks/summaries | **Anti-pattern:** Never hash raw unindexed prose into Plane-1 keys (`Q_proj → FNV1a` gets `0.0%` OOD). Use Plane 2 for paraphrase lookup → trigger Plane 1 for exact values/summaries. |

**5-Step Playbook for Compiling an Effective `.hcube` Cartridge:**
1. **Normalize into Typed `(domain, scope, key) → canonical_value` Records:** Keep keys deterministic and hierarchical (`code::module::fn`, `tool::stripe::create_charge`, `rule::rust_2024::async_trait`, `mem::entity::attr`). Use `CellLogMonoid` for mutable/versioned records so `UPDATE`, `DELTA`, and `REVERT` compose associatively without recomputing from scratch.
2. **Keep Values Crisp + Always Append `EOS`:** Store exact target spans (signatures, JSON schemas, canonical summaries, exact constants) with `tok.eos_token_id` at terminal slot `step = L` (stopping on `EOS` or `"\n"`). Prefer `tid_u32` storage (`10 B/slot`) so the `.hcube` binary is **100% model-agnostic on disk** until mounted onto a recipient's `zsd_profile.json`.
3. **Compile the Companion Plane-2 Router Index:** Build the lightweight CPU `BM25 + Char-4gram` + optional portable-hub embedding table mapping fuzzy natural-language queries to the cartridge's exact `(scope, key)` handles.
4. **Enforce the `PresenceIdx` Hard Gate + Dormant Audit:** Verify `0.000000` KL divergence on `S3b_v2` off-task prompts and `0%` decoy leakage on `S7b_v2` negation/hypothetical traps before shipping the cartridge.
5. **Version & Stack Orthogonally:** Assign distinct `16-bit` namespace tags so `iron.merge([RepoCode, LangRules, ToolSchemas, UserMem])` stacks multiple cartridges in $O(1)$ with zero collision and `< 1 µs` unmount.

### 5.5 Research Track to Expand On: Pre-Loop `K = 4–8` Multi-Slot Multimodal Bus (`@latakian_`)
- **Core observation to expand:** On frozen looped transformer `Inkling-2-Mini`, patching **`K = 4–8` placeholder token slots at `L5` right before the recurrent middle loop** recovered `91%` of oracle text logit margin from frozen audio encoders (`AST`, purely self-supervised `WavLM`, `Whisper`) via a single closed-form linear map—whereas **`K = 1` failed (`+0.08`)** and **post-loop injection failed (`0.00`)**.
- **Why this matters for `butter` & `iron`:**
  - Single-token injection forces an entire acoustic/visual frame through an information bottleneck that cannot hold multi-attribute structure (temporal order, pitch, speaker, content simultaneously).
  - Expanding our audio (`Whisper-large-v3-turbo`, `Parakeet-v3` FastConformer → `Qwen3.5` / `Inkling-2-Mini`) and vision (`DINOv3` / `SigLIP-2` → LLM) bridges from `K = 1` to **`K = 4–8` pre-middle / pre-loop slots** combined with **Global Polar-Geodesic $T(\gamma)$** and **`nl_bos` sink protection** is a prime low-cost pathway for zero-backprop multimodal ingestion in `butter`!
  - Open experiment questions: (a) optimal `K` as a function of clip duration / image patch complexity (`K ∈ {1, 2, 4, 8, 16}`), (b) whether non-looped hybrids (`Qwen3.5` GDN / `Gemma 4` SWA) show the same `K = 4–8` phase transition at depth `~20%` as looped `Inkling-2-Mini` at `L5`, and (c) whether our **R-GDN-4D / looped ONN** middle stack acts as an even cleaner multimodal refinement bus!



