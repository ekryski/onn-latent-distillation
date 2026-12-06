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
| Pathway 4 Dormant off-task decode | `+0.2 ms/tok` | **`0.000 ms/tok`** | `evicted_len == 0` branch guard before dispatch |
