# 18 — 4D ONN Application Domains & Software Cyber-Defense Anomaly Detection Study Spec

> **Status:** Application taxonomy + **DESIGNED — NOT YET RUN** experimental specification for software-only cyber event-log anomaly detection.
> **Companion Hardware Spec:** [`17-analog-4d-onn-hardware-prototype.md`](17-analog-4d-onn-hardware-prototype.md) (4D `SU(2)` mixed-signal circuit design & zero-ADC/sparse-ADC readout architectures).

---

## Part I — 4D ONN Application Domains (Hardware & Software Physics-Fit Taxonomy)

We do not yet know how competitive pure ONNs will become for general knowledge or open-ended text generation, where discrete vocabularies (`150K+` tokens) and exact lookup heavily favor digital transformers + `.hcube` ZSD cartridges. However, **4D (`SU(2)`) non-Abelian oscillators have clear structural advantages in domains with continuous-time dynamics, harmonic periodicity, and non-commutative state ordering.**

### 1. Always-On Speech Front-Ends: VAD, Wake-Word / KWS, Endpointing & Denoising *(Hardware Tier 1 — Highest Immediate ROI)*
- **Why physics fits:** Microphone audio is already continuous-time analog. Routing a MEMS mic through an 8-channel analog cochlear bandpass filterbank into `4–8` coupled 4D ONN cells $\to$ **1-bit Schmitt comparator (`TLV3201`)** enables an always-on, **zero-ADC** wake/VAD/endpointing front-end (`< 100 µW` in CMOS) that keeps the host CPU/GPU asleep until speech arrives.
- **Why 4D ONN beats energy VAD & 2D oscillators:** Speech requires both **harmonic pitch/formant resonance** and **order-sensitive phoneme transitions** (`/k/-/æ/-/t/` vs `/t/-/æ/-/k/` — non-Abelian `SU(2)` state evolution). Backed by [`proofs/real_speech_wer_and_crossmodal_receipt.json`](proofs/real_speech_wer_and_crossmodal_receipt.json) (raw-mel streaming oscillators `72.8%` vs `36.7%` GDN with `19K` params; live `whisper-tiny` L2 `R-GDN-4D` `13.41%` WER vs `98.37%` knockout).

### 2. Defensive Sensing: Rapid Counter-UAS (Drone) & Incoming Munition Detection *(Hardware Tier 1/2 — Hybrid Event + 4D ONN)*
Standard `30–120 fps` frame cameras blur and miss fast targets (a `300 m/s` projectile travels `10 m` between two `30 fps` frames). Defensive sensing therefore turns to asynchronous microsecond sensors: **event cameras (DVS)**, **micro-Doppler radar**, and **acoustic arrays**. Researchers frequently consider **Spiking Neural Networks (SNNs)** here — comparing SNNs directly against 4D ONNs clarifies where each wins:

| Property | Standard LIF SNN | 4D (`SU(2)`) ONN (`R-GDN-4D` / Analog 4D Cell) |
|---|---|---|
| **Single-unit dynamics** | **1D real exponential decay** ($\dot{v} = -\lambda v + I$) — **no intrinsic frequency resonance or phase state** unless wiring brittle multi-neuron delay lines | **Native nonlinear phase-locked oscillator** — intrinsically resonates with periodic harmonics and locks phase |
| **Drone blade-pass / micro-Doppler lock** | Requires dense temporal filters / delay banks to detect `100–600 Hz` acoustic & `1–5 kHz` DVS blade flicker | **Directly phase-locks** to periodic rotor harmonics & micro-Doppler sidebands while rejecting non-periodic clutter (birds, rain, wind, foliage) |
| **Dual-polarization radar IQ** | Must convert complex I/Q into spike trains (loses phase resolution) | Dual-pol radar baseband `(I_H, Q_H, I_V, Q_V)` $\in \mathbb{C}^2 \cong \mathbb{H} \cong \mathbb{R}^4$ is a **native 4D quaternion input with zero FFT** |
| **3D attitude / ballistic spin tracking** | No native rotational group structure | Evolves directly in **$SU(2)$** (universal double cover of $SO(3)$, zero gimbal lock) |
| **Training & dormancy** | Non-differentiable spikes require noisy surrogate gradients; dead-neuron / spike-storm fragility | Smooth supercritical dynamics inside core (clean gradients / `AsymEP`) + outer digital **`Lemma A.1` switch** for micro-watt dormancy & `< 1 ms` Tier-1 comparator alert |
| **Mega-pixel spatial filtering** | **SNN / Event-FPGA wins** on `1M`-pixel sparse spatial grids | Cannot wire `1M` analog oscillators pixel-by-pixel; requires temperature-drift calibration (`-40°C` to `+85°C`) |

- **Recommended Defensive Architecture (Hybrid Event Front-End + 4D ONN Core):**
  1. **Stage 1 (Spatial Event Filter — SNN or Digital Event FPGA):** Reduces `1M` DVS pixels to `4–16` sparse moving candidate tracklets in `< 100 µs`.
  2. **Stage 2 (4D ONN Micro-Signature & Trajectory Core):** Fuses DVS ROI flicker + raw acoustic array + dual-pol radar IQ in coupled 4D $SU(2)$ cells to classify drone/munition signatures vs birds/clutter and fire a `< 1 ms` hardware alert.

### 3. Continuous Physical Sensor Telemetry: IMU / Robotics, Industrial Vibration & Biomedical (ECG/EEG) *(Hardware Tier 1)*
- Quadcopter/robot IMU stabilization tracks literal 3D rigid-body $SO(3)/SU(2)$ rotations; motor bearing fault detection and ECG/EEG arrhythmia detection are native low-channel continuous-time oscillatory signals that fit cleanly on a `4`-cell `ONN-4D-4` board with zero-ADC or low-rate frame readout.

### 4. Event-Camera Video Motion & Latent Diffusion Denoising *(Hardware Tier 2 — CMOS ASIC / Silicon Photonics)*
- **Event-camera (DVS) optical flow & 3D gesture tracking:** Avoid static RGB image recognition (`224×224` static pixel DACs are I/O-bound); asynchronous spatiotemporal event streams match coupled 4D rotors well once scaled to `64–512` CMOS cells.
- **Diffusion / flow-matching image generation:** Backed by [`proofs/vision_and_imagegen_universality_receipt.json`](proofs/vision_and_imagegen_universality_receipt.json) (`tiny-sd` UNet midblock `R-GDN-4D` `cos = 0.808`, `+2.22 dB`). Diffusion is fundamentally a continuous-time SDE/ODE where analog thermal noise provides free stochastic sampling — strictly a **Spin #2+ custom CMOS crossbar or dual-polarization silicon photonics** target (not discrete PCBs).

### 5. Software-Only Cyber Defense: Streaming Event-Log Anomaly Detection *(Software Tier 1 — Immediate, Zero Hardware Required!)*
- Runs pure digital **`R-GDN-4D` (`SU(2)`) + Hard-Snapped `Lemma A.1` Gating** in Rust/Python/GPU at `100K+` events/sec with `O(1)` per-entity memory (`4–16 KB` per host/PID/user), paired optionally with a `128-bit` `.hcube` exact policy/IOC state plane. Full study spec below.

---

## Part II — Software Cyber-Defense Event-Log Anomaly Detection Study Spec

> **Purpose:** Rigorously test whether pure-software **`R-GDN-4D` (`SU(2)` non-Abelian rotors + hard-snapped `Lemma A.1` write gating)**—and its **Dual-Plane pairing with `128-bit` `.hcube` (`CellLogMonoid`)**—beats standard `GRU`, windowed `Transformer`, `1D GDN`, and Abelian `2D` oscillator baselines on real and synthetic cybersecurity event telemetry at **production-grade ultra-low false positive rates (`FPR ≤ 0.1%`)**.

### 1. Why Cyber Event Logs Match 4D ONNs Structurally

1. **Non-Commutative Multi-Stage Kill Chains ($NC^1$ State Machines):**
   - Security logs (`auditd`/eBPF syscalls, macOS EndpointSecurity, Windows ETW, IAM/OAuth trails, Zeek/NetFlow) are **strictly order-sensitive**: `curl → chmod +x → exec → read(/etc/shadow) → dns_query` is an intrusion, whereas the same bag of events in a different order or parent context can be routine developer tooling.
   - Standard 1D decay SSMs (Mamba/GDN) and 2D Abelian oscillators ($SO(2)$) lose non-commutative state across long gaps; **`R-GDN-4D` (`SU(2)`) is $NC^1$-complete**, tracking multi-stage MITRE ATT&CK kill chains across thousands of intervening benign log lines in constant memory.
2. **Slow Jittered C2 Beaconing & Low-and-Slow Exfiltration:**
   - Periodic malware callbacks (e.g., HTTPS/DNS beacons every `60–900 s` with `10–25%` timing jitter) vanish outside a fixed Transformer context window and decay away in 1D exponential RNNs/GDN.
   - **Oscillatory phase dynamics + hard-snapped `Lemma A.1` write gates** lock onto weak quasi-periodic rhythms over hours while ignoring 99.5%+ benign log noise ($L_{\text{hold}} = \infty$ when the gate closes).
3. **`O(1)` Per-Entity State at Line Rate (Local-First Ready):**
   - A compact `R-GDN-4D` model (`d = 64–256`, `< 1 MB` weights) maintains a fixed `4–16 KB` state vector per entity `(host_id | user_id | pid | src_ip)` — enabling 100% local, privacy-preserving telemetry monitoring (e.g., for Waffuru's **Sentinel**) with zero KV-cache blowup.
4. **Dual-Plane Fusion (`R-GDN-4D` Behavioral Plane + `.hcube` Exact Policy/IOC Plane):**
   - **`R-GDN-4D`** computes a continuous self-supervised behavioral anomaly score (next-event negative log-likelihood + $SU(2)$ trajectory divergence residual) to catch **unknown zero-day sequences & C2 beacons**.
   - **`128-bit` `.hcube` (`CellLogMonoid` + `QuarantinePlane`)** tracks **exact deterministic security state**: active IAM permissions, revoked SSH/OAuth tokens (`REVERT`), file hashes, approved maintenance windows, and CVE/IOC feeds — eliminating false positives when validating alerts against exact entitlements and quarantining benign documentation/command-line string traps.

---

### 2. Model Arms (Strict Parameter-Matched Shootout, 3 Seeds Each)

All neural arms share identical event tokenization/embedding (`event_type + actor_role + resource_class + log_dt_bucket + flags`), identical hidden budget (`~150K–250K` parameters), identical self-supervised training objective (causal next-event prediction + masked inter-arrival time prediction on **benign-only** training windows), and identical anomaly scoring head (causal surprisal + residual norm spike):

| Arm | Core Sequence Dynamics | What It Isolates |
|---|---|---|
| **`C0_gru`** | Standard `GRU` (`O(1)` recurrent baseline) | Classic neural log-anomaly baseline (`DeepLog`-style). |
| **`C1_transformer_w256`** | Causal `Transformer` (`W = 256` sliding window) | Strong short-range attention baseline; tests failure past `W = 256` on slow C2 beacons & long-gap kill chains. |
| **`C2_gdn_1d`** | Standard `1D GDN` (real scalar decay $\alpha_t \in (0, 1)$) | Mirrors LIF SNN 1D exponential decay; isolates value of *oscillations* and *non-Abelian rotation*. |
| **`C3_osc_2d`** | `D-LinOSS` + `R-GDN-2D` (Abelian $SO(2)$ phase rotors) | Isolates **oscillatory periodicity** (C2 beacons) *without* non-Abelian `SU(2)` ordering. |
| **`C4_rgdn4d_hard`** | **`R-GDN-4D` (`SU(2)` unit-quaternion rotors) + Hard-Snapped `Lemma A.1` Write Gate (`f32` control, Crouzeix $w \le 0.95$)** | Full software 4D ONN hypothesis: tests **non-Abelian kill-chain tracking** + **C2 periodicity** + **infinite noise-hold ($L_{\text{hold}} = \infty$)**. |
| **`C5_dual_plane_hcube`** | **`C4_rgdn4d_hard` + `128-bit` `.hcube` (`CellLogMonoid` + `QuarantinePlane`)** | Full Dual-Plane cyber stack: cross-checks behavioral alerts against exact IAM/revocation/IOC state and quarantines benign trap strings. |

---

### 3. Four Benchmark Suites (Diagnostic + Real Public Telemetry)

#### Suite `Cyber-S1` — Non-Abelian Kill-Chain Ordering Under Long Benign Distractor Gaps (Diagnostic)
- **Setup:** `500` synthetic host streams (`10,000` events/host) drawn from realistic syscall/IAM vocabularies (`64` event types).
- **Attack vs Benign Contrast:** Malicious hosts execute 4-to-6-step non-commutative kill chains (e.g., `fetch → chmod → exec → cred_read → outbound_exfil`) separated by variable benign distractor gaps $L \in \{16, 128, 1024, 8192\}$ events. Hard-negative benign hosts execute the **exact same multiset of event types in benign orders** (preventing bag-of-events shortcuts!).
- **Hypothesis:** `C0`/`C1`/`C2`/`C3` collapse as gap $L$ crosses `256–1024` or confuse benign permutations with attacks; **`C4_rgdn4d_hard` maintains high PR-AUC and Recall@0.1% FPR across `L = 16 → 8192`**.

#### Suite `Cyber-S2` — Low-and-Slow Jittered C2 Beaconing & Covert Timing Channels (Diagnostic)
- **Setup:** Continuous-timestamp streams (`100,000` events/host) with `99.5%–99.9%` realistic bursty benign traffic (Poisson/Hawkes process) + embedded covert C2 beacons at periods $P \in \{60\text{ s}, 300\text{ s}, 900\text{ s}\}$ with timing jitter $j \in \{0\%, 10\%, 25\%\}$.
- **Hypothesis:** Fixed-window `C1` (`W=256`) never sees two consecutive beacons inside one window; `C2_gdn_1d` decays the prior beacon before the next arrives; **`C3_osc_2d` and `C4_rgdn4d_hard` detect jittered beacons reliably via phase lock + hard-gated noise rejection**.

#### Suite `Cyber-S3` — Real Public Security Telemetry (Zero-Leakage Chronological Splits)
Evaluate all arms on real public datasets using **strictly chronological train / validation / blind-test splits** (never random shuffling across time!):
1. **LogHub System Logs (`BGL`, `Thunderbird`, `HDFS`):** Standard structured/unstructured log anomaly benchmarks (template-tokenized + continuous $\Delta t$ features).
2. **LANL Unified Host & Network Dataset (`auth.txt` / red-team lateral movement):** Multi-day enterprise authentication streams where real red-team credential-hopping and lateral movement occur sparsely amidst millions of benign logins — ideal real-world test of `O(1)` per-user/per-host `SU(2)` state!
3. **DARPA OpTC / Transparent Computing (optional Phase 2 scale-up):** Real host `auditd`/ETW provenance streams for APT kill-chain detection.

#### Suite `Cyber-S4` — Exact Policy-State, Revoked-Token & Log-Injection Traps (`Dual-Plane` Test)
- **Setup:** Streams containing dynamic IAM role grants, `REVERT` token revocations, expired maintenance windows, AND **adversarial/benign log-injection traps** (e.g., a developer printing `"SET admin=true"` inside a test log or a code block, or running a legitimate command during an authorized window vs an unauthorized window).
- **Hypothesis:** Pure neural arms (`C0–C4`) either miss subtle single-token revocations across `50K` lines or trigger false alarms on benign code/doc strings; **`C5_dual_plane_hcube` eliminates revocation misses and trap false positives with `0.0%` policy-state drift**.

---

### 4. Mandatory Metrics, Anti-Gaming Guardrails & Falsification Criteria

SOC and local endpoint security tools fail if false positive rates exceed `0.1%`. Every receipt MUST report:
1. **Ultra-Low-FPR Operating Points (Primary Metrics):**
   - **PR-AUC (AUPRC)** and **ROC-AUC** (never accuracy on imbalanced data!).
   - **Recall @ `FPR = 0.01%`**, **Recall @ `FPR = 0.1%`**, and **Recall @ `FPR = 1.0%`** (thresholds calibrated strictly on the chronological validation split, NEVER tuned on test!).
   - **Mean Events-to-Detection (Latency)** on multi-stage attacks and C2 beacons.
2. **Systems Efficiency Metrics (Local-First Viability):**
   - **Throughput (`events / sec`)** on 1 CPU core (and Metal/CUDA) at batch size 1 (live streaming) and batch size 64.
   - **Per-entity memory footprint (`KB / host` or `KB / PID`)** across `1M` ingested events (verifying strict $O(1)$ scaling vs Transformer KV growth).
3. **Statistical Rigor & Fault Controls:**
   - **3 seeds**, bootstrap 95% CIs, and **paired permutation $p$-values** (`C4` vs `C2`/`C3`/`C0`/`C1`).
   - **Zero-leakage time-split check** + **entity-disjoint check** (test attacks on unseen hosts/users).
   - **Permuted-order null control** on `Cyber-S1` (verifies `C4` actually uses sequential order, not token frequency!) and **hard-gate lesion control** (verifies `Lemma A.1` deadband genuinely contributes at `L >= 1024`).

#### Hard Falsification Criteria (Decision Tree)

| Observed Experimental Outcome | Engineering Decision |
|---|---|
| **`C4_rgdn4d_hard` beats `C2_gdn_1d`, `C0_gru`, and `C1_transformer_w256` by `≥ +15 pp` Recall@0.1% FPR on `Cyber-S1` (`L ≥ 1024`) AND `Cyber-S2` beacons, and matches/beats them on `Cyber-S3` at `< 16 KB/entity`** | **GREENLIGHT RUST ENGINE:** Port `R-GDN-4D` + `Lemma A.1` hard gate into Rust (`hcube-core` / Sentinel behavioral engine) and pair with `128-bit` `.hcube` policy/IOC store. |
| **`C3_osc_2d` ties `C4_rgdn4d_hard` on `Cyber-S2` AND `Cyber-S3` (no non-Abelian lift on real logs)** | **SIMPLIFY TO `2D`:** Real logs may be dominated by periodicity/rate rather than deep non-Abelian permutations — ship lighter `R-GDN-2D` / `D-LinOSS` (`2×` fewer FLOPs) instead of 4D quaternions. |
| **`C2_gdn_1d` or `C0_gru` ties `C4_rgdn4d_hard` across `Cyber-S1..S3` at `0.1% FPR`** | **REJECT ONN FOR LOGS:** Do not add oscillator complexity to Sentinel; focus on `.hcube` exact policy/IOC state + lightweight standard classifiers. |
| **`C5_dual_plane_hcube` cuts false positives by `≥ 50%` on `Cyber-S4` with `< 0.1 ms` overhead** | **SHIP DUAL-PLANE SENTINEL:** Standardize on neural streaming anomaly scorer + deterministic `128-bit` `.hcube` IAM/IOC verifier. |

---

### 5. Execution Roadmap (When Ready to Run)
- **Phase 1 (~20 min, pure local CPU/MPS):** Implement `eval/generate_cyber_suites.py` (`Cyber-S1`, `Cyber-S2`, `Cyber-S4` SHA-256-locked generators) and run the 3-seed `C0–C5` shootout (`src/onn_geometry/exp_cyber_rgdn4d_anomaly.py`) $\to$ `proofs/cyber_rgdn4d_anomaly_receipt.json`.
- **Phase 2 (~30–60 min):** Run `Cyber-S3` on real public LogHub (`BGL`/`HDFS`) and `LANL` chronological splits, measuring `Recall@0.1% FPR`, `events/sec`, and `KB/entity`.
- **Phase 3 (If Greenlit):** Port the winning streaming kernel (`R-GDN-4D` or `R-GDN-2D` + `128-bit` `.hcube` verifier) into Rust for local-first macOS/Linux endpoint log monitoring.
