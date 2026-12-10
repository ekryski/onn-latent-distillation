# 17 — 4D Non-Abelian (`SU(2)`) ONN Hardware Prototype, Readout Architecture & Initial Applications

> **Context:** Follow-up to [`07-analog-oscillator-hardware-prototype.md`](07-analog-oscillator-hardware-prototype.md) (which specified a 2D Abelian Stuart-Landau PCB) and [`05-non-abelian-oscillators-and-rotational-gdn.md`](05-non-abelian-oscillators-and-rotational-gdn.md). This spec incorporates every empirical constraint uncovered across our speech, vision, diffusion, `AsymEP`, hard-gating, and `.hcube` experiments to define a realistic **mixed-signal 4D quaternionic ONN hardware prototype**, its **readout architectures (zero-ADC vs sparse-ADC vs analog-to-analog)**, and the **highest-ROI initial hardware applications**.

---

## 1. What Changed Since Doc 07: Five Empirical Hardware Laws

Building a 4D ONN today looks materially different from the 2D `ONN-4` spec in Doc 07 because five experimental findings narrowed exactly what belongs in analog silicon versus digital logic:

1. **Digital Exact Memory & Hard Gating; Analog 4D Dynamics Only.**
   - Exact key-value state (`128-bit` `.hcube` XOR-popcount, `CellLogMonoid` `REVERT`/`DELTA`) and `Lemma A.1` dormant deadband gates MUST remain **digital (SRAM / MCU / FPGA)**. Analog thermal/offset drift destroys exact hash addressing and causes closed-gate leakage, whereas a physical CMOS switch driven by a digital gate achieves exact `0.0` drift and infinite hold horizon ($L_{\text{hold}} = \infty$).
2. **Unnormalized 4D State with Strictly Isotropic Radial Saturation ($r^2 = w^2 + x^2 + y^2 + z^2$).**
   - Hard unit-sphere normalization ($\|\mathbf{z}\| = 1$, phase-only) degraded precision by `104×–257×`. Conversely, clipping each axis $(w, x, y, z)$ with four separate diode limiters breaks $SU(2)$ rotational symmetry and traps states on hypercube corners.
   - **Hardware law:** Keep radial amplitude $r_i = \|\mathbf{z}_i\|_2$ continuous and unnormalized, and compute **one shared scalar energy** $V_{r^2} \propto w_i^2 + x_i^2 + y_i^2 + z_i^2$ that damps all four integrator channels by the **exact same gain factor** $-\gamma_i r_i^2$.
3. **Voltage-Controlled Dynamic Rotation $(\omega_1(t), \omega_2(t), \omega_3(t))$ Beats Static Fixed-$\omega$ Loops.**
   - Our strongest real-world ONN results (`whisper-tiny` L2 `13.41%` WER vs `98.37%` knockout, `CIFAR-10` `96.7%`, `tiny-sd` UNet midblock `+2.22 dB`, and $S_5$ non-Abelian tracking) came from **input-selective `SU(2)` rotors (`R-GDN-4D`)**, not fixed-frequency clocks. Using quad VCAs/OTAs for the 3 intrinsic rotation axes allows the incoming signal to modulate $(\omega_1(t), \omega_2(t), \omega_3(t))$ in real time.
4. **Mandatory DC Symmetry-Breaking Bias $\mathbf{b}_i$ + Digitally Normalized `AsymEP` Nudges.**
   - Certified in [`proofs/whisper_p2_p3_full_fix_receipt.json`](proofs/whisper_p2_p3_full_fix_receipt.json):
     - A zero-bias odd cubic oscillator satisfies $\mathbf{z}^*(-\mathbf{u}) = -\mathbf{z}^*(\mathbf{u})$ and cannot approximate even harmonics of GELU/SwiGLU. Every 4D cell requires a programmable DC bias current $\mathbf{b}_i$ placing it on the asymmetric saturation knee.
     - Raw MSE state gradients ($g \sim 10^{-6}$) vanish below physical DAC/ADC noise floors (`~100 µV` on 16-bit ±5 V). During hardware-in-the-loop `AsymEP`, the digital host MUST normalize $\mathbf{g}_{\text{unit}} = \mathbf{g} / \|\mathbf{g}\|_{\text{rms}}$, inject a fixed high-SNR physical nudge $\pm \beta_{\text{eff}} \mathbf{g}_{\text{unit}}$ (`50–150 mV`), and rescale $\hat{\lambda} = \|\mathbf{g}\|_{\text{rms}}(\mathbf{z}^+ - \mathbf{z}^-)/(2 \beta_{\text{eff}})$ digitally.
5. **Block-Modular / Low-Rank Inter-Cell Coupling Under Complete Crouzeix Stability.**
   - Full dense $4N \times 4N$ MDAC crossbars scale as $O(16 N^2)$ in PCB area and suffer non-normal transient overshoot. Structuring coupling as $W = \Lambda_{4\times 4\text{ blocks}} + U V^\top$ (rank $r = 4$ shared analog bus) cuts discrete component count by `2×–8×` and keeps the Complete Crouzeix numerical radius cap $w(W) \le 0.85 |\lambda|$ easy to enforce.

---

## 2. Exact 4D Oscillator Equations Mapped to Analog Hardware

Each 4D quaternionic cell $i$ maintains 4 real voltages $\mathbf{z}_i = (w_i, x_i, y_i, z_i)^\top \in \mathbb{R}^4$ (`[-2.5 V, +2.5 V]`):

$$
\dot{\mathbf{z}}_i = \lambda_i \mathbf{z}_i - \gamma_i \bigl(w_i^2 + x_i^2 + y_i^2 + z_i^2\bigr)\,\mathbf{z}_i + \Omega\bigl(\omega_{i,1}(t), \omega_{i,2}(t), \omega_{i,3}(t)\bigr)\,\mathbf{z}_i + \sum_{j=1}^N W_{ij}\mathbf{z}_j + \mathbf{b}_i + \mathbf{u}_i(t)
$$

where left-Hamilton multiplication by pure-imaginary quaternion $\omega_1 i + \omega_2 j + \omega_3 k$ is the $4 \times 4$ skew-symmetric matrix:

$$
\Omega(\omega_1, \omega_2, \omega_3) =
\begin{pmatrix}
0 & -\omega_1 & -\omega_2 & -\omega_3 \\
\omega_1 & 0 & -\omega_3 & \omega_2 \\
\omega_2 & \omega_3 & 0 & -\omega_1 \\
\omega_3 & -\omega_2 & \omega_1 & 0
\end{pmatrix}
$$

**Why $\Omega$ is remarkably clean in hardware:** Although it has 12 non-zero off-diagonal entries, it has **only 3 independent scalar control voltages** $(\omega_1, \omega_2, \omega_3)$. Each axis $\omega_k$ drives 4 matched current paths (2 positive, 2 inverted) — a **1-to-1 match for a single quad VCA IC (`SSI2164` / `V2164`)** whose 4 internal gain cells share one common control voltage pin!

| Mathematical Block | Physical Analog Circuit | Practical SMT Component (Pick-and-Place Ready) |
|---|---|---|
| State $\mathbf{z}_i = (w, x, y, z)$ | 4 integrator output voltages (`±2.5 V`) | **1× `OPA4376`** quad precision rail-to-rail op-amp + `0.1%` resistors + `1%` C0G/NP0 caps (`f0 ≈ 50–100 kHz`) |
| Dynamic `SU(2)` Rotor $\Omega(\omega_1, \omega_2, \omega_3)$ | 3 shared-control quad VCAs + inverted rails (`-w,-x,-y,-z`) | **3× `SSI2164` / `V2164`** (quad VCA, SOIC-16) + **1× `OPA4376`** (unity-gain inverters for `-w,-x,-y,-z`) |
| Isotropic Radial Clamp $-\gamma r^2 \mathbf{z}_i$ | 4-channel RMS/sum-of-squares detector driving 1 shared quad VCA | **1× `LTC1968` / 4-diode piecewise-$r^2$ summer** (or `AD633` exact squarers) $\to$ **1× `SSI2164`** damping all 4 channels identically |
| Hopf Damping $\lambda_i$ | Matched local resistive feedback on all 4 integrators | **1× `AD5204` / `MCP4451`** (quad SPI digital potentiometer) |
| Hard-Snapped Gate (`Lemma A.1`) | CMOS analog switches disconnecting drive & rotor currents when `active = 0` | **2× `ADG1412`** (quad low-$R_{\text{on}}$ CMOS switches, TSSOP-16) |
| Input $\mathbf{u}_i$, Bias $\mathbf{b}_i$, & Normalized Nudge | Virtual-ground current summing into the 4 op-amp `(-)` nodes | **1× `DAC80508`** (8-ch 16-bit SPI DAC) per 2 cells (or analog mic/sensor front-end directly into `R_in`!) |
| Inter-Cell Coupling $W = \Lambda + U V^\top$ | Rank-$r$ shared analog summing bus (`U` projects 16 states $\to$ 4 bus rails; `V` scatters 4 bus rails $\to$ 16 cells) | **`AD5449` / `DAC7811`** MDACs or `SSI2164` VCAs (cuts 256 dense weights down to `128` at $r=4$, or `64` at $r=2$) |

---

## 3. Single 4D Quaternionic Cell Schematic (ASCII Block Diagram)

```text
  Digital Gate (MCU/FPGA)                      3x Dynamic SU(2) Control Voltages
  active_mask ∈ {0,1}                          V_w1(t), V_w2(t), V_w3(t)
         │                                                │
         ▼                                                ▼
  ┌──────────────┐   ┌───────────────────────────────────────────────────────────┐
  │ ADG1412      │   │ 3x Quad VCA (SSI2164) — Left-Hamilton Rotor Ω(w1,w2,w3)   │
  │ Hard Freeze  │   │  • VCA-1 (V_w1): -w1*x->w, +w1*w->x, -w1*z->y, +w1*y->z  │
  │ & Bypass     │   │  • VCA-2 (V_w2): -w2*y->w, +w2*z->x, +w2*w->y, -w2*x->z  │
  │ Switch       │   │  • VCA-3 (V_w3): -w3*z->w, -w3*y->x, +w3*x->y, +w3*w->z  │
  └──────┬───────┘   └─────────────────────────┬─────────────────────────────────┘
         │                                     │ 4 rotor currents (I_rot_w,x,y,z)
         ▼                                     ▼
  u_i(t) + b_i ──►[ R_in ]──┐   ┌──────────[ C_int (220pF C0G) ]──────────┐
  ±β_eff·g_unit             ├──►│(-)                                      │
  I_bus (from rank-r U·Vᵀ)──┤   │   OPA4376 (4x Matched Integrators)      ├──► (w, x, y, z)
  I_lambda (Quad Digipot)───┼──►│(+) GND                                  │       │  │  │
  I_sat (-γ r² z_i)─────────┘   └─────────────────────────────────────────┘       │  │  │
         ▲                                                                        │  │  │
         │                    ┌──────────────────────────────────────────────┐    │  │  │
         └────────────────────┤ 1x Quad VCA (SSI2164) Isotropic Damping      │◄───┘  │  │
                              │   shared control V_r2 ∝ w² + x² + y² + z²    │       │  │
                              └──────────────────────────────────────────────┘       │  │
                                                                                     │  │
                ┌────────────────────────────────────────────────────────────────────┘  │
                ▼                                                                       ▼
  [PATH A: Zero-ADC Analog Readout]                                     [PATH B: Sparse Digital Readout]
   • V_r2 or resistive linear combo ──► TLV3201 1-bit Comparator        • AD7606B 16-bit Simultaneous SAR ADC
   • 1-bit hardware wake/detect IRQ (<10 µW, ZERO ADC!)                 • Triggered ONLY on frame ticks (50–100 Hz)
                                                                          or AsymEP settle windows (~30–50 µs)
```

---

## 4. Readout Architecture: Do You Have to Go Back to Digital?

**Short answer:** You ONLY go back to digital when crossing into a digital host (CPU/GPU/Butter/LLM). **Avoiding unnecessary ADC/DAC round-trips is the #1 factor determining whether an analog ONN beats a digital NPU on power and latency** — in mixed-signal AI chips, naive high-rate ADC/DAC conversion routinely consumes **60–80% of total system power**.

Design around **three distinct readout tiers** depending on the downstream consumer:

| Readout Tier | Goes Back to Digital? | Hardware Block | Power / Latency Profile | Best Fit Applications |
|---|---|---|---|---|
| **Tier 1: Zero-ADC 1-Bit / Winner-Take-All Analog Readout** | **No multi-bit ADC** (outputs a single 1-bit digital wake/class pin) | Analog radial energy $V_{r^2} = w^2 + x^2 + y^2 + z^2$ (already computed for isotropic saturation!) or resistive linear classifier $V_c = \sum_k G_{ck} z_k$ $\to$ **Schmitt-trigger comparator (`TLV3201`)** or **analog Winner-Take-All (WTA)** | **`< 10 µW`** readout; **instant (`< 100 ns`)** trigger; host CPU/GPU stays in deep sleep | **Always-on VAD**, wake-word / keyword detection, acoustic/vibration anomaly alarm, turn-end detector |
| **Tier 2: Decimated / Event-Driven Mixed-Signal Readout** | **Yes, sparsely** (decimated `100×–500×` vs raw input rate) | Simultaneous 16-bit SAR ADC (`AD7606B`) sampled **only at frame boundaries** (`50–100 Hz` for 10–20 ms speech frames, instead of `16–48 kHz` audio) or **only when `active_mask == 1`** | Eliminates `99%` of raw-rate ADC traffic; integrates `100+` analog dynamical cycles per single digital sample | Streaming speech encoder front-end feeding **Butter**, prosody/speaker diarization, `Spin #1` USB-C `AsymEP` training bench |
| **Tier 3: Native Analog-to-Analog / Optical Cascade** | **No** (stays analog/optical end-to-end) | Direct current/voltage coupling between stacked 4D ONN stages, direct audio-amp output (denoised waveform), or coherent optical MZI cascade $\to$ single final photodiode array | Zero intermediate ADC/DAC wall; full $O(1)$-time multi-layer relaxation | Analog speech enhancement / noise cancellation, robotics reflex control, multi-layer CMOS/photonic inference |

**Practical rule for `Spin #1` (`ONN-4D-4`):** Include **BOTH** on the same board — route the 16 state rails to the `AD7606B` simultaneous ADC for USB-C `AsymEP` training & diagnostics, AND break out a jumper-selectable `V_r2 → TLV3201` comparator LED/IRQ header so you can demonstrate **true zero-ADC always-on detection** on the exact same PCB!

---

## 5. Best Initial Hardware Applications (Ranked by Physics Fit & Empirical Evidence)

Because general text generation and factual recall require massive discrete vocabularies (`150K+` tokens) and exact lookup (where **digital `.hcube` + ZSD + Butter/Iron** dominates), **starting with continuous-time sensory/signal domains is by far the smartest move** — especially where the input is *already analog* and small cell counts (`4–16` 4D cells) solve real production tasks.

### Tier 1 — Highest-ROI First Hardware Targets (Work on `Spin #0 / Spin #1` Today!)

1. **Always-On Ultra-Low-Power VAD (Voice Activity Detection) & Wake-Word / Keyword Spotting (`KWS`) — `#1 Recommended First Demo`:**
   - **Why physics loves it:** A MEMS/electret microphone outputs continuous-time analog voltage. Passing raw audio through an **8-channel analog cochlear bandpass filterbank** (op-amp Sallen-Key / Gm-C filters — zero FFT!) straight into **`4–8` coupled 4D ONN cells** $\to$ **1-bit `TLV3201` comparator** creates a **completely clockless, ADC-free wake engine** (`< 100 µW` in CMOS).
   - **Why 4D ONN beats simple energy VAD and 2D oscillators:** Speech requires *both* frequency/formant resonance (oscillator natural frequencies) *and* **order-sensitive phoneme transitions** (`/k/-/æ/-/t/` vs `/t/-/æ/-/k/` — non-Abelian `SU(2)` state evolution!). Our own [`real_speech_wer_and_crossmodal_receipt.json`](proofs/real_speech_wer_and_crossmodal_receipt.json) proved that small streaming oscillators (`19K` params) beat standard GDN by `+36 pp` on raw log-mel 12-class speech classification (`72.8%` vs `36.7%`), and `R-GDN-4D` recovered live `whisper-tiny` L2 attention (`13.41%` WER vs `98.37%` knockout).
   - **Waffuru product synergy:** An ultra-low-power always-on voice trigger / endpointing front-end that wakes **Butter** / **Waffle (W)** with zero idle GPU burn.

2. **Real-Time Turn-Taking / Endpointing / Prosody & Acoustic Anomaly Detection (Audio, Vibration, ECG, RF):**
   - Same native analog input advantage + tiny required dimension (`4–16` 4D cells) + Tier-1 comparator or `50–100 Hz` Tier-2 frame readout.
   - Industrial motor bearing fault detection, drone/robotics IMU stabilization (literal 3D rigid-body $SO(3)/SU(2)$ quaternion orientation tracking!), and biomedical ECG/EEG arrhythmia detection all fit naturally on a single `ONN-4D-4` board.

3. **Always-On Analog Noise Suppression / Speech Front-End Denoiser:**
   - Uses **Tier-3 analog-to-analog readout** (noisy mic in $\to$ resonant 4D speech-manifold filter $\to$ cleaned analog speech out to host ADC), rejecting non-harmonic broadband noise before digitization.

### Tier 2 — Strong Mid-Term Targets (Require Integrated CMOS ASIC / Photonics `64–512+` Cells)

4. **Event-Camera (DVS) Video Motion, Optical Flow & 3D Gesture/Pose Tracking *(NOT Static ImageNet)*:**
   - **Avoid static RGB image classification on early boards:** Feeding `224 × 224 × 3 = 150,528` static pixels through DACs into 16 analog cells is 100% I/O-bound and loses to a \$2 digital MCU.
   - **Event cameras / radar / temporal video streams flip the equation:** Asynchronous continuous-time pixel events drive coupled 4D $SU(2)$ oscillators natively — tracking continuous 3D rotations and motion trajectories with microsecond latency and zero frame-rate quantization.

5. **Latent Diffusion / Flow-Matching Image Generation Denoiser *(Spin #2+ ASIC / Photonics Only)*:**
   - **Honest verdict:** Our [`vision_and_imagegen_universality_receipt.json`](proofs/vision_and_imagegen_universality_receipt.json) showed `R-GDN-4D` works cleanly inside `segmind/tiny-sd`'s `1280D` UNet midblock (`cos = 0.808`, `+2.22 dB` over skip), and diffusion denoising IS fundamentally a continuous-time ODE/SDE where analog thermal noise acts as a free stochastic sampler (similar to thermodynamic/optical Ising accelerators).
   - **Why NOT Spin #0/#1:** Even a tiny latent diffusion UNet needs `1,024–4,096` latent channels and tens of millions of weights — completely out of reach of discrete PCB MDACs, making it strictly a **custom CMOS crossbar / silicon photonics** target once small-scale 4D silicon is proven.

### Tier 3 — Avoid for Analog Hardware
- **General-purpose text LLMs & exact factual/code memory:** Discrete token lookup (`150K` vocab), massive dense GEMMs, and exact arithmetic/state rollback belong strictly in **digital Butter + Iron + `.hcube` ZSD cartridges**.

---

## 6. Pick-and-Place Friendly Prototype BOM (`Spin #0` & `Spin #1`)

### Spin #0 — Single 4D Quaternion Cell Breakout (`50 × 50 mm`, 2-Layer FR4, ~\$65)
Build this **first** before routing a multi-cell board:
- `2× OPA4376AIPWR` (4 integrators + 4 unity inverters for `-w,-x,-y,-z`) — \$6.80
- `4× SSI2164` (SOIC-16 quad VCA: 3× dynamic `SU(2)` rotor axes + 1× shared isotropic $r^2$ damping) — \$22.00
- `1× LTC1968` or precision quad-rectifier/squarer $r^2$ network — \$6.50
- `1× MCP4451` (quad SPI digipot for $\lambda_i$) + `2× ADG1412` (hard freeze/bypass switches) — \$8.50
- `1× TLV3201` (zero-ADC comparator readout) + precision `0.1%` resistors / `1%` C0G caps / headers + PCB — \$21.00
- **Goal:** Plug into a 4-channel oscilloscope and prove **physical non-commutativity** ($q_A q_B \ne q_B q_A$), **isotropic 4D amplitude preservation**, **digital hard-gate freeze**, and **zero-ADC comparator triggering**.

### Spin #1 — `ONN-4D-4` Mixed-Signal USB-C Dev Board (`100 × 120 mm`, 4-Layer FR4, ~\$360–\$440)
- **4× 4D Quaternion Cells (`16` analog states)** tiled from the verified Spin #0 cell
- **Rank-4 Shared Analog Coupling Bus** (`U` & `V` MDAC/VCA arrays, `128` programmable weights instead of `256` dense)
- **8-Channel Analog Bandpass Cochlea Front-End** (optional jumper-in MEMS mic header for live zero-ADC VAD / KWS!)
- **`2× DAC80508`** (16-ch 16-bit DAC for input $\mathbf{u}$, bias $\mathbf{b}$, dynamic $\omega_k(t)$, and normalized $\pm\beta_{\text{eff}}\mathbf{g}_{\text{unit}}$ nudges)
- **`1× AD7606B`** (16-bit simultaneous 8-ch SAR ADC, or `2×` for all 16 rails simultaneously)
- **`1× STM32H743VIT6`** (or `Lattice ECP5` FPGA) running USB-C host bridge, hard-snapped gate control, scale-invariant `AsymEP`, Crouzeix $w(W)$ projection, and companion digital `.hcube` SRAM table
- **Split ±5 V LDO analog power (`TPS7A49` / `TPS7A30`) + +3.3 V digital rail** on solid split ground planes

---

## 7. Bring-Up & Silicon Scaling Path

### 5-Step Bench Verification (`Spin #0` → `Spin #1`)
1. **Rail & Thermal Smoke Test:** Current-limited `±5 V` and `+3.3 V` bring-up (`< 200 mA` idle).
2. **4D Non-Commutativity Scope Proof (Signature Test!):** Initialize cell at `(1.0 V, 0, 0, 0)`. Apply a `10 µs` pulse on `V_w1` followed by `10 µs` on `V_w2` and record `(w, x, y, z)`. Reset and reverse the pulse order (`V_w2` then `V_w1`). Confirm the 4 scope traces settle to **two distinct orthogonal 4D endpoints** — directly demonstrating $SU(2)$ non-Abelian state memory in analog voltage!
3. **Isotropic Radial Invariance & Hard-Gate Freeze:** Sweep rotation angle across all 3 axes and confirm $r = \sqrt{w^2 + x^2 + y^2 + z^2}$ stays constant within `< 3%` (verifying shared $r^2$ clamp). Assert `active_mask = 0` on `ADG1412` and verify zero drive leakage.
4. **Live Zero-ADC VAD / Keyword Trigger Demo:** Patch the onboard MEMS mic through the analog filterbank into the 4D cells, route $V_{r^2}$ to `TLV3201`, and verify reliable speech/keyword LED + IRQ firing with **the ADC powered completely off**.
5. **Physical Scale-Invariant `AsymEP` Verification:** Train `ONN-4D-4` over USB-C on an asymmetric non-Abelian `S_5` / raw-mel classification target using digitally normalized nudges $\pm \beta_{\text{eff}} \mathbf{g}_{\text{unit}}$ and Crouzeix projection $w(W) \le 0.85 |\lambda|$.

### Beyond PCB: CMOS ASIC & Dual-Polarization Silicon Photonics
- **Custom Mixed-Signal CMOS (`SkyWater 130 nm` / `65 nm`, Tiny Tapeout entry `~\$500–\$1,000`):** A `Gm-C` 4D cell + 4-input translinear $r^2$ clamp takes **`~70–90` transistors** (`< 50 µW`, `< 50 ns` settling). Tiling `64` cells (`256D`) next to an on-die digital SRAM `.hcube` & `Lemma A.1` controller fits in **`< 2 mm²`**, enabling true `< 200 µW` always-on VAD/KWS/sensor chips and multi-cell event-vision accelerators.
- **Integrated Silicon Photonics (Long-Term `SU(2)` Native Hardware):** A single **dual-polarization (TE + TM) optical waveguide mode** is *physically* a two-complex-component spinor $\mathbb{C}^2 \cong \mathbb{H} \cong \mathbb{R}^4$: lossless Mach-Zehnder / polarization couplers natively execute exact **$SU(2)$** rotations on the Poincaré sphere, and optical gain/Kerr saturation is automatically isotropic in total optical intensity $|E_{\text{TE}}|^2 + |E_{\text{TM}}|^2 = w^2 + x^2 + y^2 + z^2$ — settling at **sub-nanosecond** speeds for future high-dimensional diffusion and sequence accelerators.
