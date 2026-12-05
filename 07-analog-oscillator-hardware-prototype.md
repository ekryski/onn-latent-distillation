# 07 — Analog & Neuromorphic Oscillator Hardware Prototype Spec

On a digital GPU, an iterative Stuart-Landau DEQ (`AsymEP`) cell pays `15–35×` extra matrix multiplies per token to numerically simulate a continuous ODE until equilibrium. **In an analog electronic circuit, Kirchhoff's laws solve that ODE continuously in parallel in microseconds — with zero matrix multiplications and zero clock cycles per iteration.**

This document is written as a practical, beginner-friendly hardware guide for building a **real, working, pick-and-place-compatible 8-oscillator Stuart-Landau PCB prototype** that plugs into a laptop over USB-C and runs our **exact `AsymEP` backprop-free learning loop in physical silicon**, followed by the scaling roadmap toward ASICs and photonics.

---

## 1. How a Stuart-Landau Oscillator Maps Directly to an Analog Circuit

Recall our widely-linear Stuart-Landau equation for oscillator $i$ with complex state $z_i = x_i + j y_i$:

$$
\dot{x}_i = \lambda_i x_i - \omega_i y_i - \gamma_i (x_i^2 + y_i^2) x_i + \sum_{j=1}^N \bigl(W_{ij}^{xx} x_j + W_{ij}^{xy} y_j\bigr) + u_i^x
$$
$$
\dot{y}_i = \omega_i x_i + \lambda_i y_i - \gamma_i (x_i^2 + y_i^2) y_i + \sum_{j=1}^N \bigl(W_{ij}^{yx} x_j + W_{ij}^{yy} y_j\bigr) + u_i^y
$$

Every single mathematical term is a standard, off-the-shelf analog building block:

| Math Term | Physical Analog Circuit Block | Practical SMT Component |
| --- | --- | --- |
| State $(x_i, y_i)$ | Two voltages in `[-2.5 V, +2.5 V]` | Output of 2 op-amp integrators |
| Time derivative $(\dot{x}_i, \dot{y}_i)$ | Op-amp RC integrator ($\dot{V} = -I / C$) | Precision dual/quad op-amp (`OPA4376` / `LM4562`) + `1%` NP0/C0G capacitor |
| Rotation $(-\omega_i y_i, +\omega_i x_i)$ | Cross-coupled quadrature feedback loop | Matched `0.1%` resistors (or digipot for tunable $\omega_i$) |
| Hopf threshold $\lambda_i$ | Local positive/negative resistor feedback | SPI digital potentiometer (`MCP41HV51` or `AD5270`) |
| Cubic saturation $-\gamma_i (x^2 + y^2)(x, y)$ | Smooth soft-clipping / analog multiplier | **Option A (Simple/Cheap):** Soft tanh/cubic diode-bridge limiter (`BAT54S` + resistors)<br>**Option B (Exact cubic):** Analog multiplier (`AD633` / `MPY634`) |
| Non-symmetric coupling $W_{\text{real}} \in \mathbb{R}^{2N \times 2N}$ | Programmable conductance crossbar (current summing into op-amp virtual ground!) | **SPI Multiplying DACs (MDACs)** (`DAC7811` / `AD5452` or quad `AD5449` + sign switch) |
| Input injection $u_i$ & AsymEP nudge $\beta \nabla L$ | Current injection through input resistor into integrator summing node | Multi-channel 12–16 bit DAC (`AD5676` / `DAC80508`) |
| Equilibrium readout $z_i^* = (x_i^*, y_i^*)$ | Simultaneous voltage sampling after `~20–50 µs` settling | Multi-channel 16-bit SAR ADC (`ADS8688` / `AD7606B`) |

> [!TIP]
> **Why virtual-ground current summing is magic:** Because an op-amp integrator holds its inverting input at `0 V` (virtual ground), connecting `2N` MDAC outputs to that single node physically computes the **entire weighted sum $\sum_j W_{ij} z_j$ simultaneously at the speed of light** via Kirchhoff's Current Law ($I_{\text{total}} = \sum_j G_{ij} V_j$)!

---

## 2. Prototype Target: `ONN-8` USB-C Benchtop Board (Pick-and-Place Ready)

Don't start with 512 oscillators! Start with a clean, debuggable **`N = 8` Stuart-Landau Oscillator Board (`16` real state channels: $x_1..x_8, y_1..y_8$)** with programmable `16 × 16` widely-linear non-symmetric coupling (or `8 × 8` complex + modular block sparsity to keep board area compact).

### System Architecture Diagram

```mermaid
flowchart LR
    Host["Laptop / PyTorch Host<br/>(USB-C CDC / SPI Bridge)<br/>Runs AsymEP Outer Loop"] <--> MCU["STM32H743 / RP2350 MCU<br/>SPI Crossbar Controller<br/>+ DMA ADC/DAC Sequencer"]
    MCU -->|"SPI: Program W_real (16x16 MDACs)<br/>+ lambda_i digipots"| XBAR["Analog Coupling Crossbar<br/>(Signed MDAC Conductance Array)"]
    MCU -->|"SPI: Set u_in & nudge +beta*dL"| IN_DAC["16-ch 16-bit DAC<br/>(DAC80508 x2)"]
    IN_DAC -->|"Inject I_in + I_nudge"| OSC["8x Quadrature Stuart-Landau<br/>Analog Oscillator Cores<br/>(f0 ~ 50-100 kHz, settle ~30 us)"]
    OSC <-->|"Continuous Parallel Feedback<br/>(Kirchhoff Current Summing)"| XBAR
    OSC -->|"16 Analog State Voltages<br/>(x1..x8, y1..y8)"| ADC["16-ch Simultaneous SAR ADC<br/>(AD7606B x2)"]
    ADC -->|"Parallel/SPI DMA Readout"| MCU
```

### Single Stuart-Landau Oscillator Cell (ASCII Schematic)

```text
                      +----[ R_lambda (Digipot) ]----+  (Hopf damping lambda_i < 0)
                      |                              |
                      +----[ Soft-Clip / AD633 ]-----+  (-gamma * (x^2 + y^2) * x)
                      |                              |
                      +-----------|| C_int ----------+  (e.g. 1 nF C0G/NP0)
                      |                              |
   u_x ----[ R_in ]---+---(-) \                      |
   I_xbar_x ----------+        >--- x_i (out) -------+---[ R_w ]---+
                       GND(+) /                      |             |
                                                     v (to XBAR    | (Quadrature +omega)
                                                       & ADC_x)    |
                                                                   v
                      +----[ R_lambda (Digipot) ]----+             |
                      |                              |             |
                      +----[ Soft-Clip / AD633 ]-----+             |
                      |                              |             |
                      +-----------|| C_int ----------+             |
                      |                              |             |
   u_y ----[ R_in ]---+---(-) \                      |             |
   I_xbar_y ----------+        >--- y_i (out) -------+---[ -1 Inv ]+---[ R_w ]---> back to x_i (-)
   (from x_i via R_w)-+ GND(+) /                     |      (Quadrature -omega)
                                                     v (to XBAR & ADC_y)
```

* **Operating frequency choice (`f0 ≈ 50–100 kHz`, `R_w = 10 kΩ`, `C_int = 150–330 pF` NP0/C0G):**
  * Slow enough that ordinary `10–20 MHz` rail-to-rail op-amps have zero parasitic phase lag and cheap 4-layer FR4 PCB layout works on the very first spin (no RF impedance nightmares!).
  * Fast enough that the entire network physically relaxes to its equilibrium $z^*$ in **`~20–50 µs`** — meaning **`10,000+` AsymEP forward+nudged equilibrium pairs per second** on real hardware!

---

## 3. Hardware-in-the-Loop Physical `AsymEP` Protocol

Once plugged into a Mac/Linux host via USB-C, our existing Python `AsymEP` code drives the board directly:

1. **Free Phase (`β = 0`):** MCU writes input vector `u_in` to `DAC80508`, waits `50 µs` for analog settling, samples all 16 voltages via `AD7606B` $\to$ records $z_{\text{free}} \in \mathbb{R}^{16}$.
2. **Compute Loss Gradient:** Host (or MCU) computes $\mathbf{g} = \nabla_{z} \mathcal{L}(z_{\text{free}}, y_{\text{target}})$ (e.g. XOR, 2D rotation, or Phase-0 `G2.0` skew-coupled target!).
3. **Positive & Negative Nudged Phases (`+β`, `-β`, Centered AsymEP!):**
   * MCU injects `u_in - β g`, waits `50 µs`, samples $z^{+}$.
   * MCU injects `u_in + β g`, waits `50 µs`, samples $z^{-}$.
4. **Local Weight Update (Backprop-Free!):**
   $$\Delta W_{\text{real}} \propto -\frac{1}{2\beta}\bigl(z^{+} - z^{-}\bigr)\, z_{\text{free}}^\top$$
   Host enforces the **Complete Crouzeix numerical radius cap** $w(W) \le r_0 |\lambda|$ and writes the updated 12-bit coupling codes to the SPI MDAC crossbar!

---

## 4. Pick-and-Place Friendly Prototype BOM (`N = 4` Mini-Dev vs. `N = 8` Full Board)

> [!NOTE]
> **Smart Engineering Advice for Spin #1:** Build **`N = 4` oscillators (`8` real states, `64` coupling weights)** on your first PCB spin (`100 mm × 100 mm`, 4-layer FR4, `~$140` BOM)! Every chip below comes in standard SMT tape-and-reel packages (`SOIC`, `TSSOP`, `QFN-24+`, `0603` passives — zero BGAs!) that any desktop or shop pick-and-place machine handles effortlessly.

### Exact Off-the-Shelf BOM for `ONN-4` (4 Stuart-Landau Oscillators, Full `8 × 8` Asymmetric Coupling)

| Subsystem | Part Number (DigiKey / Mouser) | Package | Qty | Est. Unit | Subtotal | Role |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **MCU + USB-C Bridge** | `STM32H743VIT6` (or `RP2350A` + external flash) | LQFP-100 | 1 | \$9.50 | \$9.50 | SPI crossbar control, DMA ADC/DAC timing, USB-C host |
| **Oscillator Op-Amps** | `OPA4376AIPWR` (quad low-noise CMOS, 5.5 MHz, rail-to-rail) | TSSOP-14 | 4 | \$3.40 | \$13.60 | 8 integrators + 4 inverters + 4 buffers |
| **Cubic Saturation (Option A — Cheap)** | `BAT54S` dual Schottky + `0603` resistor network (or `LM13700` OTA) | SOT-23 | 16 | \$0.15 | \$2.40 | Smooth soft-cubic amplitude limiting (Option B: `AD633ARZ` SOIC-8 ×8 = +\$65 for exact analytical $r^2$) |
| **Hopf Threshold $\lambda_i$** | `MCP4251-103E/ST` (dual 10 kΩ 8-bit SPI digipot) | TSSOP-14 | 4 | \$1.35 | \$5.40 | Independently tunes $\lambda_i$ across subcritical/Hopf threshold per cell |
| **Asymmetric `8×8` Coupling Crossbar** | `AD5449YRUZ` (dual 12-bit current-out MDAC, 4-quadrant capable) + `OPA4376` sign stages | TSSOP-16 | 32 *(for full 64 weights)* | \$4.80 *(or use `MCP4922` / `DAC7811`)* | \$153.60 | Programmable signed `8 × 8` non-symmetric $W_{\text{real}}$ (**Note:** using `DAC80508` + analog switches or `MAX5481` cuts this to ~\$60 at lower bandwidth) |
| **Input + AsymEP Nudge DAC** | `DAC80508ZRTER` (8-ch 16-bit SPI DAC) | WQFN-16 | 1 | \$7.80 | \$7.80 | Injects $u_x, u_y$ and $\pm\beta \nabla L$ nudge currents |
| **Simultaneous State ADC** | `AD7606BSTZ` (8-ch 16-bit simultaneous SAR ADC, ±5 V input!) | LQFP-64 | 1 | \$16.50 | \$16.50 | Samples all 8 $(x_i, y_i)$ states at the exact same instant |
| **Clean Analog Power (±5 V, +3.3 V)** | `TPS65131` (or isolated ±5 V LDO pair `TPS7A49` / `TPS7A30`) | QFN/MSOP | 1 set | \$9.00 | \$9.00 | Ultra-low-noise bipolar ±5 V analog rail + 3.3 V digital rail |
| **Precision Passives** | `0603` `0.1%` thin-film resistors (`10 kΩ`, `100 kΩ`) + `0603` `1%` C0G/NP0 caps (`220 pF`, `100 nF`) | 0603 | ~180 | — | \$18.00 | Precision integrator timing & summing resistors |
| **4-Layer PCB + Stencil** | JLCPCB / PCBWay (4-layer `SIG/GND/PWR/SIG`, ENIG finish) | 100×100 mm | 5 boards | — | \$35.00 | Clean split analog/digital ground plane |
| **Total (`ONN-4` Spin #1)** | | | | | **~\$270** | **Full `8×8` programmable asymmetric analog ONN!** |

*(Scaling note: an `N = 8` (`16×16 = 256` weights) board is identical in schematic — just tile 4× the crossbar MDACs or move to a dense modular crossbar IC/FPGA-PWM multiplying array to keep cost `~$350–$500`.)*

---

## 5. Bring-Up & Verification Plan (For a Software Team Working With a Hardware Shop)

Before trying to train anything on the board, run 4 simple bench tests (matching our software Phase-0 oracle!):

1. **Power & Rail Smoke Test:** Verify `+3.3 V`, `+5.0 V`, `-5.0 V` rails draw `< 150 mA` idle with current-limited bench supply before flashing firmware.
2. **Single-Cell Hopf Sweep (Oscilloscope XY Mode):** Set $W = 0$, sweep $\lambda_i$ digipot from negative to positive while watching $(x_i, y_i)$ in **XY oscilloscope mode**:
   * Subcritical ($\lambda < 0$): spot sits cleanly at `(0, 0)` and spirals inward when pulsed.
   * Crossing $\lambda = 0$: **smooth circular limit cycle grows continuously from radius 0** (verifying supercritical Hopf onset!).
3. **Phase-0 `G2.0` Hardware Verification (Skew-Coupled Target):**
   * Program a known asymmetric target transformation on `ONN-4`, run our physical Centered AsymEP loop over USB-C, and verify loss drops `> 95%` while `W_real` learns genuine asymmetry ($\|W - W^\top\|_F / \|W\|_F > 0.3$) — replicating our software Phase-0 `G2.0` proof **on physical analog silicon**!
4. **Wall-Clock & Energy Telemetry:** Measure physical settling time (`µs`) and analog core power (`mW`) per equilibrium solve.

---

## 6. Scaling Roadmap Beyond PCB (When `ONN-4/8` Works)

PCB-level MDAC crossbars scale nicely up to `N = 8–16` (`64–256` weights), which is plenty for a killer physical proof-of-concept demo & paper figure. Beyond `N = 16`, discrete chips run out of board area — here are the 3 real scaling paths:

1. **Path 1 — Custom Analog CMOS / Mixed-Signal ASIC (`65 nm` / `180 nm` via Tiny Tapeout / Efabless / SkyWater 130 nm):**
   * An analog Stuart-Landau cell takes `< 20` transistors (`Gm-C` quadrature integrator + differential pair tanh saturation), and SRAM/capacitor-controlled current-steering crossbars pack `N = 256–1024` coupled oscillators onto a single `~5 mm²` die (`< 10 mW` total, `< 100 ns` relaxation!).
   * *Entry point:* **Tiny Tapeout** (~\$500–\$1,000 for an analog tile on SkyWater 130 nm!) can tape out a tiny `N = 4–8` on-chip CMOS Stuart-Landau tile as a follow-up to the PCB!
2. **Path 2 — Memristor / ReRAM / Analog Flash Crossbar (e.g., Mythic / IBM Analog AI / Rain Neuromorphics style):**
   * Replaces MDACs with non-volatile programmable conductance cells ($G_{ij}$ directly stores $W_{ij}$ at `~100×` higher density), executing both the $O(1)$-time analog inference and local AsymEP weight updates in-memory.
3. **Path 3 — Integrated Silicon Photonics (Coherent Ising / Optical Stuart-Landau Machines):**
   * Laser cavity / microring resonator modes natively obey the **exact complex Stuart-Landau equation** (optical gain = $\lambda$, Kerr/gain saturation = $-\gamma |z|^2$, Mach-Zehnder interferometer mesh = $W$), settling at **picosecond–nanosecond** speeds with near-zero resistive dissipation.

---

## 7. Gerber, Pick-and-Place CPL & Safe Fabrication Pipeline

**Important safety rule:** Never hand-generate raw Gerber (`.GTL`/`.GBL`/`.DRL`) ASCII files by hand without real EDA schematic/footprint verification and automated ERC/DRC. A single swapped pin on a 64-pin `AD7606B` or 100-pin `STM32H7`, or a shorted ±5 V rail, will destroy the assembled board on power-up.

Follow this exact 4-step workflow to produce fab-ready Gerbers + pick-and-place CPL files cleanly:

1. **Step 0 — SPICE Simulation (`ngspice` or LTspice, free):**
   * Simulate a **1-cell and 2-cell coupled Stuart-Landau circuit** (`OPA4376` macromodel + `BAT54S` / `AD633` limiter + `R_w`, `C_int`, `R_lambda`) to verify exact resistor/capacitor values, phase margin (zero unwanted MHz parasitic oscillation), and smooth supercritical Hopf onset before laying down copper.
2. **Step 1 — Spin #0 Single-Cell Bench Breakout (`2-layer PCB`, <\$30):**
   * Before routing 32 MDAC chips, build a tiny `50 mm × 50 mm` 2-layer breakout holding **1 Stuart-Landau cell** (`OPA4376` + `MCP4251` + `BAT54S` + SMA/header test points) and verify the smooth Hopf circle on an oscilloscope in XY mode.
3. **Step 2 — KiCad 8/9 Schematic + Layout (or `atopile` $\to$ KiCad) with Automated ERC/DRC:**
   * Install KiCad (`brew install --cask kicad` + `brew install ngspice`), import verified manufacturer symbols/footprints (SnapEDA / Ultra Librarian / JLCPCB EasyEDA), route on 4-layer FR4 (`SIG / Solid GND / ±5V & +3.3V PWR / SIG`), and pass **`0` ERC errors and `0` DRC errors**.
4. **Step 3 — Automated Manufacturing Export (`kicad-cli`):**
   * Export directly from the DRC-clean `.kicad_pcb`:
     * **Gerber RS-274X** (`F.Cu`, `In1.Cu`, `In2.Cu`, `B.Cu`, `F/B.Mask`, `F/B.SilkS`, `F/B.Paste`, `Edge.Cuts`)
     * **Excellon Drill** (`.drl` plated + non-plated)
     * **Pick-and-Place CPL (`pos.csv`)** (centroid X/Y, rotation, top/bottom side) + **BOM (`bom.csv`)** matching your shop's pick-and-place feeders!
