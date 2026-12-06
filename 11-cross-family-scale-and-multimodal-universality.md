# 11. Cross-Family Scale & Multi-Modal Universality (LLMs, Speech/STT, TTS, Vision, Image Generation)

> **Purpose:** Complete, receipt-backed technical write-up testing whether Isometric Procrustes latent transport (Pathway 1), backprop-free Centered AsymEP & DEQ Resolvent oscillator distillation (Pathways 2–3), Non-Abelian `R-GDN-4D` / `D-LinOSS` streaming mixers (Phase 5), and hybrid `StateCube3D` coprocessors (Pathway 4 / Phase 8) generalize across **distinct model families**, **5× parameter scale (`0.8B → 4.0B`)**, and **four distinct modalities (Text LLMs, Speech/STT, TTS, Vision, and Diffusion Image Generation)**.

Every metric below is copied verbatim from its SHA-256-locked receipt in [`proofs/`](proofs/README.md).

---

## 1. Cross-Family & 5× Scale LLM Universality (`0.8B ↔ 1.2B ↔ 4.0B`)

Receipts: [`proofs/cross_family_scale_p1_receipt.json`](proofs/cross_family_scale_p1_receipt.json) (`sha256=2379c560ce5573ff`), [`proofs/cross_family_deep_v2_receipt.json`](proofs/cross_family_deep_v2_receipt.json) (`sha256=aac2fb2cf4091fff`).

### 1.1 Three Distinct LLM Families & Tokenizers
We aligned representations across three completely independent architectures and tokenizers using exact character-end `offset_mapping` so every aligned `(h_A, h_B)` pair sees the **byte-identical prefix substring**:
1. **`Qwen/Qwen3.5-0.8B`** (`0.8B`, `d=1024`, `L=24`, Hybrid Gated DeltaNet + Gated Attention, `bos_token_id=None`, `0` high-BOS sink heads).
2. **`unsloth/Llama-3.2-1B`** (`1.2B`, `d=2048`, `L=16`, Standard GQA Transformer, `bos_token_id=128000`, **`100/512` high-BOS sink heads** `p_0 >= 0.85`).
3. **`nvidia/Nemotron-H-4B-Base-8K`** (`4.0B`, `d=3072`, `L=52`, **Hybrid Mamba-2 SSM + Attention**, `bos_token_id=1`).

### 1.2 Lifting (`d_small → d_large`) vs. Large → Small (`d_large → d_small`) Compression
On strictly out-of-domain `S1_v2` factual swaps (pairs where both models predict exact greedy top-1 on both donor and recipient):

| Model Pair (`d_A → d_B`) | `CKA` | `N_ood` | Base | Random Orth | CV Ridge | **Isometric Procrustes (`T0`)** | McNemar (`Proc vs Rand`) | Reverse (`B → A`) `T0` / `T1_Del35` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-0.8B` (`1024`) → `Llama-3.2-1B` (`2048`)** | `0.830` | `36` | `0.0%` | `30.6%` | `33.3%` | **`80.6%` (`29/36`)** | **`p = 0.00004`** | `38.9%` / **`44.4%`** (multi-dom) |
| **`Qwen3.5-0.8B` (`1024`) → `Nemotron-H-4B` (`3072`)** | `0.760` | `36` | `0.0%` | `27.8%` | `41.7%` | **`63.9%` (`23/36`)** | **`p = 0.00098`** | `38.9%` (`2.8%` top-1) / Ridge **`52.8%`** |
| **`Llama-3.2-1B` (`2048`) → `Nemotron-H-4B` (`3072`)** | `0.844` | `78` | `0.0%` | `39.7%` | `41.0%` | **`64.1%` (`50/78`)** | **`p = 0.00031`** | `41.0%` / `19.2%` (`2.6%` top-1) |

### 1.3 Key Findings from Cross-Family Deep Dive v2
1. **Rectangular Projection-Asymmetry Law:** Semi-orthogonal Stiefel lifting ($R R^T = I_{d_{\text{small}}}$) preserves donor norms identically and transfers causally across GDN, GQA, and 4B Mamba-2 (`63.9%–80.6%`, all $p < 0.001$, beating Ridge by `+22` to `+47` pp). Projecting downward ($d_{\text{large}} \to d_{\text{small}}$) drops $\ker(R^T)$ (`50%–67%` of dimensions), weakening blind `R^T` (`38.9%–41.0%`).
2. **Multi-Domain Calibration Beats WikiText-2-Only:** Adding disjoint Code + Dialogue + Audio transcripts to WikiText-2 lifted held-out extra-domain cosine by **`+32.5%` relative** (`0.2695 → 0.3571`), improved WT2 val cosine (`0.4896 → 0.4917`), and improved `Llama → Qwen` `T1_Del35` (`33.3% → 44.4%`).
3. **Gain-Compensated Delta-Transport (`alpha = 3.5`):** Because cross-family cosine is `~0.40–0.49`, unamplified Delta-Transport (`alpha = 1.0`) cancels only `~45%` of the recipient's native answer (`0.0%` flips). Compensating gain (`alpha = 3.5`) boosted `Llama → Qwen` `B → A` to **`44.4%`** and produced the first non-zero cross-family full-vocab exact top-1 hits (`2.8%` `Nemotron-4B → Qwen3.5`, `2.6%` `Nemotron-4B → Llama-3.2`, `1.3%` `Llama-3.2 → Nemotron-4B`).
4. **Nonlinear Residual MLP Downside Confirmed (`T4`):** Adding a 256-unit residual MLP on top of Procrustes **reduced** OOD cosine across all 3 model pairs (`0.4896 → 0.4833`, `0.3528 → 0.3403`, `0.3981 → 0.3955`) and degraded swap accuracy (`25.0%` vs `63.9%`) — demonstrating that unconstrained nonlinear bridges overfit calibration domains, whereas pure orthogonal Stiefel geometry generalizes cleanly.
5. **Saliency-Probed Subspace Selection (`T5`, `Llama 2048 → Qwen 1024`, strictly disjoint `S1_v2` test):** Probing factual saliency on `fit` and compressing only the **top-25% salient neurons (`d=512`)** outperformed full `100%` (`13.0%` vs `8.7%`) under Ridge compression, confirming factual concentration in ~25% of channels.
6. **Full-Block Multi-Layer Sandwich Transplantation (`M2`, zero weight fine-tuning):** Grafting contiguous middle blocks of **`Llama-3.2-1B`** directly inside **`Qwen3.5-0.8B`** via Entry + Exit bridges (evaluated on held-out WikiText-2 PPL, stock `26.88`):
   - **25% Block (`Llama L6..L9` into `Qwen L9..L15`):** Skip-knockout `66.8` | Random bridge `18,479.7` | **Procrustes Sandwich `221.4` (`83×` better than random!)** | On-Policy Ridge `261.08` (`KL = 2.396`).
   - **50% Block (`Llama L4..L11` = 8 of 16 layers into `Qwen L8..L16`):** Skip-knockout `92.4` | Random bridge `18,690.6` | Procrustes `1,098.2` | **On-Policy Ridge `618.83` (`30×` better than random, `4.2×` better than open-loop Ridge `2,593.5`)**.
   - *Honest limit:* Zero-shot linear grafting recovers massive coherence over random (`30×–83×`) but still trails skipping the block (`66.8 / 92.4`) without end-to-end bridge fine-tuning.

---

## 2. Audio, Real Speech WER (LibriSpeech), Cross-Family Audio, LLM ↔ STT & LLM ↔ TTS

Receipts: [`proofs/audio_modality_oscillator_receipt.json`](proofs/audio_modality_oscillator_receipt.json) (`sha256=56bac134ba57288d`), [`proofs/real_speech_wer_and_crossmodal_receipt.json`](proofs/real_speech_wer_and_crossmodal_receipt.json) (`sha256=5ac8efe6d93ae14e`).

### 2.1 Controlled Multi-Harmonic Acoustic Benchmark (`openai/whisper-tiny` & `whisper-base`)
Using 16 kHz multi-harmonic vowel-formant (`4` vowels `/a, i, u, e/`) × FM-chirp (`3` pitch contours) = `12` acoustic states with strictly disjoint speaker pitch ranges (`130–260 Hz` train vs `280–430 Hz` OOD test):
- **Audio Pathway 1 (`whisper-tiny` L2 `d=384` → `whisper-base` L3 `d=512`):** Rectangular Isometric Procrustes hits **`71.67%`** zero-shot 12-class probe transfer — **matching the native `whisper-base` oracle (`71.67%`)** and beating Centered CV Ridge (`60.0%`) and Random Orthogonal (`5.0%`).
- **Audio Pathway 2 & 3 (`whisper-tiny` Encoder L2 MLP replacement, 3 seeds, 250 steps):** `zero_skip_mlp` knockout collapses accuracy from `68.33%` → **`23.33%`** (`R² = -3.03`). Backprop `matched_gelu_mlp` leads raw MSE (`R² = +0.827`, probe `68.9%`), while backprop-free **`sl_phase_rot_affine`** achieves `R² = +0.637` (`cos = 0.971`, probe **`70.0%`**, again beating `additive` `+0.537`) and **`sl_p3_resolvent_crouzeix`** achieves **`71.7% ± 0.0%`** downstream accuracy.
- **Audio Phase 5 Streaming Shootout (`whisper-tiny` frames, 3 seeds):** **`R-GDN-4D` ($SU(2)$) = `83.3% ± 6.0%` (#1)** > `GDN` (`80.0%`) > `D-LinOSS` (`78.9%`) > `R-GDN-2D` (`78.3%`) > `R-GDN-3D` (`72.2%`).

### 2.2 True Standalone Raw Log-Mel Audio ONN (ZERO Whisper Weights!)
Feeding raw 80-bin log-mel spectrograms `(T, 80)` directly into 2-layer standalone oscillators (3 seeds, `d_k=12` parity):
- **`dlinoss` (IMEX Damped Harmonic Oscillator, `19,172` params): `72.8% ± 7.9%` OOD 12-class accuracy** — **doubling** every matrix-DeltaNet mixer (`rgdn_3d 37.8%`, `gdn 36.7%`, `rgdn_2d 36.1%`, `rgdn_4d 33.3%`, `24K–29K` params), directly matching the physical resonance structure of raw acoustic waveforms!

### 2.3 Real Speech WER Harness (`openslr/librispeech_asr` `test.clean` + `test.other`, `N=20` each, `jiwer`)

| System / Intervention | `test.clean` WER | `test.other` WER | Notes |
|---|---:|---:|---|
| Stock `openai/whisper-tiny` (greedy baseline) | `6.91%` | `12.03%` | Reference baseline |
| Stock `openai/whisper-base` (larger reference) | `4.88%` | `7.49%` | Larger reference |
| `zero_skip_attn` L2 knockout (`[:500]` active frames) | **`98.37%`** | **`98.93%`** | Proves L2 `self_attn` is critical |
| **Live `self_distilled_rgdn4d_L2_attn` replacing `whisper-tiny` L2 `self_attn`** | **`13.41%`** | **`27.54%`** | **`-85` pp vs knockout**, trained on only 28 utts, zero decoder fine-tuning! |
| `whisper_base_distilled_rgdn4d_L2_attn` (shifted off L2 coord system) | `73.98%` | `92.78%` | Off-manifold target hurts without L3 tuning |
| Cross-family `wav2vec2-base-960h` (`768`) → `whisper-tiny` (`384`) P4 `R-GDN-4D` cop | `7.72%` | **`12.03%`** | P1 Ridge cos `0.4777`; full P2/P3 L2 MLP replacement without L3 tuning fails (`95.9%–120.7%`) |
| `whisper-tiny` Beam-5 + `Qwen3.5-0.8B` N-Best Rescoring (honest baseline) | **`6.10%`** | **`9.09%`** | `-2.94` pp on `test.other` |
| **`Qwen3.5-0.8B`-Donor `R-GDN-4D` Coprocessor → `whisper-tiny` Decoder L2** | **`6.91%`** | **`11.76%`** | **Zero Whisper targets used to train oscillator; `-0.27` pp on `test.other`!** |

- *Honest negative on 28-utterance Audio-LLM Prefix Projector (`4d`):* Training a 2-layer Whisper→Qwen3.5 prefix projector on only 28 utterances raised `Qwen3.5` NLL (`5.895 → 7.634`), confirming prefix projectors require large-scale paired audio-text data rather than 28 utterances.

### 2.4 LLM (`Qwen3.5-0.8B`) ↔ TTS (`microsoft/speecht5_tts` `d=768` + `HiFi-GAN`)
- **Pathway 1 (`Qwen3.5` L20 `1024` ↔ `SpeechT5` Encoder L6 `768`):** `tts → qwen` Procrustes `CKA = 0.3207`, `qwen → tts` Ridge `CKA = 0.2053`.
- **LLM-Donor `R-GDN-4D` Coprocessor spliced into `SpeechT5` TTS Encoder L6 (`N=8` synthesized utterances, round-trip `whisper-base` WER):**
  - Stock `SpeechT5 + HiFi-GAN`: **`16.67%`** round-trip WER
  - `zero_skip` L6 knockout: **`186.46%`** WER (`Mel L1 = 0.5901`)
  - **`Qwen3.5-0.8B`-Donor `R-GDN-4D` Coprocessor (`alpha = 0.10`):** **`13.54%` round-trip WER (`-3.13` pp!)**, `Mel L1 = 0.2958` (e.g., recovering *"amidst the tents"* where stock SpeechT5 garbled *"in incidents"* — small `N=8` proof-of-concept).

---

## 3. Vision Encoders (`DINOv2` ↔ `ViT-Base`) & Image Generation (`segmind/tiny-sd`)

Receipt: [`proofs/vision_and_imagegen_universality_receipt.json`](proofs/vision_and_imagegen_universality_receipt.json) (`sha256=c2db2d08943ed5a4`).

### 3.1 Cross-Family Vision Encoders on Real `CIFAR-10` (`200` balanced train / `120` balanced test)
- **Native linear probes:** `DINOv2-Small (384)` = `93.3%`, `DINOv2-Base (768)` = `95.8%`, `ViT-Base (768, ImageNet-21k supervised)` = `91.7%`.
- **Vision Pathway 1 (Zero-Shot Cross-Family & Large↔Small 10-Class Probe Transfer):**
  - `DINOv2-Small (384)` → `ViT-Base (768)`: Rand `11.7%` → **Procrustes `90.0%` (`CKA 0.829`)** / Ridge `90.8%` (vs Oracle `91.7%`).
  - `ViT-Base (768)` → `DINOv2-Small (384)` *(Large→Small cross-family)*: Rand `11.7%` → **Procrustes `90.0%` (`CKA 0.805`)** > Ridge `88.3%`.
  - `ViT-Base (768)` → `DINOv2-Base (768)`: Rand `10.0%` → **Procrustes `90.8%` (`CKA 0.838`)** / Ridge `90.8%`.
  - **`DINOv2-Base (768)` → `DINOv2-Small (384)` *(Large→Small improving the smaller model!)*:** Native `DINOv2-Small` `93.3%` → **Procrustes `94.2%` (`+0.9` pp)** → **Whitened Ridge `96.7%` (`+3.4` pp over native `DINOv2-Small` and `+0.9` pp over `DINOv2-Base`!)**.
- **Vision Pathway 2 & 3 (`DINOv2-Small` L9 MLP replacement, 3 seeds):** `zero_skip` knockout collapses `93.3% → 35.0%` (`R² = -0.75`); Ridge `91.7%`, backprop GELU `90.8%`, backprop-free **`AsymEP-PhaseRot` = `73.9%`** (`+38.9` pp recovery over knockout; DEQ Resolvent `29.2%`).
- **Vision Pathway 4 (Larger Different-Family Donor `ViT-Base` → `DINOv2-Small`):**
  - Native `DINOv2-Small`: `93.3%`
  - **Standalone Distilled `R-GDN-4D` Coprocessor (zero `ViT-Base` at test time):** **`94.2%` (`+0.9` pp)**
  - **Live `ViT-Base` Donor Fusion:** **`96.7%` (`+3.4` pp, beating all three individual vision backbones!)**

### 3.2 Image Generation Diffusion UNet (`segmind/tiny-sd`, 10-Step DDIM, 256×256)
- **B1 — Cross-Modal LLM (`Qwen3.5-0.8B` `1024`) → Diffusion CLIP Text Conditioning (`768`):**
  - Live 10-step DDIM denoising from identical noise `z_T`: `Random Orthogonal` `latent_cos = 0.1006`, `RGB PSNR = 8.72 dB` vs **`Qwen3.5 → CLIP` Bridged Conditioning**: `latent_cos = 0.1399`, **`RGB PSNR = 10.75 dB` (`+2.03 dB`)**.
- **B2 — Live Oscillator Replacement of UNet Deepest Bottleneck (`down_blocks[2]`, `dim = 1280`):**
  - `zero_skip` bottleneck FFN knockout: `latent_cos = 0.6532`, `PSNR = 14.19 dB` → Backprop-free **`AsymEP-PhaseRot` FFN**: **`latent_cos = 0.6855`, `PSNR = 14.56 dB`**.
  - `zero_skip` bottleneck spatial `attn1` knockout: `latent_cos = 0.6712`, `PSNR = 14.32 dB` → **Bidirectional `R-GDN-4D` spatial `attn1`**: **`latent_cos = 0.8083` (`+0.137`), `PSNR = 16.54 dB` (`+2.22 dB`)** trained on only 6 denoising trajectories!

---

## 4. Consolidated Cross-Modality Synthesis

| Modality | Pathway 1 (Cross-Family Procrustes) | Pathway 2/3 (Backprop-Free AsymEP) | Phase 5 / Pathway 4 (`R-GDN-4D` / `D-LinOSS` / Hybrid) |
|---|---|---|---|
| **Text LLMs** (`Qwen3.5`, `Llama-3.2`, `Nemotron-4B`) | **`63.9%–80.6%`** lifting (`p < 0.001`), `44.4%` `B→A` `Del35`, `30×–83×` block-sandwich PPL vs rand | `phase_rot` #1 (`R² = +0.405`), trails backprop MLP on WT2; `bipartite_sl` exact (`-0.0096` ΔPPL) | `R-GDN-4D` #1 on $S_5$ (`43.4%`), `G3/G4` **`100%` at `L=4096`**, `H3` `90%` `S7b_v2` / `100%` `S6_v2` / `71.9%` `S5_v2` (`100%` ret) |
| **Audio & Speech** (`Whisper`, `Wav2Vec2`, `LibriSpeech`) | **`71.7% == 71.7%`** `tiny→base` oracle; `wav2vec2→tiny` cos `0.478`; `Qwen→Whisper` cos `0.379` | `phase_rot` `R² = +0.637`, **`70.0%`** probe (vs `23.3%` knockout); full Whisper L2 MLP needs L3 tuning | Raw-mel standalone **`D-LinOSS 72.8%`** (2× GDN); live `R-GDN-4D` L2 `self_attn` **`13.41%` WER** (vs `98.4%` knockout); `Qwen`-donor cop **`11.76%`** `test.other` |
| **TTS** (`Qwen3.5 → SpeechT5 + HiFi-GAN`) | `CKA = 0.321` (`TTS→Qwen`) / `0.205` (`Qwen→TTS`) | — | **`Qwen`-donor `R-GDN-4D` cop: `16.67% → 13.54%`** round-trip WER (`N=8`, vs `186.5%` knockout) |
| **Vision** (`DINOv2-S/B`, `ViT-Base`, `CIFAR-10`) | **`90.0%–96.7%`** zero-shot cross-family & large→small (`DINOv2-B→S` **`96.7%`** > native `93.3%`!) | `AsymEP-PhaseRot` **`73.9%`** (vs `35.0%` knockout, `90.8%` GELU) | `ViT-Base` donor → `DINOv2-S`: standalone **`R-GDN-4D` cop `94.2%`** (`+0.9` pp), live fusion **`96.7%`** (`+3.4` pp) |
| **Image Gen** (`segmind/tiny-sd` DDIM + `Qwen3.5`) | `Qwen3.5 → CLIP` live DDIM **`+2.03 dB`** PSNR over RandOrth | Bottleneck `AsymEP-PhaseRot` FFN recovers over knockout (`14.19 → 14.56 dB`) | Bottleneck **`R-GDN-4D` `attn1`**: `cos 0.671 →` **`0.808`**, `PSNR 14.32 →` **`16.54 dB`** |
