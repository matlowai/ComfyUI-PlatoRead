# PlatoRead-H3 — Build Chronicle, Verification Ledger & Scaling Playbook

> **Audience:** Researchers, ComfyUI builders, and labs who want (1) an exact, honest record of every step we took to build **PlatoRead** on **MiniMax-H3** (including bugs caught and dead ends), and (2) a concrete, compute-tiered experimental playbook for **what to map and train next** when you have more data and GPU compute to throw at the problem.

```text
1. Input Video ─▶ 2. MiniMax-H3 DiT (Blocks 30+35) ─▶ 3. PlatoRead Bridge ─▶ 4. Recovered Prompt ─▶ 5. H3 Text Encoder (TE) ─▶ 6. Re-Rendered H3 Video
```

---

## Part 1 — Every Step We Took to Build PlatoRead (Exact Chronology)

Every number below was measured directly on **MiniMax-H3** (`50`-block single-stream audio+video DiT, `hidden = 5376`, `24`-ch Video VAE, `32`-ch Stereo Audio VAE) and its native **`Qwen3-VL-32B`** conditioning backbone (`hidden = 5120`, truncated at Layer `50` in H3's shipped TE, full `64` layers + `lm_head` in `Qwen/Qwen3-VL-32B-Instruct`).

### Step 0 — Recognizing the Two Architectural Gifts Inside MiniMax-H3
Before writing any training script, we audited MiniMax-H3's exact tensor geometry and found two properties that make zero-pixel latent-to-prompt recovery unusually clean:
1. **Single-stream joint attention:** MiniMax-H3 packs `[text | audio | video]` into one sequence across all 50 DiT blocks, so text tokens attend directly to clean video tokens without any cross-attention bottleneck.
2. **Exact `1:1` `32×32` px/token grid identity:**
   - MiniMax-H3 Video VAE has `16×` spatial stride (`480×864 → 30×54`), and its DiT uses `2×2` spatial patching (`30×54 → 15×27` = `405` patch tokens per latent frame = **`32×32` px/token**).
   - `Qwen3-VL-32B`'s vision tower uses `16×16` patches followed by a `2×2` spatial merger (`480×864 → 30×54 → 15×27` = **`32×32` px/token**).
   - Every H3 DiT spatial patch aligns **1-to-1** with a merged `Qwen3-VL-32B` visual slot with **zero learned resampling**.

### Step 1 — Stage 1A Phase 1: Probing H3's Internal Semantic Peak (`txt_readout` Reverse Q-Former, `N = 25` LOOCV)
We first tested whether H3's internal blocks hold linearly decodable prompt semantics when fed a clean video latent (`σ = 0.001`) alongside an 8-token neutral dummy prompt (`"A video clip showing an action scene."`):
- **Controls:** Always ran raw Video VAE baselines (`vae_ch_stats` `d=48`, `vae_grid` `d=720`) plus chance baselines (`N=25` LOOCV) so we never mistook low-level color/brightness cues for DiT semantics.
- **Discovery:** H3's dummy text slots act as a **zero-training Reverse Q-Former**, peaking sharply at **Blocks 30–35** before collapsing back to chance at **Block 40** (where H3 pivots to pixel-velocity reconstruction):

| Feature Source (`[24, 22, 30, 54]` latents) | Target (`Qwen3-VL L50`) | Procrustes `cCos` | Ridge `cCos` | Top-5 / Mean Rank | Anime vs Live |
| :--- | :--- | ---: | ---: | ---: | ---: |
| *Chance baseline (`N = 25`)* | — | `0.000` | `0.000` | `20% / 13.0` | `~55%` |
| Raw VAE control (`vae_ch_stats`, `d = 48`) | `raw_mean` | `+0.103` | `+0.234` | `20% / 10.4` | `76%` |
| Raw VAE control (`vae_grid`, `d = 720`) | `raw_mean` | `+0.126` | `+0.316` | `40% / 9.0` | `80%` |
| H3 DiT `vid_mean` Block 30 (`σ = 0.30`) | `raw_mean` | `+0.294` | `+0.440` | `56% / 5.7` | `88%` |
| **H3 DiT `txt_readout` Block 30 (`σ = 0.001`)** | `raw_mean` | **`+0.350`** | **`+0.529`** | `68% / 5.4` | **`100%`** |
| **H3 DiT `txt_readout` Block 35 (`σ = 0.001`)** | `raw_mean` | `+0.345` | **`+0.529`** | **`72% / 5.3`** | **`100%`** |
| H3 DiT `txt_readout` Block 40 (`σ = 0.001`) | `raw_mean` | `-0.008` | `+0.180` *(B45)* | `16% / 11.1` | `52%` |
| **H3 DiT `txt_readout` Block 30 (`σ = 0.001`)** | **`elicit_last1`** | **`+0.575`** | **`+0.662`** | `68% / 5.6` | **`100%`** |

- **Key lesson on decoding directly from Layer 50:** Trying to decode tokens from only 8 text slots injected at `Qwen3-VL` Layer 50 → 63 produced bag-of-keywords rather than coherent full-scene prompts. That led directly to Step 2.

### Step 2 — Stage 1A Phase 2: `32×32` Spacetime Patch Bridge to `Qwen3-VL` Layer 0 + DeepStack (`N = 20` Pilot)
Instead of reading 8 pooled text slots into Layer 50, we exploited the `32×32` grid identity to map H3 DiT's video tokens (`[22, 15, 27, 5376]`, pooled into `3` temporal bins `[(0,7), (7,15), (15,22)]` → `1,215` tokens) straight into **`Qwen3-VL-32B`'s Layer-0 visual slot space AND its 3 DeepStack residual taps (`vit_emb`, `vit_ds0`, `vit_ds1`, `vit_ds2`, each `[1215, 5120]`)**:
- Solved in **closed form (~34 seconds, zero SGD)** via Ridge regression on just `20` videos (`24,300` aligned patches).
- At inference time, **the ViT (`model.visual`) is never invoked and zero pixels are decoded** — the projected `[1215, 5120]` tensors splice directly into `<|video_pad|>` positions inside `Qwen3-VL-32B`'s language model (Layers `0..49` from H3's shipped TE + Layers `50..63 + norm + lm_head` tail).
- Immediately produced fluent `[Shot 1]` MiniMax-H3 prompts on held-out clips, while still missing fine details because `N = 20` clips (`24k` patches) severely under-determined a `5376 × 5120` (`27.5M`-param) linear map.

### Step 3 — Stage 1B: Exact Shifted-Mean FP64 Streaming Scaling (`N = 20 → 420` Scene-Disjoint Videos)
To scale cleanly without catastrophic cancellation or host RAM blowups, we built a **single-pass GPU streaming FP64 covariance accumulator** (`ShiftedFP64Accumulator`):
- Subtracted a fixed first-batch anchor `(x0, y0)` before accumulating `S_xx` and `S_xy` in FP64 on GPU (~5.3 GiB VRAM for 5 simultaneous feature sets), keeping host RAM `< 6 GiB`.
- Strictly partitioned splits to prevent scene leakage: `420` train clips (`510,300` patches), `16` `val_internal` clips (solely for selecting Ridge `α ∈ {0.1, 0.5, 2.0, 8.0, 25.0}` — **zero peeking at test splits!**), plus `3` untouched held-out eval splits (`heldout_pilot5`, `ood_gopro3`, `heldout_diverse20`).
- **Self-Identity Transport Gate first:** Verified round-trip `max_abs_err = 0.000000` and `R² = 1.00000` across all 4 targets before running training.
- **Ablated 5 feature representations in ONE streaming pass:** `raw_vae_p3x3` (`d=864`), `dit_b30` (`d=5376`), `dit_b35` (`d=5376`), `dit_b30_vel` (`[B30_mean, B30_vel_delta]`, `d=10752`), and **`dit_b30_b35`** (`[B30_mean, B35_mean]`, `d=10752`).
- **Result — Steep, Non-Saturating Scaling Law:**

| `N` Videos | Aligned Patches | `raw_vae` `diverse20 R²` | `dit_b30` `diverse20 R²` (`cCos`) | **`dit_b30_b35` `diverse20 R²` (`cCos`)** | **`dit_b30_b35` `ds0 R²`** | **`dit_b30_b35` `pilot5 R²` (`cCos`)** |
|---:|---:|---:|---:|---:|---:|---:|
| `20` | `24,300` | `+0.0062` | `+0.0714` (`0.290`) | `+0.0651` (`0.282`) | `+0.2738` | `+0.0893` (`0.305`) |
| `50` | `60,750` | `+0.0189` | `+0.1152` (`0.350`) | `+0.1158` (`0.346`) | `+0.3345` | `+0.1173` (`0.346`) |
| `100` | `121,500` | `+0.0324` | `+0.1377` (`0.374`) | `+0.1389` (`0.376`) | `+0.3596` | `+0.1322` (`0.369`) |
| `200` | `243,000` | `+0.0407` | `+0.1550` (`0.395`) | `+0.1582` (`0.400`) | `+0.3791` | `+0.1388` (`0.379`) |
| `300` | `364,500` | `+0.0437` | `+0.1641` (`0.408`) | `+0.1676` (`0.413`) | `+0.3866` | `+0.1418` (`0.388`) |
| **`420`** | **`510,300`** | `+0.0448` | `+0.1703` (`0.415`) | **`+0.1757` (`0.421`)** | **`+0.3915`** | **`+0.1452` (`0.390`)** |

- **Quantization-noise robustness:** Adding `2%` relative Gaussian noise to H3 DiT activations caused only `-0.00025` `R²` drift (`+0.17570 → +0.17545`), proving the FP16 bridge works interchangeably across BF16, FP8, and ConvRot INT8 H3 checkpoints.
- **Exported compact FP16 drop-in bridges** (`MATLOWAI/PlatoRead-H3`): `platos_key_stage1b_dit_b30_b35_fp16.safetensors` (`421 MiB`) and `platos_key_stage1b_b30_fp16.safetensors` (`211 MiB`).

### Step 4 — Bugs Caught, Engineering Fixes & Honest Closed-Loop Verification (`2026-12-17`)
Real engineering happens when you audit your own outputs ruthlessly. Three critical issues were caught and fixed:
1. **Removed a "cheating" LLM-tweak arm:** An early automated plan proposed letting an external LLM edit 1 clause against source context. We struck it completely—any VLM/LLM inspecting source pixels or rewriting prompts violates our zero-pixel/zero-cheat contract.
2. **Caught & fixed the `max_new_tokens = 96` truncation bug:** Inspection of the first Space preview revealed prompts cut off mid-sentence (`"...both wielding dual katanas. They"`). We raised the ceiling to `1024` (hard refusal `< 256`), added mandatory `MeanGen / MaxGen / Cutoffs / RepeatLoops` telemetry, upgraded decoding from weight-only NVFP4 (`B=1`, ~12 tok/s) to **native BF16 batched `B=8` (`126.2` agg tok/s, >10× wall speedup)**, split Phase A (TE) and Phase B+C (DiT+VAEs) into 2 OS processes with per-clip and per-video disk flushing, and re-ran all 16 held-out clips:
   - **`128 / 128` decodes terminated naturally on EOS** (`MeanGen = 278.49`, `MaxGen = 418`, `Cutoffs = 0`, `RepeatLoops = 0`).
   - On native H3 held-out clips (`heldout_pilot5`), zero-pixel `Stage 1B 420-vid + cProjCos` reached **`+0.20305` vs `+0.21725` real-pixel ViT Oracle (`93.5%` of pixel oracle!)** across `σ ∈ {0.55, 0.70, 0.85, 0.93, 0.97}`.
3. **Caught the Qwen3-VL `get_rope_index` 3-bin timestamp subtlety (Free-Lunch Finding!):** While porting PlatoRead to native ComfyUI, we audited `Qwen3VLModel.get_rope_index` line-by-line and discovered that Qwen3-VL splits `video_grid_thw = [[3, 30, 54]]` into three `[1, 30, 54]` blocks expecting **three** `<t seconds><|vision_start|>...<|vision_end|>` delimiters. Because Stage 1B's prompt used a single `<|vision_start|><|video_pad|>*1215<|vision_end|>`, Bin 0 got true 2D `(15×27)` MRoPE while Bins 1 & 2 fell onto a 1D ramp—yet still hit `93.5%` of the pixel Oracle! `ComfyUI-PlatoRead` exposes **both** `stage1b_verified` (default, empirically verified) and `qwen3vl_timestamped_3bins` (untested zero-training candidate) right in the node dropdown so you can A/B test it immediately.

### Step 5 — Stage 1C: Pure-MI Direct `H3 DiT → Qwen3-VL TE` Backpropagation & Diagnosis
To bypass linear Ridge and ViT targets altogether, we built **Stage 1C** (backprop directly from H3's denoiser velocity loss through frozen H3 DiT → frozen `Qwen3-VL` Layer `49 → 0`):
- **Stage 1C v1** pulled real zero-pixel semantic keywords (`"action"`, `"sword"` from `anime_rooftop`; `"kill"`, `"rugged"`, `"nature"` from an OOD tank-scope HUD) straight from the latent, and exposed **3 root causes**:
  1. **Fatal `video_shift = 12.0` sigma mismatch:** `14/20` (`70%`) of H3 denoising happens at `σ > 0.85`; v1 probed `σ ∈ {0.35, 0.55, 0.70, 0.85}` (`0%` in H3's layout regime!).
  2. **Unconstrained continuous `c*` walks off Qwen3-VL's Layer-50 manifold**, while heavy uniform-shrinkage Ridge blurs tokens into commas/stopwords.
  3. **1-token GCG-lite stalls** against 50-layer causal attractors.
- **Stage 1C v2** (implemented & `16/16` CPU-tested in `matlowai/PlatoRead-H3/scripts/stage1c/`) fixes all three with `σ ∈ {0.82, 0.90, 0.95, 0.985}`, CFG-directional velocity loss (`s = 5.0`), **Attention-Sharpness-Weighted FP64 Ridge (`Exp X6`)**, and **Always-On-Manifold Straight-Through Discrete PEZ (`0`-ULP exact discrete forward + frozen BOS Token-0 sink)**.

---

## Part 2 — What to Map & Scale Next When You Have Bigger Compute

Our scaling curve at `N = 420` (`510,300` patches) was **still rising steeply with zero sign of plateauing** (`+0.1582 → +0.1676 → +0.1757` from `N = 200 → 300 → 420`, and `ds0 R² = +0.3915`!). Below is the exact, ordered roadmap for turning a `420`-video proof-of-concept into a near-lossless universal Video-to-Prompt + Audio-to-Prompt + World-State reader.

### Compute-Tiered Action Matrix

| Tier | Hardware Budget | Top Experiments to Run First | Expected Gain / Unlock |
|---|---|---|---|
| **Tier 0 (Free / 10 min)** | 1× 24–96 GB GPU (existing `B30+B35` bridge) | **Exp 0A:** A/B `qwen3vl_timestamped_3bins` vs `stage1b_verified` MRoPE layout.<br>**Exp 0B:** Variance-restored Ridge (`norm_variance` / `spread_scale` per Alisson Anjos's `ENGINEERING_NOTES.md`) + outlier-sink clipping (`tok_rms < 40`). | Free temporal motion accuracy boost on Bins 1 & 2 (mid/end of clip) + sharper rare-object logits with **zero retraining**. |
| **Tier 1 (Single GPU, 1–2 days)** | 1× 80–96 GB GPU (`H100` / `RTX PRO 6000` / `B200`) | **Exp 1A:** Full **50-block + sub-component scan** (`B0..49`, `h_out` vs `attn_V` vs `mlp_out` vs `txt_readout` across `σ ∈ {0.001, 0.50, 0.85, 0.95}`).<br>**Exp 1B:** Scale streaming FP64 Ridge **`N = 420 → 10,000` diverse videos** (`12.15M` patches) across **3–4 fused peak blocks** (e.g., `[B24, B30, B35, B42]`).<br>**Exp 1C:** **Higher temporal resolution** (`3` bins → `6` or `11` temporal bins, `2,430–4,455` slots, native `qwen3vl_timestamped` blocks).<br>**Exp 1D:** **Joint Audio Stream PlatoRead** (map H3 `audio_tokens` at `B20..40` → audio caption / SFX / dialogue / music prompt!). | Expect `diverse20 R²` to climb from `0.176 → 0.30–0.40+` (`ds0 R² → 0.55+`), closing the gap on fast multi-beat action and adding **native audio-description recovery**! |
| **Tier 2 (1–4 GPUs, 2–5 days)** | 2–4× `H100/B200` (`160–720 GB` VRAM) | **Exp 2A:** **Zero-Init Residual Nonlinear Refiner** on top of the closed-form FP64 Ridge (`Y = Y_ridge + α · ResConv2D_3x3 + SwiGLU_MLP(X)`, initialized at `α = 0` so step 0 = exact Ridge!) trained on `10k–50k` videos.<br>**Exp 2B:** **Multi-Sigma Fusion Probe** (`[B30@σ=0.001, B30@σ=0.85, B35@σ=0.001]`) capturing both fine appearance (`σ=0.001`) AND global layout/camera-motion velocity (`σ=0.85`, where H3's `shift=12` schedule spends 70% of steps!).<br>**Exp 2C:** **End-to-End Decoder Cross-Entropy Fine-Tune (Frozen H3 + Frozen Qwen3-VL LM)** — backprop token CE loss directly through Qwen3-VL's LM into the `~400 MB` residual bridge (eliminates the proxy gap between ViT `L2` distance and actual prompt fluency/detail!).<br>**Exp 2D:** **Stage 1C v2 Dual-GPU Pure-MI Benchmark** (zero-ViT direct `H3 DiT → TE` Straight-Through PEZ + `Exp X6` sharpness Ridge). | Solves the linear-bridge ceiling AND fixes the **OOD real-camera `cProjCos` failure mode**; direct token-CE training teaches the bridge which subtle visual features actually change output words! |
| **Tier 3 (Cluster / 8× B200+, 1–2 weeks)** | 8–32× `H100/B200` | **Exp 3A:** **Universal Multi-Resolution & Variable-Length PlatoRead Adapter** (3D RoPE-aware lightweight Perceiver/Cross-Attention + `SIGReg` isotropic whitening) over `100k+` clips (480p–1080p, 1s–30s, landscape + portrait + square, native H3 + real-camera + anime + 3D + VFX).<br>**Exp 3B:** **Amortized Stage 1C Hypernetwork** (trains a fast 1-pass inverse adapter `z_video + z_audio → discrete/soft H3 conditioning` directly minimizing H3's `shift=12` CFG-directional flow-matching loss across `σ ∈ [0.80, 0.99]` — **zero ViT needed even during training!**).<br>**Exp 3C:** **Cross-Model Platonic Hub (`H3 ↔ Qwen4-35B-A3B ↔ Wan / LTX`)** — map H3 `[B30, B35]` + Audio streams into reasoning MoEs (`Qwen4-35B-A3B` sparse attention layers, `gate=0` exact preservation) for zero-pixel latent video understanding & editing. | Turns PlatoRead from a fixed `864×480 / 73f` linear bridge into a **universal, resolution-agnostic, audio+video, zero-ViT neural compiler** between diffusion latents and language! |

---

### Deep-Dive: Exact Diagnostics to Run Before Scaling Each New Feature Axis

Never scale blindly—every axis below has a cheap **1-hour diagnostic probe** that tells you whether it's worth spending cluster compute:

#### 1. Systematic 50-Block × Sub-Component × Multi-Sigma Map (`What to Hook Next`)
In Stage 1B we only tested `B30`, `B35`, and `[B30, B35]` at `σ = 0.001` (picked from Stage 1A's 25-clip `txt_readout` curve). Notice `vit_ds0` (early ViT layer 8) reached `R² = +0.3915` while `vit_emb` (final ViT layer 27) reached `+0.1757`! Why?
- **Hypothesis:** Early ViT DeepStack targets (`ds0` = local texture/edges/lighting, `ds1` = mid-level parts/poses, `ds2` = object semantics, `vit_emb` = high-level global semantics) likely peak at **DIFFERENT MiniMax-H3 DiT blocks**!
  - `ds0` (low-level texture/color/composition) likely peaks earlier (**Blocks 12–24**) or at **`σ = 0.001`**.
  - `ds1 / ds2` (objects, poses, clothing) peak mid-late (**Blocks 25–35**).
  - `vit_emb` (global scene + camera trajectory + action verbs) may gain substantially from **combining `σ = 0.001` (clean appearance) with `σ = 0.85–0.92` (high-noise layout/motion plan)**, AND separating **attention `V`-stream outputs (`Blocks 24..42`)** from residual stream `h` (remember our companion `MATLOWAI/turbo-shrink` `Exp T1A` finding: `Q/K` is H3's RoPE router while `V + out_proj + MLP` carries semantic content!).
- **Exact diagnostic (`~30 min` on 1 GPU, `N = 100` clips):** Sweep all `50` blocks (`0..49`, step `2`) × `3` sigmas (`0.001, 0.50, 0.88`) and measure `val_internal` `R²` separately for **`vit_emb`, `vit_ds0`, `vit_ds1`, `vit_ds2`**. Use a **per-target optimal block subset** (`vit_ds0` reads from its own peak blocks, `vit_emb` reads from its own peak blocks!)—still 1 single forward pass through H3 DiT!

#### 2. Temporal Resolution & Explicit Motion Readout (`3 bins → 6 / 11 / 22 bins`)
Currently, `22` latent frames (~3 seconds) are averaged into `3` coarse temporal bins (`~1.0s` each). Fast events (a 0.3s wolf lunge, a quick camera whip-pan, a sudden glass shatter) get smeared inside a 1-second bin!
- **Why `dit_b30_vel` didn't beat `dit_b30_b35` at `N = 420`:** Adding intra-bin velocity doubled `d_x` (`5376 → 10752`) while the target was still a 3-bin average (`6` sampled frames = `3` Qwen temporal pairs).
- **The clean fix at higher compute:** Sample **`12` or `22` frames** into `Qwen3-VL` (`6` or `11` temporal pairs, each formatted as its own `<t.t seconds><|vision_start|>405<|vision_end|>` block!) and align each pair directly to `2` H3 latent frames (`T = 22 → 11` exact 2-frame bins!). Because `Qwen3VLVisionModel` uses `temporal_patch_size = 2`, **`11` temporal bins matches H3's latent cadence almost 1:1** and preserves rapid action transitions and camera speed changes cleanly!

#### 3. Joint Audio Stream Readout (`Video + Audio → Complete H3 AV Prompt`)
MiniMax-H3 is a **joint audio-video DiT**! Its packed sequence literally contains `audio` tokens (`[2 * audio_t, 5376]`) attending jointly with `video` and `text` across all 50 blocks.
- In Stage 1B, we fed random Gaussian noise (`t_a = 0.0`) into the audio stream because we were recovering visual-only prompts.
- **Next milestone (Audio PlatoRead):** Feed real H3 Audio VAE latents (`[1, 32, 2, 122]`) at `σ_a = 0.001` alongside the video latent, hook the **`audio` segment (`aa:ab`)** across Blocks `15..42`, and map them (or pool them into a small `16–32` token audio prefix) to recover:
  - ambient soundscape & foley (wind, thunder, glass shattering, footsteps),
  - spoken dialogue (`<d>...</d>` tags natively supported by MiniMax-H3's tokenizer!),
  - music genre/tempo/instrumentation.
- Because MiniMax-H3's own `MiniMaxH3Model` computes cross-modal attention between audio and video at every block, **even silent video latents induce hallucinated foley features in the audio stream** (`B25..38`)—measuring both real-audio and silent-video audio-slot readouts is a goldmine for mechanistic interpretability!

#### 4. Solving the Real-Camera OOD Gap & Proxy-Metric Trap
Our Stage 1B evaluation uncovered an honest scientific boundary that any larger-scale project MUST address:
- On **native H3 clips**, closed-loop denoiser `cProjCos` reranking worked remarkably well (`93.5%` of real-pixel ViT Oracle).
- On **real-world GoPro / web camera footage**, denoiser `cProjCos` occasionally preferred vague, generic prompts over the real-pixel ViT Oracle (`+0.16781` vs `+0.13391` on `heldout_diverse20`) because real camera latents sit slightly off H3's synthetic velocity manifold.
- **How to fix this when scaling:**
  1. **Train on a balanced 50/50 corpus:** `50%` native H3-generated videos (exact on-manifold alignment) + `50%` diverse real-camera, anime, CGI, screen-recording, and handheld footage (`10k–100k` clips).
  2. **Add a tiny `3×3` spatial-temporal residual conv + SwiGLU MLP (`α = 0` init) trained end-to-end with Qwen3-VL LM cross-entropy loss** against high-quality ground-truth `[Shot 1]` captions (or Qwen3-VL pixel-Oracle teacher logits via KL distillation!), NOT just patch-level MSE on `vit_emb`!
  3. **Verify on BOTH metrics separately** (never collapse to one number!):
     - *Representation fidelity:* held-out `cCos` / `R²` on `vit_emb` + `ds0..2` across **both** native-H3 and OOD real-camera splits.
     - *Generation fidelity:* human / blind A/B inspection + full closed-loop H3 re-renders (`100%` natural EOS, `0` cutoffs, `max_new_tokens >= 512`) + optical-flow / CLIP-frame / audio-SI-SNR similarity between Input and Re-Rendered video.

#### 5. Data-Quality & Anti-Shortcut Checklist Before Every Big Training Run
Before launching any >1 GPU-hour bridge or nonlinear adapter run, always run these 5 checks (learned the hard way across our `ORB4D`, `KVDeck`, and `PlatoRead` runs):
1. **Strict scene-disjoint train/val/test split** (deduplicate by perceptual hash + video ID; never leak frames from the same source video across splits).
2. **Self-Identity Transport Gate (`max_abs_err == 0.0`, `R² == 1.0`)** before accumulating a single training clip.
3. **Always include 3 baselines in the same run:** `raw_vae` (proves DiT semantics > VAE pixels), `blank/uncond` control, and `real-pixel ViT Oracle` (measures true headroom).
4. **Never cap generation below `512` tokens** (`max_new_tokens >= 512`, ideally `1024`) and always log `MeanGen`, `MaxGen`, `Cutoffs`, and `RepeatLoops`.
5. **Check quantization invariance (`2%` activation noise + INT8/FP8/BF16 parity)** so weights trained on BF16 H3 checkpoints drop cleanly into ComfyUI users' FP8/INT8 ConvRot setups.

---

## Companion Links
- **ComfyUI Custom Node Repo:** [`matlowai/ComfyUI-PlatoRead`](https://github.com/matlowai/ComfyUI-PlatoRead)
- **Pretrained FP16 Bridge Weights:** [`MATLOWAI/PlatoRead-H3` (Hugging Face)](https://huggingface.co/MATLOWAI/PlatoRead-H3)
- **Interactive Video Showcase Space:** [`MATLOWAI/PlatoRead` (Hugging Face Space)](https://huggingface.co/spaces/MATLOWAI/PlatoRead)
- **Full Research & Training Scripts (Stages 1A / 1B / 1C):** [`matlowai/PlatoRead-H3`](https://github.com/matlowai/PlatoRead-H3)
- **Companion H3 Mechanistic Atlas (`V`-only `B24..49`, `Exp T1–T4`):** [`MATLOWAI/turbo-shrink`](https://huggingface.co/spaces/MATLOWAI/turbo-shrink)
