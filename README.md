# ComfyUI-PlatoRead

**Zero-Pixel Video-Latent-to-Prompt Recovery ("Reverse Plato") for MiniMax-H3 in ComfyUI**

[![HF Weights](https://img.shields.io/badge/🤗%20Bridge%20Weights-MATLOWAI%2FPlatoRead--H3-yellow)](https://huggingface.co/MATLOWAI/PlatoRead-H3)
[![Interactive Demo](https://img.shields.io/badge/🤗%20Interactive%20Demo-MATLOWAI%2FPlatoRead-blue)](https://huggingface.co/spaces/MATLOWAI/PlatoRead)
[![Research Code](https://img.shields.io/badge/GitHub-matlowai%2FPlatoRead--H3-black)](https://github.com/matlowai/PlatoRead-H3)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Feed a video (or a **zero-pixel MiniMax-H3 `LATENT`**) into **MiniMax-H3's DiT**, read out internal **Blocks 30 + 35** through our closed-form **PlatoRead** linear bridge (`421 MiB` FP16), and decode a full native MiniMax-H3 `[Shot 1]` prompt straight through ComfyUI's built-in `Qwen3-VL-32B` language model — **zero ViT vision tower, zero pixel decoding (on the `LATENT` path), and zero external pip dependencies beyond ComfyUI core!**

```text
1. Input Video / LATENT ─▶ 2. MiniMax-H3 DiT (Blocks 30+35, early exit!) ─▶ 3. PlatoRead Bridge (421 MiB) ─▶ 4. Qwen3-VL-32B LM (Zero ViT) ─▶ 5. Native [Shot 1] Prompt
```

> **Want to see real side-by-side Input vs. Re-Rendered Output videos and verbatim untruncated prompts first?**  
> Watch the live showcase at **[`https://huggingface.co/spaces/MATLOWAI/PlatoRead`](https://huggingface.co/spaces/MATLOWAI/PlatoRead)**.

> **Want to understand every step we took to build this—or how to train a much stronger version when you have bigger compute?**  
> Read **[`docs/ROADMAP_AND_SCALING_PLAYBOOK.md`](docs/ROADMAP_AND_SCALING_PLAYBOOK.md)**!

---

## Important Note Up Front: Standard 50-Layer H3 `CLIP` + 14-Layer Tail

ComfyUI's built-in MiniMax-H3 `CLIP` (`qwen3vl_32b_minimax_h3_*.safetensors`) is **truncated at Layer 50** (it has Layers `0..49`, with `final_norm = False` and `lm_head = False`), because MiniMax-H3's DiT only reads Layer 50 hidden states.

To decode text tokens without duplicating those 50 layers (~50 GB!):
- **`ComfyUI-PlatoRead` reuses your already-loaded 50-layer MiniMax-H3 `CLIP` directly** (works with BF16, FP8, INT8, or NVFP4 H3 TE!), and
- Pairs it with **`PlatoRead Qwen3-VL-32B Tail Loader (L50-63)`**, which loads **only the missing 14 layers (`50..63`) + final RMSNorm + `lm_head`** (`~12.6 GiB` BF16 or `~6.5 GiB` FP8) into a native ComfyUI `Llama2_` + `ModelPatcher` (with automatic ComfyUI VRAM offloading!).
- You can either point the Tail Loader directly at a local `Qwen/Qwen3-VL-32B-Instruct` Hugging Face folder (it only reads shards `11..14`, ignoring the rest!) **or** pack those 14 layers once into a single `.safetensors` file using the included [`tools/extract_qwen3vl_32b_tail.py`](tools/extract_qwen3vl_32b_tail.py).

---

## Installation

### 1. Clone into `ComfyUI/custom_nodes/`

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/matlowai/ComfyUI-PlatoRead.git
```

**Zero extra pip packages needed!** `ComfyUI-PlatoRead` uses only PyTorch, `safetensors`, and ComfyUI core (`comfy.ldm.minimax`, `comfy.text_encoders.llama`, `comfy.model_patcher`, `comfy.model_management`).

### 2. Download the PlatoRead FP16 Bridge Weights

Download from **[`MATLOWAI/PlatoRead-H3`](https://huggingface.co/MATLOWAI/PlatoRead-H3)** and place in `ComfyUI/models/platoread/`:

| File | Size | Hooked H3 Blocks | Recommended For |
|---|---:|---|---|
| **`platos_key_stage1b_dit_b30_b35_fp16.safetensors`** | `421 MiB` | `Blocks 30 + 35` | **Default / Best quality** (`93.5%` of real-pixel ViT Oracle `cProjCos` on native H3 clips) |
| `platos_key_stage1b_b30_fp16.safetensors` | `211 MiB` | `Block 30` only | Slightly faster early-exit (stops at Block 30, skipping 20 blocks) |

### 3. Provide the 14-Layer `Qwen3-VL-32B-Instruct` Tail (`layers 50..63 + norm + lm_head`)

Either:
- **Option A (No conversion needed):** Download only `model.safetensors.index.json` + shards `11, 12, 13, 14` of [`Qwen/Qwen3-VL-32B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) to a local folder and paste that folder path into `PlatoRead Qwen3-VL-32B Tail Loader` -> `custom_path`.
- **Option B (Compact single file in `ComfyUI/models/platoread/`):** Run the included extractor once (supports `bf16` ~12.6 GiB or `fp8_e4m3fn` ~6.5 GiB):
  ```bash
  python tools/extract_qwen3vl_32b_tail.py \
    --source /path/to/Qwen3-VL-32B-Instruct \
    --output /path/to/ComfyUI/models/platoread/qwen3vl_32b_tail_l50_63_fp8.safetensors \
    --dtype fp8_e4m3fn
  ```

---

## Nodes Included

All nodes appear under **`PlatoRead/MiniMax-H3`**:

1. **`PlatoRead Bridge Loader (H3)`** (`PlatoReadBridgeLoader`)
   - Loads a `.safetensors` bridge from `ComfyUI/models/platoread/` and auto-detects `B30+B35` (`10,752 → 5,120`) vs `B30` (`5,376 → 5,120`).
2. **`PlatoRead Qwen3-VL-32B Tail Loader (L50-63)`** (`PlatoReadQwen3VL32BTailLoader`)
   - Loads layers `50..63 + norm + lm_head` into ComfyUI's native `Llama2_` + `ModelPatcher` (`bf16`, `fp8_e4m3fn`, `fp16`, or `auto`).
3. **`PlatoRead Extract DiT Slots (H3)`** (`PlatoReadExtractSlots`)
   - Accepts **either** zero-pixel `LATENT` (directly from `VAEEncode` or a sampler — zero pixels decoded!) **or** raw `IMAGE` frames + H3 `VAE` (automatically center-crops/resizes to `864×480` and resamples to `73` frames).
   - Runs a single clean pass (`σ = 0.001`, `t_v = 0.999`, `t_a ≈ 0.0`) on a cloned H3 `MODEL`, hooks `("double_block", 30)` and `("double_block", 35)`, **early-exits immediately after Block 35** (skipping Blocks `36..49` + `FinalLayer`), pools `[T, H_p, W_p] → [3, 15, 27]`, and projects into `vit_emb` + DeepStack `ds0..ds2` (`1215 × 5120`).
4. **`PlatoRead Decode Prompt (Zero-ViT)`** (`PlatoReadDecodePrompt`)
   - Splices `PLATOREAD_SLOTS` straight into `<|video_pad|>` slots of ComfyUI's native `Qwen3-VL-32B` LM (`CLIP` layers `0..49` + `tail` layers `50..63` + `lm_head`), **never invoking `self.visual` (ViT)**.
   - Built-in safeguards: `max_new_tokens` floor `>= 256` (default `512`, up to `1024`), natural `<|im_end|>` EOS termination, automatic `[Shot 2]` trimming, 3×16-token exact repeat-loop guard, and full JSON telemetry (`n_generated_tokens`, `stop_reason`, `natural_eos`, `mrope_layout`, `zero_pixel_input`).
   - Supports both **`stage1b_verified`** (default; verified `128/128` natural EOS, `93.5%` ViT Oracle on native H3 clips) and **`qwen3vl_timestamped_3bins`** (native Qwen3-VL `<0.5s>/<1.5s>/<2.5s>` 3-block 2D MRoPE for experimental A/B testing).
5. **`PlatoRead Video -> Prompt (H3 All-in-One)`** (`PlatoReadVideoToPrompt`)
   - One-node drop-in wrapper combining Extract + Decode -> outputs `prompt`, `telemetry_json`, and `slots`.

### Example Workflow

Load [`workflows/platoread_video_to_prompt_and_rerender.json`](workflows/platoread_video_to_prompt_and_rerender.json) in ComfyUI for a ready-to-wire graph connecting `UNETLoader` (MiniMax-H3) + `CLIPLoader` (MiniMax-H3 TE) + `VAELoader` (MiniMax-H3 Video VAE) + `PlatoReadBridgeLoader` + `PlatoReadQwen3VL32BTailLoader` -> `PlatoReadVideoToPrompt` -> `CLIPTextEncode`.

---

## Verified CPU Unit Tests (Against Real ComfyUI Core)

You can verify exact Stage 1B math parity, real ComfyUI `MiniMaxH3Model` hook + early-exit behavior, real ComfyUI `Llama2_` split `head+tail` decoding (asserting `self.visual` raises if touched!), and workflow JSON validity on **CPU with zero GPU**:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/path/to/ComfyUI:/path/to/ComfyUI-PlatoRead/.. \
  pytest -v tests/test_comfyui_platoread_cpu.py
```

---

## Honest Limitations (Stage 1B Linear Bridge)

- Trained on `420` scene-disjoint videos (`510,300` patches) at `864×480`, `73` frames (`3` temporal bins): performs best on **native MiniMax-H3 videos** (`93.5%` of the real-pixel ViT Oracle's `cProjCos` on `heldout_pilot5`, `128/128` natural EOS).
- Arbitrary input resolutions/lengths are automatically resampled to the `[3, 15, 27]` slot grid (`1,215` tokens), so very long clips (`> 6s`) or extreme aspect ratios lose fine spatial/temporal detail.
- Out-of-distribution real-world camera footage (e.g., shaky GoPro POV) can occasionally drift on fine objects compared to a pixel ViT. See **[`docs/ROADMAP_AND_SCALING_PLAYBOOK.md`](docs/ROADMAP_AND_SCALING_PLAYBOOK.md)** for the exact scaling recipe (`N = 10k–100k`, 50-block per-target sweep, `11` temporal bins, Audio stream readout, and zero-init residual + LM cross-entropy fine-tuning) to close that gap!

---

## Credits & Citation

See [THANKS.md](THANKS.md) for dedicated acknowledgements—especially **Alisson Anjos** (`ComfyUI-H3-Text-Encoders` & `TARA-H3`), **Stanford Hazy Research** (*Plato's Key*), **MiniMax**, **Qwen**, and **Comfy-Org**.
