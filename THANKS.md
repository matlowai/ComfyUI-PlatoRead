# Acknowledgements & Prior Art (`THANKS.md`)

`ComfyUI-PlatoRead` builds directly on open-source MiniMax-H3 research, engineering documentation, and core ComfyUI architecture from the community.

---

## Alisson Anjos (`alisson-anjos` / Hugging Face `Alissonerdx`)

- **[`alisson-anjos/ComfyUI-H3-Text-Encoders`](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders)** & **[`HF: Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3)**
  - Forward Plato's Key & `pk_lora` / `pk_lora_vision` adapters for MiniMax-H3, `docs/ENGINEERING_NOTES.md` (anisotropic outlier channels in `Qwen3-VL-32B` Layer 50, closed-form Ridge vs Procrustes, variance-restored Ridge), `docs/PK_LORA.md` (Token-0 attention sink & visual outlier filtering), `CHAR_OVERLAP_V6.md` (shifted-mean FP64 covariance & simulated quantization-noise `λ` selection), and zero-`transformers` ComfyUI loader patterns.
- **[`alisson-anjos/TARA-H3`](https://github.com/alisson-anjos/TARA-H3)**
  - Temporally Aligned Reference Attention for MiniMax-H3, late-block `V`-only interventions (`Blocks 24..42`), analysis-only (`no_grad`) closed-loop step feedback, pure-latent backdrop isolation, and CodecOPSD reference token pruning.
- **[`HF: Alissonerdx/PlatosKey-H3-Calibration-Dataset`](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset)**, **[`alisson-anjos/SuperSAM`](https://github.com/alisson-anjos/SuperSAM)**, and **[`alisson-anjos/LatentFlow`](https://github.com/alisson-anjos/LatentFlow)**.

---

## Foundational Research & Open Ecosystem

- **Stanford Hazy Research — [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (`2026-11-25`):** Closed-form cross-model representation alignment that inspired our Reverse Plato (`PlatoRead`) bridge.
- **Huh et al. — *The Platonic Representation Hypothesis* (ICML 2024).**
- **Wen et al. — *Hard Prompts Made Easy* (PEZ, NeurIPS 2023):** Straight-through discrete prompt optimization used in Stage 1C v2.
- **Comfy-Org (`comfyanonymous/ComfyUI`):** Native `MiniMaxH3Model` patch hooks (`("double_block", i)`), `MiniMaxH3VideoVAE`, and `Llama2_` + `FixedKV` interleaved MRoPE + DeepStack implementation that let `ComfyUI-PlatoRead` run with zero extra dependencies.
- **MiniMax (`MiniMax-H3`)**, **Qwen (`Qwen3-VL-32B-Instruct`, `Qwen4-35B-A3B`)**, and **`kohya-ss/musubi-tuner`**.

---

## Companion `MATLOWAI` Repositories & Spaces

- **Pretrained Bridge Weights:** [`MATLOWAI/PlatoRead-H3` (Hugging Face)](https://huggingface.co/MATLOWAI/PlatoRead-H3)
- **Interactive Video Showcase Space:** [`MATLOWAI/PlatoRead`](https://huggingface.co/spaces/MATLOWAI/PlatoRead)
- **Full Research & Training Scripts:** [`matlowai/PlatoRead-H3`](https://github.com/matlowai/PlatoRead-H3)
- **Companion H3 Mechanistic Atlas:** [`MATLOWAI/turbo-shrink`](https://huggingface.co/spaces/MATLOWAI/turbo-shrink)
