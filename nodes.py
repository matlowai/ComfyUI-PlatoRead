"""Native ComfyUI nodes for PlatoRead-H3 (Zero-Pixel Video-Latent-to-Prompt Recovery).

Architecture:
  1. `PlatoReadBridgeLoader`: loads a Stage 1B FP16 `.safetensors` bridge from
     `ComfyUI/models/platoread/` (auto-detects B30+B35 [10752->5120] vs B30 [5376->5120]).
  2. `PlatoReadQwen3VL32BTailLoader`: loads ONLY the missing 14-layer tail (`layers 50..63`,
     `norm`, `lm_head`) of `Qwen3-VL-32B-Instruct` into ComfyUI's native `Llama2_` +
     `ModelPatcher`, reusing the user's already-loaded 50-layer MiniMax-H3 `CLIP` with zero
     duplicated layers and zero ViT invocation!
  3. `PlatoReadExtractSlots`: runs a single clean forward pass (`sigma = 0.001`) through
     MiniMax-H3's DiT (accepting either zero-pixel `LATENT` or `IMAGE` + `VAE`), hooks
     `("double_block", 30)` and `("double_block", 35)`, early-exits right after Block 35
     (skipping Blocks 36..49 + FinalLayer), pools `[T, H_p, W_p]` into 3 temporal bins,
     and projects into Qwen3-VL Layer 0 + DeepStack `ds0..ds2` slots (`1215 x 5120`).
  4. `PlatoReadDecodePrompt`: injects the projected slots directly into ComfyUI's native
     `Qwen3-VL-32B` LM (`CLIP` layers `0..49` + `tail` layers `50..63` + `lm_head`, or a full
     64-layer `CLIP`), bypassing `self.visual` (ViT) 100%, with exact Qwen3-VL interleaved
     MRoPE + DeepStack injection, `FixedKV` caching, natural EOS termination, `[Shot 2]`
     trimmer, and 3x16-token repeat-loop guard.
  5. `PlatoReadVideoToPrompt`: one-node convenience wrapper combining Extract + Decode.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

import comfy.model_management as model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths
from comfy.text_encoders.llama import BaseGenerate, Llama2_, Qwen3VL_32BConfig

from .platoread_core import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MIN_MAX_NEW_TOKENS,
    DEFAULT_PROBE_TEXT,
    DEFAULT_USER_INSTRUCTION,
    ENDOFTEXT_ID,
    IM_END_ID,
    NUM_VISION_TOKENS,
    SIGMA_PROBE_DEFAULT,
    VIDEO_PAD_ID,
    PlatoReadBridge,
    build_prompt_string,
    build_qwen3vl_mrope_position_ids,
    compute_audio_shift_for_zero_t,
    expected_h3_audio_frames,
    has_exact_repeat_loop,
    load_platoread_bridge,
    prepare_frames_for_h3_vae,
    project_dit_features_to_qwen_slots,
    sample_next_token,
    trim_after_shot2,
)


def register_platoread_folder() -> Path:
    """Register `ComfyUI/models/platoread/` in ComfyUI's `folder_paths`."""
    models_dir = Path(folder_paths.models_dir)
    platoread_dir = models_dir / "platoread"
    platoread_dir.mkdir(parents=True, exist_ok=True)
    if "platoread" not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path("platoread", str(platoread_dir))
        folder_paths.folder_names_and_paths["platoread"] = (
            folder_paths.folder_names_and_paths["platoread"][0],
            {".safetensors"},
        )
    return platoread_dir


register_platoread_folder()


class _PlatoReadEarlyStop(Exception):
    """Internal control-flow sentinel used to abort DiT forward cleanly right after Block 35."""


# ==============================================================================
#  NATIVE COMFYUI QWEN3-VL-32B 14-LAYER TAIL (LAYERS 50..63 + NORM + LM_HEAD)
# ==============================================================================


@dataclass
class Qwen3VL_32BTailConfig(Qwen3VL_32BConfig):
    """Layers 50..63 + final RMSNorm + lm_head for Qwen3-VL-32B-Instruct."""

    num_hidden_layers: int = 14
    final_norm: bool = True
    lm_head: bool = True
    # Disable dummy vocab embedding overhead (tail always receives Layer-50 hidden states as `embeds`)
    vocab_size: int = 151936


class Qwen3VL32BTailModel(BaseGenerate, torch.nn.Module):
    """Native ComfyUI `Llama2_` wrapper for Qwen3-VL-32B layers 50..63 + final norm + lm_head."""

    def __init__(
        self,
        config: Qwen3VL_32BTailConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        operations: Any = comfy.ops.manual_cast,
    ):
        super().__init__()
        cfg = config if config is not None else Qwen3VL_32BTailConfig()
        self.config = cfg
        self.model = Llama2_(cfg, device=device, dtype=dtype, ops=operations)
        # Tail never embeds token IDs (head layers 0..49 own embed_tokens); drop unused 1.5 GiB embedding table
        self.model.embed_tokens = torch.nn.Identity()
        self.dtype = dtype


def _collect_tail_state_dict_from_safetensors(
    path: Path,
    dtype: torch.dtype | None = None,
    layer_offset: int = 50,
    num_tail_layers: int = 14,
) -> dict[str, torch.Tensor]:
    """Read ONLY layers `layer_offset..layer_offset+num_tail_layers-1`, `norm`, and `lm_head`.

    Supports:
      1. Compact pre-extracted single-file tail `.safetensors` (`layers.0..13`, `norm.weight`, `lm_head.weight`
         OR `model.layers.0..13`, `model.norm.weight`, `model.lm_head.weight`),
      2. Full single-file 64-layer `Qwen3-VL-32B-Instruct` `.safetensors`,
      3. Sharded Hugging Face `Qwen/Qwen3-VL-32B-Instruct` directory (`model.safetensors.index.json`),
         touching ONLY the shards containing layers `50..63`, `norm`, and `lm_head`.
    """
    sd: dict[str, torch.Tensor] = {}

    def _map_key(raw_key: str) -> str | None:
        k = raw_key
        for prefix in ("model.language_model.", "language_model.", "model."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
                break

        if k == "lm_head.weight":
            return "model.lm_head.weight"
        if k == "norm.weight":
            return "model.norm.weight"
        if k.startswith("layers."):
            parts = k.split(".")
            if len(parts) >= 3 and parts[1].isdigit():
                idx = int(parts[1])
                if layer_offset <= idx < layer_offset + num_tail_layers:
                    return f"model.layers.{idx - layer_offset}." + ".".join(parts[2:])
                if 0 <= idx < num_tail_layers:
                    return None  # handled in compact-tail pass if no >=50 layers exist
        return None

    def _load_files(file_list: list[Path], key_filter: dict[Path, list[str]] | None = None) -> None:
        # First inspect whether file has full 0..63 layer indices or already-shifted 0..13 compact indices
        has_offset_layers = False
        all_keys_per_file: list[tuple[Path, list[str]]] = []
        for fp in file_list:
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                fkeys = key_filter[fp] if key_filter is not None else list(f.keys())
                all_keys_per_file.append((fp, fkeys))
                for rk in fkeys:
                    for pfx in ("model.language_model.layers.", "language_model.layers.", "model.layers.", "layers."):
                        if rk.startswith(pfx):
                            idx_str = rk[len(pfx) :].split(".", 1)[0]
                            if idx_str.isdigit() and int(idx_str) >= layer_offset:
                                has_offset_layers = True
                                break

        for fp, fkeys in all_keys_per_file:
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for rk in fkeys:
                    if has_offset_layers:
                        mapped = _map_key(rk)
                    else:
                        # Compact tail checkpoint already indexed layers.0..13
                        k = rk
                        for prefix in ("model.language_model.", "language_model.", "model."):
                            if k.startswith(prefix):
                                k = k[len(prefix) :]
                                break
                        if k in ("lm_head.weight", "norm.weight"):
                            mapped = f"model.{k}"
                        elif k.startswith("layers."):
                            parts = k.split(".")
                            if len(parts) >= 3 and parts[1].isdigit() and 0 <= int(parts[1]) < num_tail_layers:
                                mapped = f"model.layers.{int(parts[1])}." + ".".join(parts[2:])
                            else:
                                mapped = None
                        else:
                            mapped = None

                    if mapped is None:
                        continue
                    t = f.get_tensor(rk)
                    if dtype is not None and t.is_floating_point():
                        if dtype == torch.float8_e4m3fn and (
                            mapped in ("model.norm.weight", "model.lm_head.weight") or "norm" in mapped
                        ):
                            t = t.to(dtype=torch.bfloat16)
                        else:
                            t = t.to(dtype=dtype)
                    sd[mapped] = t

    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            shard_keys: dict[Path, list[str]] = {}
            for rk, shard in weight_map.items():
                want = rk in ("lm_head.weight", "model.lm_head.weight", "model.language_model.norm.weight", "model.norm.weight", "norm.weight")
                if not want:
                    for pfx in ("model.language_model.layers.", "language_model.layers.", "model.layers.", "layers."):
                        if rk.startswith(pfx):
                            idx_str = rk[len(pfx) :].split(".", 1)[0]
                            if idx_str.isdigit() and layer_offset <= int(idx_str) < layer_offset + num_tail_layers:
                                want = True
                                break
                if want:
                    shard_keys.setdefault(path / shard, []).append(rk)
            if not shard_keys:
                raise KeyError(f"No Qwen3-VL-32B tail layers (50..63, norm, lm_head) found in {index_path}")
            _load_files(sorted(shard_keys.keys()), shard_keys)
        else:
            st_files = sorted(path.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files found in directory: {path}")
            _load_files(st_files)
    elif path.is_file():
        _load_files([path])
    else:
        raise FileNotFoundError(f"Qwen3-VL-32B tail path does not exist: {path}")

    if "model.norm.weight" not in sd or "model.lm_head.weight" not in sd:
        raise KeyError(
            f"Incomplete Qwen3-VL-32B tail at {path}: found {len(sd)} tensors, "
            f"has_norm={'model.norm.weight' in sd}, has_lm_head={'model.lm_head.weight' in sd}."
        )
    return sd


def load_qwen3vl_32b_tail_patcher(
    path: str | Path,
    precision: str = "bf16",
    config: Qwen3VL_32BTailConfig | None = None,
) -> comfy.model_patcher.ModelPatcher:
    """Load the 14-layer Qwen3-VL-32B tail into a native ComfyUI `ModelPatcher`."""
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8_e4m3fn": torch.float8_e4m3fn,
        "auto": None,
    }
    if precision not in dtype_map:
        raise ValueError(f"Unsupported precision '{precision}'. Choose from {list(dtype_map)}.")
    target_dtype = dtype_map[precision]

    cfg = config if config is not None else Qwen3VL_32BTailConfig()
    sd = _collect_tail_state_dict_from_safetensors(
        Path(path),
        dtype=target_dtype,
        layer_offset=50,
        num_tail_layers=cfg.num_hidden_layers,
    )
    has_fp8 = any(v.dtype == torch.float8_e4m3fn for v in sd.values())
    inferred_dtype = torch.float8_e4m3fn if has_fp8 else (target_dtype if target_dtype is not None else sd["model.norm.weight"].dtype)
    ops = comfy.ops.manual_cast if has_fp8 else comfy.ops.disable_weight_init

    with torch.device("meta"):
        tail_model = Qwen3VL32BTailModel(config=cfg, device="meta", dtype=inferred_dtype, operations=ops)
    missing, unexpected = tail_model.load_state_dict(sd, strict=False, assign=True)
    real_missing = [m for m in missing if not m.startswith("model.embed_tokens")]
    if real_missing:
        raise RuntimeError(f"Missing keys when loading Qwen3-VL-32B tail from {path}: {real_missing[:10]}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading Qwen3-VL-32B tail from {path}: {unexpected[:10]}")
    tail_model.eval()

    load_device = model_management.text_encoder_device()
    offload_device = model_management.text_encoder_offload_device()
    return comfy.model_patcher.ModelPatcher(tail_model, load_device=load_device, offload_device=offload_device)


# ==============================================================================
#  CLIP / TRANSFORMER INTROSPECTION & SPLIT HEAD+TAIL GENERATION
# ==============================================================================


def _resolve_qwen_clip_components(clip: Any) -> tuple[Any, Any, Any]:
    """Return `(clip_model, transformer, hf_tokenizer)` from a ComfyUI `CLIP` object."""
    cond_stage = getattr(clip, "cond_stage_model", None)
    if cond_stage is None:
        raise TypeError("Expected a ComfyUI CLIP object with `.cond_stage_model`")

    clip_model = getattr(cond_stage, "qwen3vl_32b", None)
    if clip_model is None:
        clip_name = getattr(cond_stage, "clip", None)
        if clip_name and hasattr(cond_stage, clip_name):
            clip_model = getattr(cond_stage, clip_name)
    if clip_model is None or not hasattr(clip_model, "transformer"):
        raise TypeError(
            "Connected CLIP does not expose a Qwen3-VL transformer. "
            "Connect your MiniMax-H3 Qwen3-VL-32B CLIP (from CLIPLoader)."
        )

    transformer = clip_model.transformer
    inner_model = getattr(transformer, "model", None)
    if inner_model is None or not hasattr(inner_model, "layers") or not hasattr(inner_model, "embed_tokens"):
        raise TypeError("Connected CLIP transformer is not a ComfyUI Llama2_/Qwen3VL model.")

    hidden_size = int(getattr(inner_model.config, "hidden_size", 0))
    if hidden_size != 5120 and hidden_size > 0:
        # Allow tiny hidden_size in unit tests if bridge matches, otherwise warn clearly later
        pass

    # Extract underlying Qwen2Tokenizer
    tok_wrapper = getattr(clip, "tokenizer", None)
    hf_tok = None
    if tok_wrapper is not None:
        sub = getattr(tok_wrapper, "qwen3vl_32b", None)
        if sub is None and hasattr(tok_wrapper, "clip"):
            sub = getattr(tok_wrapper, tok_wrapper.clip, None)
        if sub is not None and hasattr(sub, "tokenizer"):
            hf_tok = sub.tokenizer
    if hf_tok is None:
        raise TypeError("Connected CLIP tokenizer does not expose an underlying Qwen2Tokenizer.")

    return clip_model, transformer, hf_tok


def _encode_probe_text_with_clip(clip: Any, probe_text: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode the neutral probe text using the user's connected H3 CLIP."""
    tokens = clip.tokenize(probe_text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    # ComfyUI conditioning is list of [tensor [1, L, 5120], extra_dict]
    if not cond or not isinstance(cond[0], (list, tuple)):
        raise RuntimeError("CLIP.encode_from_tokens_scheduled returned unexpected format")
    text_states = cond[0][0]
    extra = cond[0][1] if len(cond[0]) > 1 and isinstance(cond[0][1], dict) else {}
    tags = extra.get("minimax_token_tags", None)
    return text_states, tags


@torch.no_grad()
def extract_platoread_slots(
    model: Any,
    bridge: PlatoReadBridge,
    *,
    clip: Any = None,
    latent: dict[str, torch.Tensor] | None = None,
    images: torch.Tensor | None = None,
    vae: Any = None,
    sigma_probe: float = SIGMA_PROBE_DEFAULT,
    probe_text: str = DEFAULT_PROBE_TEXT,
    noise_seed: int = 42,
) -> dict[str, Any]:
    """Run MiniMax-H3 DiT up to max(hook_blocks), pool video tokens, and project to Qwen3-VL slots."""
    if latent is None and (images is None or vae is None):
        raise ValueError("PlatoReadExtractSlots requires either `latent` (zero-pixel) OR both `images` and `vae`.")

    # 1. Obtain normalized H3 video latent [1, 24, T, H, W] (zero pixels decoded when LATENT supplied!)
    if latent is not None:
        samples = latent["samples"] if isinstance(latent, dict) else latent
        if hasattr(samples, "is_nested") and samples.is_nested:
            # MiniMaxH3AV NestedTensor: [video_latent, audio_latent]
            video_lat = samples.unbind()[0]
        else:
            video_lat = samples
        if video_lat.ndim == 4:
            video_lat = video_lat.unsqueeze(0)
        if video_lat.ndim != 5 or video_lat.shape[1] != 24:
            raise ValueError(
                f"Expected MiniMax-H3 24-channel video latent [B, 24, T, H, W], got {tuple(video_lat.shape)}"
            )
        video_lat = video_lat[:1].float().cpu().contiguous()
    else:
        # Encode user video frames [N, H, W, 3] through H3 Video VAE
        pix_bcthw = prepare_frames_for_h3_vae(images)
        # ComfyUI VAE.encode expects [N, H, W, C] in [0, 1] OR first_stage_model.encode([1, 3, T, H, W] in [-1, 1])
        if hasattr(vae, "first_stage_model") and hasattr(vae, "patcher"):
            model_management.load_model_gpu(vae.patcher)
            vae_dev = vae.device
            vae_dtype = vae.vae_dtype
            video_lat = vae.first_stage_model.encode(pix_bcthw.to(device=vae_dev, dtype=vae_dtype), device=vae_dev)
            video_lat = video_lat[:1].float().cpu().contiguous()
        else:
            # Generic fallback for lightweight/mock VAEs in tests
            pix_nhwc = ((pix_bcthw[0].permute(1, 2, 3, 0) + 1.0) * 0.5).clamp(0.0, 1.0)
            video_lat = vae.encode(pix_nhwc)[:1].float().cpu().contiguous()

    _, _, lat_t, lat_h, lat_w = video_lat.shape
    patch_h = (lat_h + (lat_h % 2)) // 2
    patch_w = (lat_w + (lat_w % 2)) // 2

    # 2. Prepare neutral text conditioning [1, L_txt, 5120]
    if clip is not None:
        text_states, text_tags = _encode_probe_text_with_clip(clip, probe_text)
    else:
        # Fallback: minimal 8-token zero conditioning if user omitted H3 CLIP
        text_states = torch.zeros((1, 8, 5120), dtype=torch.float32)
        text_tags = torch.ones((8,), dtype=torch.long)

    # 3. Clone ComfyUI ModelPatcher and attach ("double_block", b) capture hooks with early exit
    cloned = model.clone()
    captured: dict[int, torch.Tensor] = {}
    max_block = max(bridge.hook_blocks)
    captured_meta: dict[str, Any] = {}

    for b_idx in bridge.hook_blocks:
        def _make_hook(block_i: int):
            def _hook(args: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
                out = extra["original_block"](args)
                layout = args["layout"]
                va, vb, _ = next(s for s in layout.segments if s[2] == "video")
                captured[block_i] = out["img"][va:vb].detach().float().cpu()
                captured_meta["seq_len"] = layout.seq_len
                captured_meta["video_span"] = (va, vb)
                if block_i == max_block:
                    raise _PlatoReadEarlyStop()
                return out
            return _hook

        cloned.set_model_patch_replace(_make_hook(b_idx), "dit", "double_block", b_idx)

    # 4. Load DiT onto execution device via ComfyUI model_management and run single sigma_probe pass
    model_management.load_model_gpu(cloned)
    diff_model = cloned.model.diffusion_model
    exec_device = cloned.load_device
    infer_dtype = cloned.model.get_dtype_inference() if hasattr(cloned.model, "get_dtype_inference") else text_states.dtype
    if exec_device.type == "cpu" and infer_dtype == torch.float16:
        infer_dtype = torch.float32

    gen = torch.Generator(device="cpu").manual_seed(int(noise_seed))
    v_noise = torch.randn(video_lat.shape, generator=gen, dtype=torch.float32)
    z_in = ((1.0 - float(sigma_probe)) * video_lat + float(sigma_probe) * v_noise).to(device=exec_device, dtype=infer_dtype)

    audio_frames = expected_h3_audio_frames(lat_t)
    a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device=exec_device, dtype=infer_dtype)

    ctx = text_states.to(device=exec_device, dtype=infer_dtype)
    timestep = torch.tensor([float(sigma_probe) * 1000.0], device=exec_device, dtype=torch.float32)

    transformer_options = cloned.model_options.get("transformer_options", {}).copy()
    transformer_options["minimax_h3_sigma_shift_audio"] = compute_audio_shift_for_zero_t(float(sigma_probe))

    payload: dict[str, Any] = {}
    if text_tags is not None:
        payload["text_token_tags"] = text_tags.reshape(-1).to(device=exec_device)

    try:
        if getattr(diff_model, "audio_latents_dim", None) is None:
            # MiniMaxH3ImageModel variant (no audio stream)
            diff_model(z_in, timestep, ctx, transformer_options=transformer_options, minimax_payload=payload)
        else:
            diff_model([z_in, a_noise], timestep, ctx, transformer_options=transformer_options, minimax_payload=payload)
    except _PlatoReadEarlyStop:
        pass

    if set(captured.keys()) != set(bridge.hook_blocks):
        raise RuntimeError(
            f"PlatoRead expected H3 DiT blocks {bridge.hook_blocks}, but only captured {sorted(captured.keys())}. "
            f"Ensure `model` is a MiniMax-H3 DiT with >= {max_block + 1} blocks."
        )

    # 5. Pool [T, H_p, W_p] -> [1215, D] and project via FP16 Ridge bridge -> Qwen3-VL Layer 0 + DeepStack
    proj_device = exec_device if exec_device.type == "cuda" else torch.device("cpu")
    slots = project_dit_features_to_qwen_slots(
        captured,
        bridge,
        latent_t=lat_t,
        patch_h=patch_h,
        patch_w=patch_w,
        device=proj_device,
    )

    return {
        "vit_emb": slots["vit_emb"].cpu(),
        "deepstack": [slots["vit_ds0"].cpu(), slots["vit_ds1"].cpu(), slots["vit_ds2"].cpu()],
        "meta": {
            "bridge_name": bridge.name,
            "bridge_mode": bridge.mode,
            "hook_blocks": list(bridge.hook_blocks),
            "latent_shape": [int(lat_t), int(lat_h), int(lat_w)],
            "patch_grid": [int(patch_h), int(patch_w)],
            "sigma_probe": float(sigma_probe),
            "zero_pixel_input": latent is not None,
        },
    }


@torch.no_grad()
def decode_prompt_from_slots(
    slots: dict[str, Any],
    clip: Any,
    *,
    tail: comfy.model_patcher.ModelPatcher | None = None,
    user_instruction: str = DEFAULT_USER_INSTRUCTION,
    prompt_prefix: str = "[Shot 1]",
    mrope_layout: str = "stage1b_verified",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    seed: int = 42,
    trim_shot2: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    """Decode a MiniMax-H3 prompt directly from projected `PLATOREAD_SLOTS` (ZERO ViT!).

    Supports two clean configurations:
      - Standard MiniMax-H3 `CLIP` (50-layer truncated `Qwen3-VL-32B`, `lm_head=False`) +
        `tail` (`PlatoReadQwen3VL32BTailLoader`, layers `50..63 + norm + lm_head`), OR
      - A full 64-layer `Qwen3-VL-32B-Instruct` `CLIP` (`lm_head=True`, `tail=None`).
    """
    if max_new_tokens < DEFAULT_MIN_MAX_NEW_TOKENS:
        raise ValueError(
            f"max_new_tokens={max_new_tokens} is below the safe minimum ({DEFAULT_MIN_MAX_NEW_TOKENS}). "
            f"MiniMax-H3 [Shot 1] prompts average ~278 tokens (up to ~420) and truncate if capped lower."
        )

    _clip_model, head_transformer, hf_tok = _resolve_qwen_clip_components(clip)
    head_lm = head_transformer.model
    has_full_head = hasattr(head_lm, "lm_head") and head_lm.norm is not None

    if not has_full_head and tail is None:
        raise ValueError(
            "Connected MiniMax-H3 CLIP is the standard 50-layer truncated Qwen3-VL-32B "
            "(no final RMSNorm or lm_head). Connect `tail` from `PlatoReadQwen3VL32BTailLoader` "
            "(layers 50..63 + norm + lm_head, ~12.6 GB BF16 or ~6.5 GB FP8) to decode prompts!"
        )

    # Build prompt token IDs (1215 <|video_pad|> placeholders) & exact 3D Qwen3-VL MRoPE
    prompt_str = build_prompt_string(
        user_instruction=user_instruction,
        prompt_prefix=prompt_prefix,
        mrope_layout=mrope_layout,
    )
    token_ids_list: list[int] = hf_tok.encode(prompt_str, add_special_tokens=False)
    n_vid_tokens = sum(1 for tid in token_ids_list if tid == VIDEO_PAD_ID)
    if n_vid_tokens != NUM_VISION_TOKENS:
        raise RuntimeError(
            f"Tokenizer produced {n_vid_tokens} <|video_pad|> tokens instead of {NUM_VISION_TOKENS}. "
            f"Check that Qwen3-VL special token <|video_pad|> (151656) is intact."
        )

    # Load head CLIP (and optional tail) via ComfyUI's native memory management
    if hasattr(clip, "load_model"):
        clip.load_model()
    exec_device = getattr(clip, "patcher", None).load_device if hasattr(clip, "patcher") else model_management.text_encoder_device()
    if tail is not None:
        model_management.load_model_gpu(tail)
        tail_wrapper = tail.model
        tail_lm = tail_wrapper.model
    else:
        tail_wrapper = None
        tail_lm = None

    exec_dtype = torch.bfloat16 if model_management.should_use_bf16(exec_device) else torch.float32
    if exec_device.type == "cpu":
        # Match actual weight dtype on CPU tests (avoid accidental bf16/fp32 cast mismatch on CPU)
        emb_w = head_lm.embed_tokens.weight
        exec_dtype = emb_w.dtype if emb_w.dtype in (torch.float32, torch.bfloat16) else torch.float32

    input_ids = torch.tensor([token_ids_list], dtype=torch.long, device=exec_device)  # [1, L]
    seq_len = input_ids.shape[1]

    # Embed prompt tokens and splice projected PlatoRead slots directly into <|video_pad|> positions
    # NOTE: `head_transformer.visual` (ViT) is NEVER called!
    try:
        inputs_embeds = head_lm.embed_tokens(input_ids, out_dtype=exec_dtype)
    except TypeError:
        inputs_embeds = head_lm.embed_tokens(input_ids)
    inputs_embeds = inputs_embeds.to(device=exec_device, dtype=exec_dtype).clone()
    visual_pos_masks = input_ids == VIDEO_PAD_ID  # [1, L] bool

    vit_emb = slots["vit_emb"].to(device=exec_device, dtype=exec_dtype)
    if vit_emb.shape[-1] != inputs_embeds.shape[-1]:
        raise ValueError(
            f"Bridge output dim ({vit_emb.shape[-1]}) != Qwen3-VL hidden dim ({inputs_embeds.shape[-1]}). "
            f"Ensure you are using Qwen3-VL-32B (hidden_size=5120)."
        )
    inputs_embeds[visual_pos_masks] = vit_emb
    deepstack_embeds = [d.to(device=exec_device, dtype=exec_dtype) for d in slots["deepstack"]]

    # Exact Qwen3-VL 3D MRoPE position_ids [3, L]
    position_ids, next_pos = build_qwen3vl_mrope_position_ids(
        token_ids_list,
        device=exec_device,
    )

    max_cache_len = seq_len + int(max_new_tokens) + 2
    head_kv = head_lm.init_kv_cache(1, max_cache_len, exec_device, exec_dtype)
    tail_kv = tail_lm.init_kv_cache(1, max_cache_len, exec_device, exec_dtype) if tail_lm is not None else None

    stop_tokens = {IM_END_ID, ENDOFTEXT_ID}
    eos_id = getattr(hf_tok, "eos_token_id", None)
    if eos_id is not None:
        stop_tokens.add(int(eos_id))

    gen = torch.Generator(device=exec_device).manual_seed(int(seed)) if temperature > 1e-4 else None
    generated_ids: list[int] = []
    seen_tokens: set[int] = set()
    stop_reason = "max_new_tokens"
    pbar = comfy.utils.ProgressBar(int(max_new_tokens))

    # Prefill step (step 0): injects DeepStack visual residuals into layers 0, 1, 2
    h_head, _, head_kv = head_lm.forward(
        None,
        embeds=inputs_embeds,
        attention_mask=None,
        past_key_values=head_kv,
        position_ids=position_ids,
        deepstack_embeds=deepstack_embeds,
        visual_pos_masks=visual_pos_masks,
    )
    if tail_lm is not None and tail_wrapper is not None:
        h_final, _, tail_kv = tail_lm.forward(
            None,
            embeds=h_head,
            attention_mask=None,
            past_key_values=tail_kv,
            position_ids=position_ids,
        )
        logits = tail_wrapper.logits(h_final)[:, -1]
    else:
        logits = head_transformer.logits(h_head)[:, -1]

    decode_token = torch.empty((1, 1), dtype=torch.long, device=exec_device)

    for step in range(int(max_new_tokens)):
        next_tid = sample_next_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seen_tokens=seen_tokens,
            generator=gen,
        )
        pbar.update(1)
        if next_tid in stop_tokens:
            stop_reason = "eos"
            break

        generated_ids.append(next_tid)
        seen_tokens.add(next_tid)
        if has_exact_repeat_loop(generated_ids):
            stop_reason = "repeat_loop_guard"
            break
        if step + 1 >= int(max_new_tokens):
            break

        decode_token.fill_(next_tid)
        try:
            step_emb = head_lm.embed_tokens(decode_token, out_dtype=exec_dtype)
        except TypeError:
            step_emb = head_lm.embed_tokens(decode_token)
        step_emb = step_emb.to(device=exec_device, dtype=exec_dtype)
        step_pos = torch.tensor([[next_pos]], dtype=torch.long, device=exec_device)
        next_pos += 1

        h_head, _, head_kv = head_lm.forward(
            None,
            embeds=step_emb,
            attention_mask=None,
            past_key_values=head_kv,
            position_ids=step_pos,
        )
        if tail_lm is not None and tail_wrapper is not None:
            h_final, _, tail_kv = tail_lm.forward(
                None,
                embeds=h_head,
                attention_mask=None,
                past_key_values=tail_kv,
                position_ids=step_pos,
            )
            logits = tail_wrapper.logits(h_final)[:, -1]
        else:
            logits = head_transformer.logits(h_head)[:, -1]

    continuation = hf_tok.decode(generated_ids, skip_special_tokens=True)
    raw_prompt = (prompt_prefix + continuation).strip()
    if trim_shot2:
        clean_prompt, trimmed_shot2 = trim_after_shot2(raw_prompt)
    else:
        clean_prompt, trimmed_shot2 = raw_prompt, False

    telemetry = {
        "n_generated_tokens": len(generated_ids),
        "max_new_tokens": int(max_new_tokens),
        "stop_reason": stop_reason,
        "natural_eos": stop_reason == "eos",
        "trimmed_shot2": trimmed_shot2,
        "mrope_layout": mrope_layout,
        "split_head_tail": tail_lm is not None,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        **(slots.get("meta", {})),
    }
    return clean_prompt, raw_prompt, telemetry


# ==============================================================================
#  COMFYUI NODE DEFINITIONS
# ==============================================================================


class PlatoReadBridgeLoader:
    """Loads a Stage 1B PlatoRead FP16 bridge `.safetensors` from `ComfyUI/models/platoread/`."""

    CATEGORY = "PlatoRead/MiniMax-H3"
    RETURN_TYPES = ("PLATOREAD_BRIDGE",)
    RETURN_NAMES = ("bridge",)
    FUNCTION = "load_bridge"

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("platoread")
        if not files:
            files = ["platos_key_stage1b_dit_b30_b35_fp16.safetensors"]
        return {
            "required": {
                "bridge_name": (files, {"tooltip": "FP16 PlatoRead bridge from HF MATLOWAI/PlatoRead-H3 placed in ComfyUI/models/platoread/"}),
            }
        }

    def load_bridge(self, bridge_name: str):
        full_path = folder_paths.get_full_path("platoread", bridge_name)
        if full_path is None:
            candidate = Path(folder_paths.models_dir) / "platoread" / bridge_name
            if candidate.is_file():
                full_path = str(candidate)
            else:
                raise FileNotFoundError(
                    f"Bridge '{bridge_name}' not found in ComfyUI/models/platoread/. "
                    f"Download from https://huggingface.co/MATLOWAI/PlatoRead-H3"
                )
        return (load_platoread_bridge(full_path),)


class PlatoReadQwen3VL32BTailLoader:
    """Loads Qwen3-VL-32B layers 50..63 + norm + lm_head into a native ComfyUI ModelPatcher."""

    CATEGORY = "PlatoRead/MiniMax-H3"
    RETURN_TYPES = ("PLATOREAD_TAIL",)
    RETURN_NAMES = ("tail",)
    FUNCTION = "load_tail"

    @classmethod
    def INPUT_TYPES(cls):
        files = ["(use custom_path below)"] + folder_paths.get_filename_list("platoread")
        return {
            "required": {
                "tail_file": (files, {"tooltip": "Compact 14-layer tail safetensors in ComfyUI/models/platoread/ (or select '(use custom_path below)' to point at a local Qwen3-VL-32B-Instruct HF folder)."}),
                "precision": (["bf16", "fp8_e4m3fn", "fp16", "auto"], {"default": "bf16"}),
            },
            "optional": {
                "custom_path": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional absolute path to a local Qwen3-VL-32B-Instruct directory (only tail shards 11..14 are read!) or .safetensors file."}),
            },
        }

    def load_tail(self, tail_file: str, precision: str = "bf16", custom_path: str = ""):
        if custom_path and custom_path.strip():
            resolved = Path(custom_path.strip()).expanduser()
        elif tail_file != "(use custom_path below)":
            fp = folder_paths.get_full_path("platoread", tail_file)
            resolved = Path(fp) if fp is not None else (Path(folder_paths.models_dir) / "platoread" / tail_file)
        else:
            raise ValueError("Select a tail `.safetensors` file in `models/platoread/` or set `custom_path` to a local Qwen3-VL-32B-Instruct folder.")
        return (load_qwen3vl_32b_tail_patcher(resolved, precision=precision),)


class PlatoReadExtractSlots:
    """Reads MiniMax-H3 DiT internal Blocks 30+35 (`sigma=0.001`) and maps them to Qwen3-VL Layer 0 + DeepStack slots."""

    CATEGORY = "PlatoRead/MiniMax-H3"
    RETURN_TYPES = ("PLATOREAD_SLOTS",)
    RETURN_NAMES = ("slots",)
    FUNCTION = "extract"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax-H3 video DiT (works with BF16, FP8, INT8 ConvRot)."}),
                "bridge": ("PLATOREAD_BRIDGE",),
                "sigma_probe": ("FLOAT", {"default": SIGMA_PROBE_DEFAULT, "min": 0.0001, "max": 0.5, "step": 0.0005}),
                "noise_seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "latent": ("LATENT", {"tooltip": "Zero-pixel path! Connect a MiniMax-H3 video LATENT directly (no pixel decode)."}),
                "images": ("IMAGE", {"tooltip": "Direct video-frame path (requires `vae`): automatically resizes/crops to 864x480 and resamples to 73 frames."}),
                "vae": ("VAE", {"tooltip": "MiniMax-H3 Video VAE (only needed when using `images` instead of `latent`)."}),
                "clip": ("CLIP", {"tooltip": "MiniMax-H3 CLIP used to encode the neutral 8-token probe text."}),
                "probe_text": ("STRING", {"default": DEFAULT_PROBE_TEXT, "multiline": False}),
            },
        }

    def extract(
        self,
        model,
        bridge: PlatoReadBridge,
        sigma_probe: float = SIGMA_PROBE_DEFAULT,
        noise_seed: int = 42,
        latent=None,
        images=None,
        vae=None,
        clip=None,
        probe_text: str = DEFAULT_PROBE_TEXT,
    ):
        slots = extract_platoread_slots(
            model,
            bridge,
            clip=clip,
            latent=latent,
            images=images,
            vae=vae,
            sigma_probe=sigma_probe,
            probe_text=probe_text,
            noise_seed=noise_seed,
        )
        return (slots,)


class PlatoReadDecodePrompt:
    """Decodes a full native MiniMax-H3 `[Shot 1]` prompt from `PLATOREAD_SLOTS` (100% zero ViT!)."""

    CATEGORY = "PlatoRead/MiniMax-H3"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "raw_prompt", "telemetry_json")
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "slots": ("PLATOREAD_SLOTS",),
                "clip": ("CLIP", {"tooltip": "MiniMax-H3 Qwen3-VL-32B CLIP (layers 0..49; ViT is completely bypassed!)."}),
                "max_new_tokens": ("INT", {"default": DEFAULT_MAX_NEW_TOKENS, "min": DEFAULT_MIN_MAX_NEW_TOKENS, "max": 1024, "step": 32}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05, "tooltip": "0.0 = deterministic greedy (recommended default); try 0.35-0.75 with different seeds for candidate diversity."}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 1.0, "step": 0.05}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "mrope_layout": (["stage1b_verified", "qwen3vl_timestamped_3bins"], {"default": "stage1b_verified", "tooltip": "'stage1b_verified' reproduces our 128/128 EOS benchmark (93.5% ViT Oracle); 'qwen3vl_timestamped_3bins' gives all 3 temporal bins native Qwen3-VL timestamps + 2D MRoPE."}),
                "trim_shot2": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "tail": ("PLATOREAD_TAIL", {"tooltip": "Qwen3-VL-32B layers 50..63 + norm + lm_head from PlatoReadQwen3VL32BTailLoader (required for standard 50-layer MiniMax-H3 CLIP)."}),
                "user_instruction": ("STRING", {"default": DEFAULT_USER_INSTRUCTION, "multiline": True}),
                "prompt_prefix": ("STRING", {"default": "[Shot 1]", "multiline": False}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 1.5, "step": 0.02}),
            },
        }

    def decode(
        self,
        slots,
        clip,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int = 42,
        mrope_layout: str = "stage1b_verified",
        trim_shot2: bool = True,
        tail=None,
        user_instruction: str = DEFAULT_USER_INSTRUCTION,
        prompt_prefix: str = "[Shot 1]",
        repetition_penalty: float = 1.0,
    ):
        clean_prompt, raw_prompt, telemetry = decode_prompt_from_slots(
            slots,
            clip,
            tail=tail,
            user_instruction=user_instruction,
            prompt_prefix=prompt_prefix,
            mrope_layout=mrope_layout,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            trim_shot2=trim_shot2,
        )
        return (clean_prompt, raw_prompt, json.dumps(telemetry, indent=2))


class PlatoReadVideoToPrompt:
    """All-in-one Reverse Plato node: MiniMax-H3 Video (`LATENT` or `IMAGE`+`VAE`) -> native `[Shot 1]` prompt."""

    CATEGORY = "PlatoRead/MiniMax-H3"
    RETURN_TYPES = ("STRING", "STRING", "PLATOREAD_SLOTS")
    RETURN_NAMES = ("prompt", "telemetry_json", "slots")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax-H3 video DiT."}),
                "clip": ("CLIP", {"tooltip": "MiniMax-H3 Qwen3-VL-32B CLIP (layers 0..49; ViT never called)."}),
                "bridge": ("PLATOREAD_BRIDGE",),
                "max_new_tokens": ("INT", {"default": DEFAULT_MAX_NEW_TOKENS, "min": DEFAULT_MIN_MAX_NEW_TOKENS, "max": 1024, "step": 32}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 1.0, "step": 0.05}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "mrope_layout": (["stage1b_verified", "qwen3vl_timestamped_3bins"], {"default": "stage1b_verified"}),
            },
            "optional": {
                "tail": ("PLATOREAD_TAIL", {"tooltip": "Required when `clip` is the standard 50-layer MiniMax-H3 TE."}),
                "latent": ("LATENT", {"tooltip": "Zero-pixel MiniMax-H3 video LATENT (takes priority over `images` if both connected)."}),
                "images": ("IMAGE", {"tooltip": "Video frames [N, H, W, 3] (requires `vae`)."}),
                "vae": ("VAE", {"tooltip": "MiniMax-H3 Video VAE (only needed with `images`)."}),
                "sigma_probe": ("FLOAT", {"default": SIGMA_PROBE_DEFAULT, "min": 0.0001, "max": 0.5, "step": 0.0005}),
                "user_instruction": ("STRING", {"default": DEFAULT_USER_INSTRUCTION, "multiline": True}),
            },
        }

    def run(
        self,
        model,
        clip,
        bridge: PlatoReadBridge,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int = 42,
        mrope_layout: str = "stage1b_verified",
        tail=None,
        latent=None,
        images=None,
        vae=None,
        sigma_probe: float = SIGMA_PROBE_DEFAULT,
        user_instruction: str = DEFAULT_USER_INSTRUCTION,
    ):
        slots = extract_platoread_slots(
            model,
            bridge,
            clip=clip,
            latent=latent,
            images=images,
            vae=vae,
            sigma_probe=sigma_probe,
            noise_seed=seed,
        )
        clean_prompt, _raw_prompt, telemetry = decode_prompt_from_slots(
            slots,
            clip,
            tail=tail,
            user_instruction=user_instruction,
            mrope_layout=mrope_layout,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            trim_shot2=True,
        )
        return (clean_prompt, json.dumps(telemetry, indent=2), slots)


NODE_CLASS_MAPPINGS = {
    "PlatoReadBridgeLoader": PlatoReadBridgeLoader,
    "PlatoReadQwen3VL32BTailLoader": PlatoReadQwen3VL32BTailLoader,
    "PlatoReadExtractSlots": PlatoReadExtractSlots,
    "PlatoReadDecodePrompt": PlatoReadDecodePrompt,
    "PlatoReadVideoToPrompt": PlatoReadVideoToPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PlatoReadBridgeLoader": "PlatoRead Bridge Loader (H3)",
    "PlatoReadQwen3VL32BTailLoader": "PlatoRead Qwen3-VL-32B Tail Loader (L50-63)",
    "PlatoReadExtractSlots": "PlatoRead Extract DiT Slots (H3)",
    "PlatoReadDecodePrompt": "PlatoRead Decode Prompt (Zero-ViT)",
    "PlatoReadVideoToPrompt": "PlatoRead Video -> Prompt (H3 All-in-One)",
}
