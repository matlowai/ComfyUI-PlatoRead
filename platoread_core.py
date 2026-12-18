"""Pure-PyTorch mathematical core for ComfyUI-PlatoRead.

Zero dependency on `transformers`, `musubi-tuner`, or ViT vision towers.
Implements exact Stage 1B parity with `PlatoRead-H3/scripts/stage1b/`:
  - 3-bin temporal pooling over MiniMax-H3 DiT video tokens (`[T, H_p, W_p, D] -> [1215, D]`)
  - FP16 Ridge bridge loading & FP32 affine projection `(X - mu_x) @ W + mu_y`
    for `vit_emb` + DeepStack `vit_ds0`, `vit_ds1`, `vit_ds2`
  - Exact Qwen3-VL 3D MRoPE `position_ids` (`shape = (3, seq_len)`) for both:
      * `stage1b_verified` (reproduces our verified 128/128 EOS Stage 1B v2 benchmark)
      * `qwen3vl_timestamped_3bins` (native Qwen3-VL `<t seconds>` 3-block 2D MRoPE)
  - Decoding guardrails (`[Shot 2]` trimmer, 3x16-token exact repeat-loop detector)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open


TARGET_KEYS: tuple[str, ...] = ("vit_emb", "vit_ds0", "vit_ds1", "vit_ds2")
TARGET_W: int = 864
TARGET_H: int = 480
TARGET_FRAMES: int = 73
TARGET_LATENT_T: int = 22
TARGET_PATCH_H: int = 15
TARGET_PATCH_W: int = 27
TARGET_T_BINS: tuple[tuple[int, int], ...] = ((0, 7), (7, 15), (15, 22))
NUM_VISION_TOKENS: int = 3 * TARGET_PATCH_H * TARGET_PATCH_W  # 1215
PER_BIN_TOKENS: int = TARGET_PATCH_H * TARGET_PATCH_W  # 405

SIGMA_PROBE_DEFAULT: float = 0.001
DEFAULT_PROBE_TEXT: str = "A video clip showing an action scene."
DEFAULT_MIN_MAX_NEW_TOKENS: int = 256
DEFAULT_MAX_NEW_TOKENS: int = 512

# Special token IDs in Qwen3-VL / ComfyUI's built-in qwen25_tokenizer
IM_START_ID: int = 151644
IM_END_ID: int = 151645
ENDOFTEXT_ID: int = 151643
VISION_START_ID: int = 151652
VISION_END_ID: int = 151653
IMAGE_PAD_ID: int = 151655
VIDEO_PAD_ID: int = 151656

DEFAULT_USER_INSTRUCTION: str = (
    "Write one complete, detailed official MiniMax-H3 single-shot video generation prompt "
    "('[Shot 1]' only — do not invent [Shot 2]) that fully describes this entire 3-second clip "
    "from start to finish in a single cohesive paragraph. Start directly with '[Shot 1]' and cover "
    "the visual medium (2D anime, cel-shaded or Live-action, cinematic), camera framing and movement, "
    "environment and setting, lighting and time of day, subjects and clothing/appearance, and the "
    "complete sequence of motion, physical actions, and transitions across the whole clip without "
    "omitting the ending. Stop immediately once the shot is described."
)


@dataclass(frozen=True)
class PlatoReadBridge:
    """Loaded linear Plato's Key bridge weights (H3 DiT -> Qwen3-VL Layer 0 + DeepStack)."""

    name: str
    in_dim: int
    out_dim: int
    hook_blocks: tuple[int, ...]
    weights: dict[str, torch.Tensor]  # target -> [in_dim, out_dim] (stored FP16 on CPU)
    mu_x: dict[str, torch.Tensor]     # target -> [in_dim] FP32
    mu_y: dict[str, torch.Tensor]     # target -> [out_dim] FP32

    @property
    def mode(self) -> str:
        return "dit_b30_b35" if self.hook_blocks == (30, 35) else "dit_b30"


def load_platoread_bridge(path: str | Path) -> PlatoReadBridge:
    """Load a Stage 1B PlatoRead `.safetensors` bridge file and auto-detect B30+B35 vs B30."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PlatoRead bridge file not found: {p}")

    weights: dict[str, torch.Tensor] = {}
    mu_x: dict[str, torch.Tensor] = {}
    mu_y: dict[str, torch.Tensor] = {}

    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for t in TARGET_KEYS:
            for suffix in ("W", "mu_x", "mu_y"):
                k = f"{t}__{suffix}"
                if k not in keys:
                    raise KeyError(
                        f"Bridge file {p.name} is missing required key '{k}'. "
                        f"Expected PlatoRead Stage 1B safetensors from MATLOWAI/PlatoRead-H3."
                    )
            weights[t] = f.get_tensor(f"{t}__W").contiguous()
            mu_x[t] = f.get_tensor(f"{t}__mu_x").float().contiguous()
            mu_y[t] = f.get_tensor(f"{t}__mu_y").float().contiguous()

    in_dim, out_dim = int(weights["vit_emb"].shape[0]), int(weights["vit_emb"].shape[1])
    if in_dim == 10752:
        hook_blocks = (30, 35)
    elif in_dim == 5376:
        hook_blocks = (30,)
    else:
        raise ValueError(
            f"Unsupported PlatoRead bridge input dim {in_dim} in {p.name}. "
            f"Expected 10752 (Blocks 30+35) or 5376 (Block 30)."
        )

    for t in TARGET_KEYS:
        if tuple(weights[t].shape) != (in_dim, out_dim):
            raise ValueError(f"Shape mismatch on {t}__W: {tuple(weights[t].shape)} != {(in_dim, out_dim)}")
        if tuple(mu_x[t].shape) != (in_dim,):
            raise ValueError(f"Shape mismatch on {t}__mu_x: {tuple(mu_x[t].shape)} != {(in_dim,)}")
        if tuple(mu_y[t].shape) != (out_dim,):
            raise ValueError(f"Shape mismatch on {t}__mu_y: {tuple(mu_y[t].shape)} != {(out_dim,)}")

    return PlatoReadBridge(
        name=p.name,
        in_dim=in_dim,
        out_dim=out_dim,
        hook_blocks=hook_blocks,
        weights=weights,
        mu_x=mu_x,
        mu_y=mu_y,
    )


def expected_h3_audio_frames(video_latent_t: int) -> int:
    """Compute H3 stereo audio latent frame count matching `musubi_tuner` & ComfyUI."""
    # MiniMax-H3 video VAE cadence: 5 latent tokens per 17 pixel frames after frame 0 -> 1 + 17*(t//5) + 4*(t%5) approx;
    # exact Stage 1B formula used for 73f (T=22): pixel_frames = 1 + 17*q + 4*r when t = 5*q + r + 1.
    # For T=22: pixel_frames = 73 -> audio_frames = round(73 / 24 * 40) = 122 (actually (10 * 73 + 3) // 6 = 122).
    if video_latent_t <= 1:
        pixel_frames = 1
    else:
        # Exact inverse of ComfyUI MiniMaxH3VideoVAE: frames 17k + 5 <-> latents 5k + 2
        # (and general 1 + (t-1)*3.43 -> matches 22 -> 73 exactly: 1 + 17*4 + 4*1 = 73).
        q, r = divmod(video_latent_t - 1, 5)
        pixel_frames = 1 + 17 * q + 4 * r
    return max(2, (10 * pixel_frames + 3) // 6)


def compute_temporal_bins(num_latent_t: int) -> tuple[tuple[int, int], ...]:
    """Return 3 `(start, stop)` slices covering `[0, num_latent_t)`.

    Matches Stage 1B's exact `[(0, 7), (7, 15), (15, 22)]` when `num_latent_t == 22`,
    and cleanly splits arbitrary clip lengths into 3 balanced temporal bins (handling T < 3).
    """
    if num_latent_t <= 0:
        raise ValueError(f"num_latent_t must be positive, got {num_latent_t}")
    if num_latent_t == TARGET_LATENT_T:
        return TARGET_T_BINS
    if num_latent_t == 1:
        return ((0, 1), (0, 1), (0, 1))
    if num_latent_t == 2:
        return ((0, 1), (0, 2), (1, 2))
    # General 3-bin partition: edges at floor(n/3) and round(2n/3)
    b1 = max(1, num_latent_t // 3)
    b2 = max(b1 + 1, int(round(2.0 * num_latent_t / 3.0)))
    b2 = min(b2, num_latent_t - 1)
    return ((0, b1), (b1, b2), (b2, num_latent_t))


def pool_dit_video_tokens_to_3x15x27(
    tokens: torch.Tensor,
    latent_t: int,
    patch_h: int,
    patch_w: int,
) -> torch.Tensor:
    """Pool H3 DiT video tokens `[T * H_p * W_p, D]` into `[1215, D]` FP32.

    When `(latent_t, patch_h, patch_w) == (22, 15, 27)` (exact Stage 1B geometry: 73 frames @ 864x480),
    this matches `s1b_02_extract_and_stream_fit.py::temporal_pool_mean_and_vel` bit-for-bit.
    For other resolutions or clip lengths, pools into 3 temporal bins and bilinearly resamples
    each bin's `[H_p, W_p]` grid to `[15, 27]` so the fixed `1215`-slot Qwen3-VL bridge still works.
    """
    if tokens.ndim != 2:
        raise ValueError(f"Expected 2D video token tensor [N, D], got {tuple(tokens.shape)}")
    expected_n = latent_t * patch_h * patch_w
    if tokens.shape[0] != expected_n:
        raise ValueError(
            f"Video token count {tokens.shape[0]} != latent_t({latent_t}) * patch_h({patch_h}) * patch_w({patch_w}) = {expected_n}"
        )
    d = tokens.shape[1]
    grid = tokens.reshape(latent_t, patch_h, patch_w, d)

    bins = compute_temporal_bins(latent_t)
    means = [grid[a:b].float().mean(dim=0) for a, b in bins]  # list of 3 x [H_p, W_p, D]
    pooled = torch.stack(means, dim=0)  # [3, H_p, W_p, D]

    if (patch_h, patch_w) != (TARGET_PATCH_H, TARGET_PATCH_W):
        # [3, D, H_p, W_p] -> bilinear resize to [3, D, 15, 27] -> [3, 15, 27, D]
        pooled = (
            F.interpolate(
                pooled.permute(0, 3, 1, 2),
                size=(TARGET_PATCH_H, TARGET_PATCH_W),
                mode="bilinear",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .contiguous()
        )

    return pooled.reshape(NUM_VISION_TOKENS, d)


@torch.no_grad()
def project_dit_features_to_qwen_slots(
    block_tokens: dict[int, torch.Tensor],
    bridge: PlatoReadBridge,
    latent_t: int,
    patch_h: int,
    patch_w: int,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Project captured H3 DiT block video tokens through the FP16 Ridge bridge.

    Returns dict mapping `'vit_emb'`, `'vit_ds0'`, `'vit_ds1'`, `'vit_ds2'` -> `[1215, 5120]` FP32.
    """
    pooled_parts = []
    for b in bridge.hook_blocks:
        if b not in block_tokens:
            raise KeyError(f"Missing captured H3 DiT block {b} (required by bridge {bridge.name})")
        pooled_parts.append(pool_dit_video_tokens_to_3x15x27(block_tokens[b], latent_t, patch_h, patch_w))
    x = torch.cat(pooled_parts, dim=-1)  # [1215, in_dim] FP32
    if x.shape[-1] != bridge.in_dim:
        raise ValueError(f"Concatenated DiT feature dim {x.shape[-1]} != bridge.in_dim {bridge.in_dim}")

    compute_device = torch.device(device) if device is not None else x.device
    x = x.to(device=compute_device, dtype=torch.float32)

    out: dict[str, torch.Tensor] = {}
    for t in TARGET_KEYS:
        mu_x = bridge.mu_x[t].to(device=compute_device, dtype=torch.float32)
        mu_y = bridge.mu_y[t].to(device=compute_device, dtype=torch.float32)
        w = bridge.weights[t].to(device=compute_device, dtype=torch.float32)
        out[t] = (mu_y.unsqueeze(0) + (x - mu_x.unsqueeze(0)) @ w).contiguous()
    return out


def prepare_frames_for_h3_vae(
    images: torch.Tensor,
    target_frames: int = TARGET_FRAMES,
    target_h: int = TARGET_H,
    target_w: int = TARGET_W,
) -> torch.Tensor:
    """Prepare ComfyUI `IMAGE` tensor `[N, H, W, C]` in `[0, 1]` for H3 Video VAE encoding.

    Center-crops to 16:9 (`864x480`), resizes with bicubic/area antialiasing, and temporally
    resamples (or smoothly linearly blends short clips) to `target_frames = 73`, matching
    `s1b_02_extract_and_stream_fit.py::read_mp4_73_frames`.
    Returns `[1, 3, target_frames, target_h, target_w]` float32 in `[-1, 1]`.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected ComfyUI IMAGE tensor [N, H, W, C], got {tuple(images.shape)}")
    rgb = images[..., :3].float()  # [N, H, W, 3] in [0, 1]
    n, h, w, _ = rgb.shape
    if n < 1:
        raise ValueError("Input IMAGE batch is empty")

    # Center crop to target aspect ratio
    target_ar = target_w / float(target_h)
    cur_ar = w / float(h)
    if cur_ar > target_ar:
        new_w = max(1, int(round(h * target_ar)))
        x0 = max(0, (w - new_w) // 2)
        rgb = rgb[:, :, x0 : x0 + new_w, :]
    elif cur_ar < target_ar:
        new_h = max(1, int(round(w / target_ar)))
        y0 = max(0, (h - new_h) // 2)
        rgb = rgb[:, y0 : y0 + new_h, :, :]

    # Resize spatial dimensions
    x_nchw = rgb.permute(0, 3, 1, 2)  # [N, 3, H', W']
    if x_nchw.shape[2] != target_h or x_nchw.shape[3] != target_w:
        mode = "area" if (x_nchw.shape[2] >= target_h and x_nchw.shape[3] >= target_w) else "bicubic"
        if mode == "area":
            x_nchw = F.interpolate(x_nchw, size=(target_h, target_w), mode="area")
        else:
            x_nchw = F.interpolate(x_nchw, size=(target_h, target_w), mode="bicubic", align_corners=False, antialias=True)
    x_nchw = x_nchw.clamp(0.0, 1.0)

    # Temporal resample to target_frames (smooth linear interp for short clips, even sampling for long)
    if n == 1:
        x_t = x_nchw.repeat(target_frames, 1, 1, 1)
    elif n >= target_frames:
        span = min(n, 124)
        idx = torch.linspace(0, span - 1, target_frames, device=x_nchw.device).round().long()
        x_t = x_nchw[idx]
    else:
        t = torch.linspace(0.0, float(n - 1), target_frames, device=x_nchw.device, dtype=torch.float32)
        i0 = t.floor().long()
        i1 = torch.clamp(i0 + 1, max=n - 1)
        alpha = (t - i0.float()).view(-1, 1, 1, 1)
        x_t = x_nchw[i0] * (1.0 - alpha) + x_nchw[i1] * alpha

    # Convert [target_frames, 3, H, W] in [0, 1] -> [1, 3, target_frames, H, W] in [-1, 1]
    return (x_t.permute(1, 0, 2, 3).unsqueeze(0) * 2.0 - 1.0).contiguous()


def build_prompt_string(
    user_instruction: str = DEFAULT_USER_INSTRUCTION,
    prompt_prefix: str = "[Shot 1]",
    mrope_layout: str = "stage1b_verified",
    bin_timestamps: Sequence[float] = (0.5, 1.5, 2.5),
) -> str:
    """Build the Qwen3-VL chat prompt containing 1,215 `<|video_pad|>` slots.

    Modes:
      - `stage1b_verified`: single `<|vision_start|><|video_pad|>*1215<|vision_end|>` block
        (exact prompt used in our verified 128/128 EOS Stage 1B v2 benchmark).
      - `qwen3vl_timestamped_3bins`: native Qwen3-VL video framing with 3 timestamp-separated
        `<t seconds><|vision_start|><|video_pad|>*405<|vision_end|>` blocks so all 3 temporal
        bins receive full 2D `(15x27)` spatial MRoPE.
    """
    if mrope_layout == "stage1b_verified":
        vis_section = "<|vision_start|>" + ("<|video_pad|>" * NUM_VISION_TOKENS) + "<|vision_end|>"
    elif mrope_layout == "qwen3vl_timestamped_3bins":
        if len(bin_timestamps) != 3:
            raise ValueError(f"Expected 3 bin timestamps, got {len(bin_timestamps)}")
        blocks = [
            f"<{ts:.1f} seconds><|vision_start|>" + ("<|video_pad|>" * PER_BIN_TOKENS) + "<|vision_end|>"
            for ts in bin_timestamps
        ]
        vis_section = "".join(blocks)
    else:
        raise ValueError(f"Unknown mrope_layout '{mrope_layout}'. Use 'stage1b_verified' or 'qwen3vl_timestamped_3bins'.")

    return (
        f"<|im_start|>user\n{vis_section}\n"
        f"{user_instruction}<|im_end|>\n<|im_start|>assistant\n{prompt_prefix}"
    )


def build_qwen3vl_mrope_position_ids(
    input_ids_1d: Sequence[int] | torch.Tensor,
    grid_h_merged: int = TARGET_PATCH_H,
    grid_w_merged: int = TARGET_PATCH_W,
    video_token_id: int = VIDEO_PAD_ID,
    vision_start_id: int = VISION_START_ID,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute exact Qwen3-VL 3D MRoPE `position_ids` of shape `(3, seq_len)` for ComfyUI `Llama2_`.

    Reproduces `Qwen3VLModel.get_rope_index(..., video_grid_thw=[[3, 30, 54]])` to 0-ULP exact
    integer parity for BOTH:
      - `stage1b_verified` (1 `<|vision_start|><|video_pad|>` header -> bin 0 gets 2D 15x27 MRoPE,
        remaining tokens advance sequentially from `prefix + max(1, 15, 27)`), and
      - `qwen3vl_timestamped_3bins` (3 `<|vision_start|><|video_pad|>` headers -> every 405-token
        temporal bin gets its own 2D 15x27 MRoPE block with `t=0` and sequential timestamps).

    Returns `(position_ids [3, seq_len] long, next_decode_pos int)`.
    """
    if isinstance(input_ids_1d, torch.Tensor):
        tokens = input_ids_1d.reshape(-1).tolist()
    else:
        tokens = [int(t) for t in input_ids_1d]

    seq_len = len(tokens)
    per_frame_tokens = grid_h_merged * grid_w_merged

    # Count how many `<|vision_start|><|video_pad|>` spans exist in the sequence
    video_span_starts: list[int] = []
    for idx in range(seq_len - 1):
        if tokens[idx] == vision_start_id and tokens[idx + 1] == video_token_id:
            video_span_starts.append(idx + 1)

    if not video_span_starts:
        pos = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(3, -1).clone()
        return pos, seq_len

    parts: list[torch.Tensor] = []
    st = 0
    for ed in video_span_starts:
        if ed < st:
            continue
        text_len = ed - st
        st_idx = int(parts[-1].max().item()) + 1 if parts else 0
        if text_len > 0:
            parts.append(torch.arange(text_len, dtype=torch.long).unsqueeze(0).expand(3, -1) + st_idx)
        base = st_idx + text_len
        # Exact Qwen3-VL per-frame 2D grid (llm_grid_t = 1, h = 15, w = 27)
        t_index = torch.zeros(per_frame_tokens, dtype=torch.long)
        h_index = torch.arange(grid_h_merged, dtype=torch.long).repeat_interleave(grid_w_merged)
        w_index = torch.arange(grid_w_merged, dtype=torch.long).repeat(grid_h_merged)
        parts.append(torch.stack([t_index, h_index, w_index], dim=0) + base)
        st = ed + per_frame_tokens

    if st < seq_len:
        st_idx = int(parts[-1].max().item()) + 1 if parts else 0
        rem = seq_len - st
        parts.append(torch.arange(rem, dtype=torch.long).unsqueeze(0).expand(3, -1) + st_idx)

    pos = torch.cat(parts, dim=1)
    if pos.shape != (3, seq_len):
        raise RuntimeError(f"MRoPE construction mismatch: got {tuple(pos.shape)}, expected (3, {seq_len})")
    if device is not None:
        pos = pos.to(device=device)
    next_pos = int(pos.max().item()) + 1
    return pos, next_pos


def has_exact_repeat_loop(token_ids: Sequence[int], span: int = 16, repeats: int = 3) -> bool:
    """Detect exact `repeats`-fold repetition of the last `span` generated token IDs."""
    need = span * repeats
    if len(token_ids) < need:
        return False
    tail = list(token_ids[-span:])
    for r in range(2, repeats + 1):
        if list(token_ids[-r * span : -(r - 1) * span]) != tail:
            return False
    return True


def trim_after_shot2(text: str) -> tuple[str, bool]:
    """Strip any hallucinated `[Shot 2]` continuation while preserving the complete `[Shot 1]` prompt."""
    idx = text.find("[Shot 2]")
    if idx != -1:
        return text[:idx].strip(), True
    return text.strip(), False


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    seen_tokens: set[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Deterministic greedy (`temperature <= 1e-4`) or top-k/top-p nucleus sampler."""
    scores = logits.reshape(-1).float().clone()
    if repetition_penalty != 1.0 and seen_tokens:
        idx = torch.tensor(sorted(seen_tokens), dtype=torch.long, device=scores.device)
        vals = scores[idx]
        scores[idx] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)

    if temperature <= 1e-4:
        return int(torch.argmax(scores).item())

    scores = scores / float(temperature)
    if top_k > 0 and top_k < scores.shape[-1]:
        kth = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < kth, float("-inf"))

    probs = F.softmax(scores, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > top_p
        sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        pick = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return int(sorted_idx[pick].item())

    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def compute_audio_shift_for_zero_t(sigma_video: float, shift_video: float = 12.0) -> float:
    """Compute `minimax_h3_sigma_shift_audio` so ComfyUI's `MiniMaxH3Model` sets `t_audio ≈ 0.0`.

    In ComfyUI `comfy/ldm/minimax/model.py`:
      `base = sigma_v / (shift_v + sigma_v * (1 - shift_v))`
      `sigma_a = shift_a * base / (1 + (shift_a - 1) * base)`
      `t_a = 1 - sigma_a`
    Returning `1e9` pushes `sigma_a -> 0.999988`, giving `t_a ≈ 1.2e-5 ≈ 0.0` at `sigma_v = 0.001`,
    matching Stage 1B training (`model_t_video = 0.999, model_t_audio = 0.0`) with zero core edits.
    """
    if sigma_video <= 0.0 or not math.isfinite(sigma_video):
        raise ValueError(f"sigma_video must be finite and positive, got {sigma_video}")
    return 1e9
