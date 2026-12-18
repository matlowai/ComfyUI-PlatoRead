"""CPU unit & integration tests for ComfyUI-PlatoRead against REAL ComfyUI core modules.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`) with zero GPU allocation:
  1. Stage 1B exact math parity: `pool_dit_video_tokens_to_3x15x27` & `project_dit_features_to_qwen_slots`
  2. Real Stage 1B FP16 `.safetensors` bridge loading & auto-detection (B30+B35 & B30, when on disk)
  3. Exact Qwen3-VL 3D MRoPE parity for BOTH `stage1b_verified` and `qwen3vl_timestamped_3bins`
  4. Real ComfyUI `MiniMaxH3Model` + `ModelPatcher` hook capture (`("double_block", 30/35)`),
     early-exit skipping trailing blocks, and `t_a ≈ 0.0` audio-shift math
  5. Real ComfyUI `Llama2_` split `head(0..N-1) + tail(N..M-1 + norm + lm_head)` decoding
     with DeepStack residual injection, 3D MRoPE, natural EOS stopping, repeat-loop guard,
     and strict assertion that `self.visual` (ViT) raises `AssertionError` if ever called!
  6. Compact & sharded tail checkpoint loader + `extract_qwen3vl_32b_tail.py` round-trip
  7. Node registration (`NODE_CLASS_MAPPINGS`), `INPUT_TYPES` schema, workflow JSON validity,
     and public-repo hygiene scan.
"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

# Ensure ComfyUI core and ComfyUI-PlatoRead package are importable
REPO_DIR = Path(__file__).resolve().parents[1]
COMFY_DIR = Path("/mnt/work/ai/apps/ComfyUI")
if COMFY_DIR.is_dir() and str(COMFY_DIR) not in sys.path:
    sys.path.insert(0, str(COMFY_DIR))

# Tell ComfyUI core to stay strictly CPU-only when running under CUDA_VISIBLE_DEVICES=""
import comfy.cli_args

if not torch.cuda.is_available():
    comfy.cli_args.args.cpu = True

# Load ComfyUI-PlatoRead as an importable package regardless of directory hyphenation
import importlib
import importlib.util

PKG_NAME = "comfyui_platoread"
if PKG_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        REPO_DIR / "__init__.py",
        submodule_search_locations=[str(REPO_DIR)],
    )
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = pkg
    spec.loader.exec_module(pkg)

init_mod = sys.modules[PKG_NAME]
core = importlib.import_module(f"{PKG_NAME}.platoread_core")
nodes_mod = importlib.import_module(f"{PKG_NAME}.nodes")

import comfy.ldm.minimax.model as h3_mod
import comfy.model_patcher
import comfy.ops
from comfy.text_encoders.llama import BaseGenerate, Llama2_, Qwen3VL_32BConfig
from transformers import Qwen2Tokenizer


# ==============================================================================
#  1. STAGE 1B MATH PARITY & ARBITRARY RESOLUTION HANDLING
# ==============================================================================


def test_temporal_pool_exact_stage1b_parity():
    """Exact parity with `s1b_02_extract_and_stream_fit.py::temporal_pool_mean_and_vel`."""
    torch.manual_seed(0)
    grid = torch.randn(22, 15, 27, 64, dtype=torch.bfloat16)
    flat = grid.reshape(22 * 15 * 27, 64)

    # Reference Stage 1B formula
    ref = torch.stack(
        [grid[a:b].float().mean(dim=0) for a, b in ((0, 7), (7, 15), (15, 22))],
        dim=0,
    ).reshape(1215, 64)

    got = core.pool_dit_video_tokens_to_3x15x27(flat, latent_t=22, patch_h=15, patch_w=27)
    assert tuple(got.shape) == (1215, 64)
    assert torch.allclose(got, ref, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("t,h,w", [(1, 15, 27), (2, 15, 27), (12, 10, 18), (37, 20, 36)])
def test_temporal_pool_arbitrary_shapes(t: int, h: int, w: int):
    x = torch.randn(t * h * w, 32)
    out = core.pool_dit_video_tokens_to_3x15x27(x, latent_t=t, patch_h=h, patch_w=w)
    assert tuple(out.shape) == (1215, 32)
    assert torch.isfinite(out).all()


def test_audio_shift_hits_zero_t_audio():
    """Verify `minimax_h3_sigma_shift_audio` produces t_v = 0.999 and t_a ≈ 0.0 in ComfyUI."""
    sigma_v = torch.tensor(0.001, dtype=torch.float32)
    shift_a = core.compute_audio_shift_for_zero_t(0.001)
    sigma_a = float(h3_mod.time_shift_sigma(sigma_v, 12.0, shift_a).item())
    t_a = 1.0 - sigma_a
    assert 0.0 <= t_a < 1e-4, f"Expected t_a ≈ 0.0, got {t_a}"


def test_prepare_frames_for_h3_vae_shapes_and_range():
    # Short 12-frame portrait clip -> center-cropped & temporally interpolated to [1, 3, 73, 480, 864] in [-1, 1]
    imgs = torch.rand(12, 640, 360, 3)
    out = core.prepare_frames_for_h3_vae(imgs)
    assert tuple(out.shape) == (1, 3, 73, 480, 864)
    assert float(out.min()) >= -1.0001 and float(out.max()) <= 1.0001


# ==============================================================================
#  2. EXACT QWEN3-VL 3D MROPE & PROMPT FORMATTING
# ==============================================================================


def test_mrope_exact_parity_both_layouts():
    tok_dir = COMFY_DIR / "comfy" / "text_encoders" / "qwen25_tokenizer"
    tok = Qwen2Tokenizer.from_pretrained(str(tok_dir))

    # Mode A: stage1b_verified (exact match to verified Stage 1B v2 benchmark)
    s1 = core.build_prompt_string(mrope_layout="stage1b_verified")
    ids1 = tok.encode(s1, add_special_tokens=False)
    assert sum(1 for x in ids1 if x == core.VIDEO_PAD_ID) == 1215
    pos1, next1 = core.build_qwen3vl_mrope_position_ids(ids1)
    assert pos1.shape == (3, len(ids1))
    # Prefix tokens 0..3 (<|im_start|>, user, \n, <|vision_start|>)
    assert pos1[:, :4].tolist() == [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]
    # First visual block (405 tokens): t=4 constant, h=4..18, w=4..30
    assert pos1[:, 4].tolist() == [4, 4, 4]
    assert pos1[:, 4 + 26].tolist() == [4, 4, 30]
    assert pos1[:, 4 + 27].tolist() == [4, 5, 4]
    assert pos1[:, 4 + 404].tolist() == [4, 18, 30]
    # Next token after 15x27 block advances from 4 + 27 = 31 (exact Qwen3VLModel.get_rope_index parity!)
    assert pos1[:, 4 + 405].tolist() == [31, 31, 31]
    assert next1 == int(pos1.max().item()) + 1

    # Mode B: qwen3vl_timestamped_3bins (3 separate 405-token 2D blocks!)
    s2 = core.build_prompt_string(mrope_layout="qwen3vl_timestamped_3bins")
    ids2 = tok.encode(s2, add_special_tokens=False)
    assert sum(1 for x in ids2 if x == core.VIDEO_PAD_ID) == 1215
    pos2, next2 = core.build_qwen3vl_mrope_position_ids(ids2)
    assert pos2.shape == (3, len(ids2))
    # Verify all 3 `<|vision_start|><|video_pad|>` spans have 2D spatial grids (t constant, w spans 27)
    starts = [i + 1 for i in range(len(ids2) - 1) if ids2[i] == core.VISION_START_ID and ids2[i + 1] == core.VIDEO_PAD_ID]
    assert len(starts) == 3
    for st in starts:
        base = int(pos2[0, st].item())
        assert (pos2[0, st : st + 405] == base).all()
        assert int(pos2[1, st + 404].item()) == base + 14
        assert int(pos2[2, st + 404].item()) == base + 26
    assert next2 == int(pos2.max().item()) + 1


def test_decoding_guardrails():
    assert core.trim_after_shot2("[Shot 1] A wolf leaps. [Shot 2] Fade out.") == ("[Shot 1] A wolf leaps.", True)
    assert core.trim_after_shot2("[Shot 1] A wolf leaps.") == ("[Shot 1] A wolf leaps.", False)
    loop_ids = [1, 2, 3] + list(range(10, 26)) * 3
    assert core.has_exact_repeat_loop(loop_ids) is True
    assert core.has_exact_repeat_loop(loop_ids[:-1]) is False


# ==============================================================================
#  3. BRIDGE LOADING & REAL WEIGHTS SMOKE TEST
# ==============================================================================


def test_bridge_load_and_projection_roundtrip(tmp_path: Path):
    torch.manual_seed(7)
    d_in, d_out = 5376, 64  # test B30 auto-detect (out_dim small for fast synthetic check)
    # Use out_dim=5120? Let's test synthetic 5376 -> 16 first (loader allows any consistent out_dim)
    tensors = {}
    for t in core.TARGET_KEYS:
        tensors[f"{t}__W"] = torch.randn(d_in, d_out, dtype=torch.float16) * 0.01
        tensors[f"{t}__mu_x"] = torch.randn(d_in, dtype=torch.float32)
        tensors[f"{t}__mu_y"] = torch.randn(d_out, dtype=torch.float32)
    fp = tmp_path / "synthetic_b30.safetensors"
    save_file(tensors, str(fp))

    br = core.load_platoread_bridge(fp)
    assert br.hook_blocks == (30,)
    assert br.mode == "dit_b30"

    toks = torch.randn(22 * 15 * 27, d_in)
    slots = core.project_dit_features_to_qwen_slots({30: toks}, br, latent_t=22, patch_h=15, patch_w=27)
    x_pool = core.pool_dit_video_tokens_to_3x15x27(toks, 22, 15, 27)
    ref_emb = tensors["vit_emb__mu_y"].unsqueeze(0) + (x_pool - tensors["vit_emb__mu_x"].unsqueeze(0)) @ tensors["vit_emb__W"].float()
    assert torch.allclose(slots["vit_emb"], ref_emb, atol=1e-5)


def test_real_stage1b_bridge_files_if_present():
    base = Path("/mnt/weights/ai/platos_key_h3_stage1b")
    f_b30_35 = base / "platos_key_stage1b_dit_b30_b35_fp16.safetensors"
    f_b30 = base / "platos_key_stage1b_b30_fp16.safetensors"
    if not (f_b30_35.is_file() and f_b30.is_file()):
        pytest.skip("Real Stage 1B bridge files not present on this host")

    b35 = core.load_platoread_bridge(f_b30_35)
    assert b35.hook_blocks == (30, 35)
    assert b35.in_dim == 10752 and b35.out_dim == 5120

    b30 = core.load_platoread_bridge(f_b30)
    assert b30.hook_blocks == (30,)
    assert b30.in_dim == 5376 and b30.out_dim == 5120


# ==============================================================================
#  4. REAL COMFYUI MINIMAX-H3 MODEL HOOK + EARLY EXIT TEST
# ==============================================================================


class _TinyBaseModelWrapper(torch.nn.Module):
    """Minimal ComfyUI BaseModel shim wrapping a real `MiniMaxH3Model` for ModelPatcher."""

    def __init__(self, diffusion_model: torch.nn.Module):
        super().__init__()
        self.diffusion_model = diffusion_model
        self.model_config = types.SimpleNamespace(unet_config={})

    def get_dtype_inference(self):
        return torch.float32

    def memory_required(self, input_shape):
        return 0


def test_real_comfyui_minimax_h3_hook_and_early_exit():
    """Run REAL ComfyUI `MiniMaxH3Model` + `ModelPatcher`, hook blocks 1 & 2, and assert block 3 is skipped!"""
    torch.manual_seed(123)
    hidden = 32
    dit = h3_mod.MiniMaxH3Model(
        hidden_size=hidden,
        num_layers=4,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_hidden_size=64,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=hidden,
        timestep_input_dim=16,
        time_embed_hidden_size=32,
        time_embed_dim=16,
        rope_inv_freq_len=2,  # 3 axes * 2 * 2 = 12 <= head_dim(16)
        dtype=torch.float32,
        device=torch.device("cpu"),
        operations=comfy.ops.disable_weight_init,
    )
    # Initialize parameters deterministically so nothing is NaN/uninitialized (and inference-only like ComfyUI checkpoints)
    with torch.no_grad():
        for p in dit.parameters():
            p.normal_(0.0, 0.02)
        dit.rope.inv_freq.copy_(torch.tensor([1.0, 0.1], dtype=torch.float32))
    dit.requires_grad_(False)
    dit.eval()

    # Poison block 3 to prove early-exit skips every block after max(hook_blocks)!
    block3_called = {"called": False}
    orig_b3 = dit.blocks[3].forward

    def _poison_b3(*args, **kwargs):
        block3_called["called"] = True
        raise AssertionError("Block 3 should have been skipped by _PlatoReadEarlyStop!")

    dit.blocks[3].forward = _poison_b3

    wrapper = _TinyBaseModelWrapper(dit)
    patcher = comfy.model_patcher.ModelPatcher(wrapper, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    # Tiny bridge matching hook_blocks=(1, 2) -> in_dim=2*hidden=64, out_dim=16
    br = core.PlatoReadBridge(
        name="tiny_test_b1_b2",
        in_dim=hidden * 2,
        out_dim=16,
        hook_blocks=(1, 2),
        weights={t: torch.randn(hidden * 2, 16) * 0.05 for t in core.TARGET_KEYS},
        mu_x={t: torch.zeros(hidden * 2) for t in core.TARGET_KEYS},
        mu_y={t: torch.zeros(16) for t in core.TARGET_KEYS},
    )

    # Zero-pixel fake CLIP returning [1, 4, hidden] text states
    class _StubClip:
        def tokenize(self, text):
            return text

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros(1, 4, hidden, dtype=torch.float32), {"minimax_token_tags": torch.ones(4, dtype=torch.long)}]]

    # Feed zero-pixel latent [1, 24, 3, 4, 6] (patch_h=2, patch_w=3)
    latent = {"samples": torch.randn(1, 24, 3, 4, 6, dtype=torch.float32)}
    slots = nodes_mod.extract_platoread_slots(
        patcher,
        br,
        clip=_StubClip(),
        latent=latent,
        sigma_probe=0.001,
        noise_seed=42,
    )

    assert block3_called["called"] is False, "Early-exit failed to skip trailing DiT blocks!"
    assert tuple(slots["vit_emb"].shape) == (1215, 16)
    assert len(slots["deepstack"]) == 3
    assert all(tuple(d.shape) == (1215, 16) for d in slots["deepstack"])
    assert torch.isfinite(slots["vit_emb"]).all()
    assert slots["meta"]["zero_pixel_input"] is True
    # Confirm original patcher was NOT mutated
    assert "patches_replace" not in patcher.model_options.get("transformer_options", {})
    dit.blocks[3].forward = orig_b3


# ==============================================================================
#  5. REAL COMFYUI LLAMA2_ SPLIT HEAD+TAIL DECODER (ZERO ViT ASSERTION!)
# ==============================================================================


@dataclass
class _TinyQwen3VLHeadCfg(Qwen3VL_32BConfig):
    vocab_size: int = 152000
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 3
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    rope_dims = [2, 3, 3]  # sums to head_dim/2 = 8 (interleaved_mrope=True!)
    interleaved_mrope = True
    fixed_kv: bool = False
    graph_dynamic_vbar_blocks = False
    prefetch_dynamic_vbars = False
    final_norm: bool = False
    lm_head: bool = False


@dataclass
class _TinyQwen3VLTailCfg(_TinyQwen3VLHeadCfg):
    num_hidden_layers: int = 2
    final_norm: bool = True
    lm_head: bool = True


def test_real_comfyui_split_head_tail_decode_zero_vit():
    """Run REAL ComfyUI `Llama2_` head (3 layers) + tail (2 layers + norm + lm_head) on CPU.

    Verifies:
      - `visual` (ViT) raises AssertionError if ever touched -> proves 100% Zero-ViT execution!
      - DeepStack residuals inject cleanly into head layers 0, 1, 2
      - 3D MRoPE (`stage1b_verified` AND `qwen3vl_timestamped_3bins`) works end-to-end
      - Stops naturally on EOS `<|im_end|>` token and returns full telemetry!
    """
    torch.manual_seed(99)
    tok_dir = COMFY_DIR / "comfy" / "text_encoders" / "qwen25_tokenizer"
    hf_tok = Qwen2Tokenizer.from_pretrained(str(tok_dir))

    head_cfg = _TinyQwen3VLHeadCfg()
    tail_cfg = _TinyQwen3VLTailCfg()

    head_lm = Llama2_(head_cfg, device=torch.device("cpu"), dtype=torch.float32, ops=comfy.ops.disable_weight_init)
    with torch.no_grad():
        for p in head_lm.parameters():
            p.zero_()
        # Orthogonal unit embeddings so residual stream routes prefill -> word_tid (" cinematic") -> IM_END_ID (EOS)
        prompt_last_tid = hf_tok.encode("[Shot 1]", add_special_tokens=False)[-1]
        word_tid = hf_tok.encode(" cinematic", add_special_tokens=False)[0]
        head_lm.embed_tokens.weight[prompt_last_tid, 0] = 1.0
        head_lm.embed_tokens.weight[word_tid, 1] = 1.0
    head_lm.requires_grad_(False)
    head_lm.eval()

    class _PoisonViT(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("ViT MUST NEVER BE CALLED in PlatoRead!")

    class _HeadTransformer(BaseGenerate, torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.visual = _PoisonViT()

    head_transformer = _HeadTransformer(head_lm)
    clip_stub = types.SimpleNamespace(
        cond_stage_model=types.SimpleNamespace(qwen3vl_32b=types.SimpleNamespace(transformer=head_transformer)),
        tokenizer=types.SimpleNamespace(qwen3vl_32b=types.SimpleNamespace(tokenizer=hf_tok)),
        patcher=types.SimpleNamespace(load_device=torch.device("cpu")),
        load_model=lambda: None,
    )

    tail_wrapper = nodes_mod.Qwen3VL32BTailModel(
        config=tail_cfg,
        device=torch.device("cpu"),
        dtype=torch.float32,
        operations=comfy.ops.disable_weight_init,
    )
    with torch.no_grad():
        for p in tail_wrapper.parameters():
            p.zero_()
        tail_wrapper.model.norm.weight.fill_(1.0)
        tail_wrapper.model.lm_head.weight[word_tid, 0] = 10.0
        tail_wrapper.model.lm_head.weight[core.IM_END_ID, 1] = 10.0
    tail_wrapper.requires_grad_(False)
    tail_wrapper.eval()
    tail_patcher = comfy.model_patcher.ModelPatcher(
        tail_wrapper,
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )

    slots = {
        "vit_emb": torch.randn(1215, 64, dtype=torch.float32),
        "deepstack": [torch.randn(1215, 64, dtype=torch.float32) for _ in range(3)],
        "meta": {"bridge_mode": "dit_b30_b35", "zero_pixel_input": True},
    }

    # First confirm connecting 50-layer head WITHOUT tail raises crystal-clear error
    with pytest.raises(ValueError, match="PlatoReadQwen3VL32BTailLoader"):
        nodes_mod.decode_prompt_from_slots(slots, clip_stub, tail=None, max_new_tokens=256)

    # Confirm max_new_tokens < 256 is refused (prevents silent truncation bug!)
    with pytest.raises(ValueError, match="below the safe minimum"):
        nodes_mod.decode_prompt_from_slots(slots, clip_stub, tail=tail_patcher, max_new_tokens=96)

    # Run full split head+tail decode (prefill + KV-cached token step + EOS!) in BOTH MRoPE modes
    for mode in ("stage1b_verified", "qwen3vl_timestamped_3bins"):
        clean, raw, telem = nodes_mod.decode_prompt_from_slots(
            slots,
            clip_stub,
            tail=tail_patcher,
            mrope_layout=mode,
            max_new_tokens=256,
            temperature=0.0,
        )
        assert clean == "[Shot 1] cinematic"
        assert telem["n_generated_tokens"] == 1
        assert telem["natural_eos"] is True
        assert telem["stop_reason"] == "eos"
        assert telem["split_head_tail"] is True
        assert telem["mrope_layout"] == mode


# ==============================================================================
#  6. TAIL LOADER (SHARDED HF INDEX & COMPACT SINGLE FILE) ROUND-TRIP
# ==============================================================================


def test_tail_loader_sharded_and_compact_roundtrip(tmp_path: Path):
    """Verify `_collect_tail_state_dict_from_safetensors` reads ONLY layers 50..63 + norm + lm_head."""
    cfg = _TinyQwen3VLTailCfg()
    ref_tail = nodes_mod.Qwen3VL32BTailModel(
        config=cfg,
        device=torch.device("cpu"),
        dtype=torch.float32,
        operations=comfy.ops.disable_weight_init,
    )
    with torch.no_grad():
        for p in ref_tail.parameters():
            p.normal_(0.0, 0.02)

    # Build a fake HF sharded directory with layer 49 (ignored!) and layers 50..51 + norm + lm_head
    hf_dir = tmp_path / "hf_qwen"
    hf_dir.mkdir()
    shard0 = {"model.language_model.layers.49.input_layernorm.weight": torch.ones(64)}
    shard1 = {}
    for k, v in ref_tail.state_dict().items():
        if k == "model.lm_head.weight":
            shard1["lm_head.weight"] = v
        elif k == "model.norm.weight":
            shard1["model.language_model.norm.weight"] = v
        elif k.startswith("model.layers."):
            parts = k.split(".")
            idx = int(parts[2]) + 50
            shard1["model.language_model.layers." + str(idx) + "." + ".".join(parts[3:])] = v

    save_file(shard0, str(hf_dir / "model-00010-of-00011.safetensors"))
    save_file(shard1, str(hf_dir / "model-00011-of-00011.safetensors"))
    wm = {k: "model-00010-of-00011.safetensors" for k in shard0}
    wm.update({k: "model-00011-of-00011.safetensors" for k in shard1})
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))

    # Load sharded directory with custom tiny config (num_hidden_layers=2 -> layers 50..51)
    patcher_sharded = nodes_mod.load_qwen3vl_32b_tail_patcher(hf_dir, precision="bf16", config=cfg)
    assert len(patcher_sharded.model.model.layers) == 2
    assert patcher_sharded.model.model.norm.weight.dtype == torch.bfloat16

    # Also test FP8 keeps norm & lm_head in BF16 while linear layers are FP8 E4M3FN!
    patcher_fp8 = nodes_mod.load_qwen3vl_32b_tail_patcher(hf_dir, precision="fp8_e4m3fn", config=cfg)
    assert patcher_fp8.model.model.norm.weight.dtype == torch.bfloat16
    assert patcher_fp8.model.model.lm_head.weight.dtype == torch.bfloat16
    assert patcher_fp8.model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float8_e4m3fn

    # Also test compact pre-shifted single-file tail (`layers.0..1`)
    compact_path = tmp_path / "compact_tail.safetensors"
    save_file({k: v for k, v in ref_tail.state_dict().items() if not k.startswith("model.embed_tokens")}, str(compact_path))
    patcher_compact = nodes_mod.load_qwen3vl_32b_tail_patcher(compact_path, precision="auto", config=cfg)
    assert len(patcher_compact.model.model.layers) == 2


# ==============================================================================
#  7. NODE REGISTRATION, WORKFLOW JSON & PUBLIC REPO HYGIENE
# ==============================================================================


def test_node_mappings_and_workflow_json():
    expected = {
        "PlatoReadBridgeLoader",
        "PlatoReadQwen3VL32BTailLoader",
        "PlatoReadExtractSlots",
        "PlatoReadDecodePrompt",
        "PlatoReadVideoToPrompt",
    }
    assert set(init_mod.NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(init_mod.NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected
    for name, cls in init_mod.NODE_CLASS_MAPPINGS.items():
        it = cls.INPUT_TYPES()
        assert "required" in it
        assert hasattr(cls, cls.FUNCTION)

    wf_path = REPO_DIR / "workflows" / "platoread_video_to_prompt_and_rerender.json"
    wf = json.loads(wf_path.read_text())
    node_types = {n["type"] for n in wf["nodes"]}
    assert "PlatoReadBridgeLoader" in node_types
    assert "PlatoReadQwen3VL32BTailLoader" in node_types
    assert "PlatoReadVideoToPrompt" in node_types


def test_public_repo_hygiene():
    import re

    forbidden_literals = ("surgical_1clause_tweak", "/mnt/vault", "/home/dylan", "kvlink")
    forbidden_regex = (re.compile(r"hf_[A-Za-z0-9]{20,}"), re.compile(r"ghp_[A-Za-z0-9]{20,}"))
    for p in REPO_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts or p.name == Path(__file__).name:
            continue
        if p.suffix in (".py", ".md", ".json", ".toml", ".txt"):
            txt = p.read_text(errors="ignore")
            for bad in forbidden_literals:
                assert bad not in txt, f"Forbidden string '{bad}' found in {p.relative_to(REPO_DIR)}"
            for rx in forbidden_regex:
                assert not rx.search(txt), f"Forbidden secret pattern '{rx.pattern}' found in {p.relative_to(REPO_DIR)}"


def test_extract_tail_cli_tool(tmp_path: Path):
    """Verify `tools/extract_qwen3vl_32b_tail.py` extracts layers 50..63 + norm + lm_head cleanly."""
    tool_spec = importlib.util.spec_from_file_location("extract_tail_tool", REPO_DIR / "tools" / "extract_qwen3vl_32b_tail.py")
    assert tool_spec is not None and tool_spec.loader is not None
    tool_mod = importlib.util.module_from_spec(tool_spec)
    tool_spec.loader.exec_module(tool_mod)

    src = tmp_path / "src_qwen"
    src.mkdir()
    shard = {
        "model.language_model.layers.49.input_layernorm.weight": torch.ones(16),
        "model.language_model.layers.50.self_attn.q_proj.weight": torch.randn(16, 16),
        "model.language_model.layers.50.input_layernorm.weight": torch.ones(16),
        "model.language_model.norm.weight": torch.ones(16),
        "lm_head.weight": torch.randn(32, 16),
    }
    save_file(shard, str(src / "model-00014-of-00014.safetensors"))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00014-of-00014.safetensors" for k in shard}})
    )

    out_fp = tmp_path / "tail_fp8.safetensors"
    n_written = tool_mod.extract_tail(src, out_fp, dtype_name="fp8_e4m3fn")
    assert n_written == 4
    from safetensors import safe_open

    with safe_open(str(out_fp), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert keys == {
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.norm.weight",
            "model.lm_head.weight",
        }
        assert f.get_tensor("model.layers.0.self_attn.q_proj.weight").dtype == torch.float8_e4m3fn
        assert f.get_tensor("model.layers.0.input_layernorm.weight").dtype == torch.bfloat16
        assert f.get_tensor("model.norm.weight").dtype == torch.bfloat16
        assert f.get_tensor("model.lm_head.weight").dtype == torch.bfloat16
