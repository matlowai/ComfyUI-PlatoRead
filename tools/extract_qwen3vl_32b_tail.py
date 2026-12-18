#!/usr/bin/env python3
"""Extract a compact single-file 14-layer Qwen3-VL-32B tail (`layers 50..63 + norm + lm_head`)
from a local `Qwen/Qwen3-VL-32B-Instruct` Hugging Face checkpoint directory.

Why:
  MiniMax-H3's standard ComfyUI Text Encoder (`qwen3vl_32b_minimax_h3_*.safetensors`) already
  contains layers `0..49`, but is truncated at layer 50 (no `layers 50..63`, `norm`, or `lm_head`).
  This tool packs ONLY those remaining 14 layers + norm + lm_head into a single compact
  `.safetensors` file for `ComfyUI/models/platoread/` (~12.6 GB BF16 or ~6.5 GB FP8 E4M3FN),
  so `ComfyUI-PlatoRead` reuses your existing H3 CLIP with zero duplicated weights!

Usage:
  python tools/extract_qwen3vl_32b_tail.py \\
    --source /path/to/Qwen3-VL-32B-Instruct \\
    --output /path/to/ComfyUI/models/platoread/qwen3vl_32b_tail_l50_63_bf16.safetensors \\
    --dtype bf16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def extract_tail(source_dir: Path, output_path: Path, dtype_name: str = "bf16") -> int:
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8_e4m3fn": torch.float8_e4m3fn,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from {list(dtype_map)}.")
    out_dtype = dtype_map[dtype_name]

    index_path = source_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Expected Hugging Face sharded index at {index_path}. "
            f"Download Qwen/Qwen3-VL-32B-Instruct (or only shards 11..14 + model.safetensors.index.json)."
        )

    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        if k in ("lm_head.weight", "model.language_model.norm.weight", "model.norm.weight"):
            shard_to_keys.setdefault(shard, []).append(k)
        elif k.startswith("model.language_model.layers.") or k.startswith("model.layers."):
            parts = k.split(".")
            idx_pos = 3 if k.startswith("model.language_model.layers.") else 2
            layer_idx = int(parts[idx_pos])
            if 50 <= layer_idx <= 63:
                shard_to_keys.setdefault(shard, []).append(k)

    if not shard_to_keys:
        raise KeyError(f"No layers 50..63 / norm / lm_head keys found in {index_path}")

    out_sd: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(shard_to_keys.items()):
        shard_path = source_dir / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing required tail shard: {shard_path}")
        print(f"Reading {len(keys):3d} tensors from {shard} ...")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if k == "lm_head.weight":
                    # Keep lm_head & norms in BF16 even when linear blocks are FP8 for clean logits
                    out_sd["model.lm_head.weight"] = t.to(torch.bfloat16 if out_dtype == torch.float8_e4m3fn else out_dtype).contiguous()
                elif k.endswith("norm.weight") and ".layers." not in k:
                    out_sd["model.norm.weight"] = t.to(torch.bfloat16 if out_dtype == torch.float8_e4m3fn else out_dtype).contiguous()
                else:
                    parts = k.split(".")
                    idx_pos = 3 if k.startswith("model.language_model.layers.") else 2
                    new_idx = int(parts[idx_pos]) - 50
                    tail_suffix = ".".join(parts[idx_pos + 1 :])
                    keep_bf16 = "norm" in tail_suffix
                    cast_dt = torch.bfloat16 if (out_dtype == torch.float8_e4m3fn and keep_bf16) else out_dtype
                    out_sd[f"model.layers.{new_idx}.{tail_suffix}"] = t.to(cast_dt).contiguous()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(output_path), metadata={"source": "Qwen/Qwen3-VL-32B-Instruct", "layers": "50..63+norm+lm_head", "dtype": dtype_name})
    size_gb = output_path.stat().st_size / (1024**3)
    print(f"Saved {len(out_sd)} tensors ({size_gb:.2f} GiB) -> {output_path}")
    return len(out_sd)


def main() -> None:
    p = argparse.ArgumentParser(description="Extract Qwen3-VL-32B layers 50..63 + norm + lm_head tail for ComfyUI-PlatoRead")
    p.add_argument("--source", type=Path, required=True, help="Local directory containing Qwen3-VL-32B-Instruct shards & model.safetensors.index.json")
    p.add_argument("--output", type=Path, required=True, help="Output .safetensors path (e.g. ComfyUI/models/platoread/qwen3vl_32b_tail_l50_63_bf16.safetensors)")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp8_e4m3fn"), default="bf16")
    args = p.parse_args()
    extract_tail(args.source, args.output, args.dtype)


if __name__ == "__main__":
    main()
