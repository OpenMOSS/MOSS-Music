"""HF (PyTorch safetensors) -> MLX conversion and 8-bit quantization for MOSS-Music.

Usage:
    python -m moss_music_mlx.convert <hf_model_dir> <out_dir> [--bits 8] [--group-size 64]

The language model, adapters, lm_head and token embeddings are quantized; the audio
encoder is kept at high precision (bf16) to preserve audio fidelity — this is the
"near-lossless" 8-bit recipe. Quantization metadata is written to the output config so
the model reloads with the matching layer structure.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Dict, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .model import MossMusicModel

_CONV = {"conv1", "conv2", "conv3"}
# tokenizer / processor assets copied verbatim so the output dir is self-contained
_ASSETS = (
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "added_tokens.json", "special_tokens_map.json", "chat_template.jinja",
    "preprocessor_config.json", "generation_config.json",
)


def load_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json")) as f:
        return json.load(f)


def _map_key(name: str) -> str:
    if name.startswith("audio_encoder."):
        return name.replace(".self_attn.", ".")  # flat WhisperEncoderLayer
    return name


def hf_to_mlx_weights(model_dir: str, dtype=mx.bfloat16) -> Dict[str, mx.array]:
    """Read the sharded HF checkpoint into MLX arrays with the layout fixes applied."""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    shards = sorted(set(index.values()))
    out: Dict[str, mx.array] = {}
    for shard in shards:
        for name, arr in mx.load(os.path.join(model_dir, shard)).items():
            if "embed_positions.inv_timescales" in name:
                continue  # recomputed deterministically
            parts = name.split(".")
            if (name.startswith("audio_encoder.") and len(parts) > 1 and parts[1] in _CONV
                    and name.endswith(".weight") and arr.ndim == 4):
                arr = arr.transpose(0, 2, 3, 1)  # [out,in,kH,kW] -> NHWC [out,kH,kW,in]
            out[_map_key(name)] = arr.astype(dtype)
    return out


def _quant_predicate(group_size: int):
    def pred(path: str, module: nn.Module):
        if path.startswith("audio_encoder"):
            return False  # keep audio encoder high precision
        if not isinstance(module, (nn.Linear, nn.Embedding)):
            return False
        return module.weight.shape[-1] % group_size == 0
    return pred


def quantize_model(model: MossMusicModel, bits: int = 8, group_size: int = 64) -> MossMusicModel:
    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_quant_predicate(group_size))
    return model


def load_model(model_dir: str, dtype=mx.bfloat16) -> MossMusicModel:
    """Build an un-quantized model straight from an HF checkpoint (for parity checks)."""
    model = MossMusicModel(load_config(model_dir))
    model.load_weights(list(hf_to_mlx_weights(model_dir, dtype=dtype).items()), strict=True)
    mx.eval(model.parameters())
    return model


def _resolve_eos_ids(model_dir: str, config: dict) -> list:
    """Collect stop-token ids from generation_config.json (preferred) and config,
    normalizing the int-or-list eos_token_id shapes Qwen3 checkpoints use."""
    ids = set()
    sources = [config, config.get("language_config", {}) or {}]
    gen_path = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(gen_path):
        with open(gen_path) as f:
            sources.insert(0, json.load(f))
    for src in sources:
        eos = src.get("eos_token_id")
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            ids.update(int(e) for e in eos)
    return sorted(ids)


def load_pretrained(out_dir: str) -> MossMusicModel:
    """Load a converted (possibly quantized) MLX model directory."""
    with open(os.path.join(out_dir, "config.json")) as f:
        config = json.load(f)
    model = MossMusicModel(config)
    q = config.get("quantization")
    if q:
        nn.quantize(model, group_size=q["group_size"], bits=q["bits"],
                    class_predicate=_quant_predicate(q["group_size"]))
    model.load_weights(os.path.join(out_dir, "model.safetensors"))
    model.eos_token_ids = _resolve_eos_ids(out_dir, config)
    mx.eval(model.parameters())
    return model


def convert(model_dir: str, out_dir: str, bits: Optional[int] = 8, group_size: int = 64):
    config = load_config(model_dir)
    model = MossMusicModel(config)
    model.load_weights(list(hf_to_mlx_weights(model_dir, dtype=mx.bfloat16).items()), strict=True)

    quantization = None
    if bits:
        quantize_model(model, bits=bits, group_size=group_size)
        quantization = {"group_size": group_size, "bits": bits}

    os.makedirs(out_dir, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.eval(weights)
    mx.save_safetensors(os.path.join(out_dir, "model.safetensors"), weights)

    if quantization:
        config["quantization"] = quantization
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for a in _ASSETS:
        src = os.path.join(model_dir, a)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, a))

    nbytes = sum(v.nbytes for v in weights.values())
    print(f"saved {len(weights)} tensors, {nbytes/1e9:.2f} GB -> {out_dir}"
          + (f"  ({bits}-bit, group {group_size})" if bits else "  (bf16)"))
    if bits:
        # quantized layers carry a `.scales` tensor; report coverage so the size/
        # quality claims are auditable and a silently-skipped large layer is visible.
        quant = sorted(k[:-len(".scales")] for k in weights if k.endswith(".scales"))
        print(f"  quantized {len(quant)} layers (audio_encoder kept bf16)")
        skipped = [k[:-len(".weight")] for k in weights
                   if k.endswith(".weight") and not k.startswith("audio_encoder")
                   and k[:-len(".weight")] + ".scales" not in weights
                   and any(t in k for t in ("proj", "lm_head", "embed_tokens"))]
        if skipped:
            print(f"  WARNING: {len(skipped)} projection/embedding layers left bf16: {skipped[:6]}")


def main():
    p = argparse.ArgumentParser(description="Convert MOSS-Music HF checkpoint to MLX")
    p.add_argument("model_dir")
    p.add_argument("out_dir")
    p.add_argument("--bits", type=int, default=8, help="quantization bits (0 = bf16, no quant)")
    p.add_argument("--group-size", type=int, default=64)
    args = p.parse_args()
    convert(args.model_dir, args.out_dir, bits=(args.bits or None), group_size=args.group_size)


if __name__ == "__main__":
    main()
