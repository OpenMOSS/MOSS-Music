"""MLX inference pipeline for MOSS-Music-8B (audio music understanding)."""
from .model import MossMusicModel
from .convert import (
    load_model,
    load_pretrained,
    convert,
    quantize_model,
    hf_to_mlx_weights,
    load_config,
)

__all__ = [
    "MossMusicModel",
    "load_model",
    "load_pretrained",
    "convert",
    "quantize_model",
    "hf_to_mlx_weights",
    "load_config",
    "generate",
    "stream_generate",
    "generate_ids",
]


def __getattr__(name):
    # Lazy so that `import moss_music_mlx` does not pull in the torch-based
    # processor; only generate/stream_generate/generate_ids need it.
    if name in ("generate", "stream_generate", "generate_ids"):
        from . import generate as _gen
        return getattr(_gen, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
