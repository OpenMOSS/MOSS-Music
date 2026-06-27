"""Artifact-free unit tests for the load-bearing pure logic (no model / torch needed).

Run with: pytest mlx/tests/test_units.py
"""
import os
import sys

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "mlx"))

from moss_music_mlx.audio_encoder import _conv3_downsample_len
from moss_music_mlx.convert import _map_key, _resolve_eos_ids


def _chunk_lengths(feature_len, cf=400):
    lengths, off = [], 0
    while off < feature_len:
        lengths.append(min(cf, feature_len - off))
        off += cf
    return lengths


def test_audio_token_count_invariant():
    """Per-window downsampled tokens must sum to the processor's full-length count,
    so audio_mask placeholders always match the encoder output length."""
    for fl in [1, 8, 50, 399, 400, 401, 799, 800, 801, 1234, 7500, 12000, 36000]:
        per_window = sum(_conv3_downsample_len(L) for L in _chunk_lengths(fl))
        assert per_window == _conv3_downsample_len(fl), fl


def test_map_key_remap():
    f = "audio_encoder.layers.3.self_attn.q_proj.weight"
    assert _map_key(f) == "audio_encoder.layers.3.q_proj.weight"
    # must NOT corrupt the similarly-named layer norm
    assert _map_key("audio_encoder.layers.3.self_attn_layer_norm.weight") == \
        "audio_encoder.layers.3.self_attn_layer_norm.weight"
    # language model keys are untouched
    assert _map_key("language_model.layers.0.self_attn.q_proj.weight") == \
        "language_model.layers.0.self_attn.q_proj.weight"


def test_resolve_eos_ids():
    nodir = "/nonexistent-dir-xyz"
    assert _resolve_eos_ids(nodir, {"eos_token_id": 151645}) == [151645]
    assert _resolve_eos_ids(nodir, {"eos_token_id": [151645, 151643]}) == [151643, 151645]
    # also pulls from language_config
    assert _resolve_eos_ids(nodir, {"language_config": {"eos_token_id": 7}}) == [7]


def _mlx_scatter(h, src, mask):
    """The exact cumsum-scatter used in model.py."""
    mask_row = mask[0]
    idx = mx.maximum(mx.cumsum(mask_row.astype(mx.int32)) - 1, 0)
    gathered = src[0][idx]
    return mx.where(mask_row[:, None], gathered, h[0])[None]


def test_masked_scatter_equivalence():
    """cumsum-scatter must equal PyTorch-style masked_scatter_ (row-major fill)."""
    rng = np.random.default_rng(0)
    D = 4
    patterns = [
        [0, 1, 1, 1, 0],       # contiguous middle
        [1, 1, 0, 0, 0],       # leading audio
        [0, 0, 0, 1, 1],       # trailing audio
        [1, 0, 1, 0, 1],       # interleaved
        [1, 1, 1, 1, 1],       # all audio
    ]
    for p in patterns:
        mask = np.array([p], dtype=bool)
        n = int(mask.sum())
        h = rng.standard_normal((1, len(p), D)).astype(np.float32)
        src = rng.standard_normal((1, n, D)).astype(np.float32)
        ref = h.copy()
        ref[0, mask[0]] = src[0]  # numpy row-major masked scatter
        got = np.asarray(_mlx_scatter(mx.array(h), mx.array(src), mx.array(mask)))
        assert np.allclose(got, ref, atol=1e-6), p
