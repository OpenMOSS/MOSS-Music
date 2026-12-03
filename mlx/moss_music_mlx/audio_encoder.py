"""MLX port of the MOSS-Music audio encoder.

Mirrors ``MossMusicEncoder`` in ``src/modeling_moss_music.py``: a Conv2d stem that
downsamples the 128-bin log-mel spectrogram 8x in both axes, followed by a stack of
Whisper-style transformer encoder layers. Hidden states at the configured
``deepstack_encoder_layer_indexes`` are tapped and returned for DeepStack injection.

Layout note: PyTorch Conv2d is NCHW with weight [out, in, kH, kW]; MLX Conv2d is
NHWC with weight [out, kH, kW, in]. The converter handles the weight transpose; here
we just feed NHWC activations and undo the layout to match the reference flatten order
(channel-outer, freq-inner) before the stem projection.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


def sinusoid_position_embedding(seq_len: int, dim: int) -> mx.array:
    """Recompute Whisper-style sinusoid positions (matches SinusoidsPositionEmbedding).

    Recomputed rather than loaded: the reference registers ``inv_timescales`` as a
    non-persistent buffer, so we reproduce it deterministically instead of relying on
    the checkpoint.
    """
    half = dim // 2
    log_timescale_increment = math.log(10000.0) / (half - 1)
    inv_timescales = mx.exp(-log_timescale_increment * mx.arange(half))
    scaled_time = mx.arange(seq_len)[:, None] * inv_timescales[None, :]
    pos = mx.concatenate([mx.sin(scaled_time), mx.cos(scaled_time)], axis=1)
    return pos[None]  # [1, seq_len, dim]


class WhisperEncoderLayer(nn.Module):
    """Whisper encoder layer: LN -> self-attention -> residual, then LN -> FFN ->
    residual (matches transformers' WhisperEncoderLayer; k_proj has no bias)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.self_attn_layer_norm = nn.LayerNorm(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)  # Whisper k_proj has no bias
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.final_layer_norm = nn.LayerNorm(d_model, eps=eps)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def _attn(self, x: mx.array, mask: Optional[mx.array]) -> mx.array:
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.out_proj(out)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        residual = x
        x = self.self_attn_layer_norm(x)
        x = residual + self._attn(x, mask)

        residual = x
        x = self.final_layer_norm(x)
        x = residual + self.fc2(nn.gelu(self.fc1(x)))
        return x


def _conv3_downsample_len(length: int) -> int:
    """Length after 3 stride-2, pad-1, kernel-3 convolutions."""
    for _ in range(3):
        length = (length - 1) // 2 + 1
    return length


class MossMusicAudioEncoder(nn.Module):
    """Chunked (windowed) audio encoder.

    The reference processes the mel spectrogram in independent windows of
    ``n_window * 2`` frames: each window goes through the conv stem and the full
    transformer stack on its own (attention is block-diagonal across windows). Per
    the checkpoint, ``n_window`` defaults to 200 -> 400-frame windows -> 50
    downsampled tokens each; the tail window is shorter and padding-masked.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        d_model = cfg["d_model"]
        dh = cfg["downsample_hidden_size"]
        # configured tap order is authoritative (mergers pair with it positionally)
        self.deepstack_indexes = list(cfg.get("deepstack_encoder_layer_indexes") or [])
        self.deepstack_set = set(self.deepstack_indexes)
        self.chunk_frames = int(cfg.get("n_window", 200)) * 2
        # windows are processed in sub-batches to bound peak memory on long audio
        # (mirrors the reference's conv_chunksize OOM fix); numerically identical.
        self.conv_chunksize = int(cfg.get("conv_chunksize", 64))

        # NHWC Conv2d stem: 1 -> dh -> dh -> dh, stride 2, pad 1.
        self.conv1 = nn.Conv2d(1, dh, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(dh, dh, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(dh, dh, kernel_size=3, stride=2, padding=1)
        # 128 mel bins / 8 = 16 freq rows after the stem.
        self.stem_proj = nn.Linear(dh * (cfg["num_mel_bins"] // cfg["downsample_rate"]), d_model)

        self.layers = [
            WhisperEncoderLayer(d_model, cfg["encoder_attention_heads"],
                                cfg["encoder_ffn_dim"], cfg["layer_norm_eps"])
            for _ in range(cfg["encoder_layers"])
        ]
        self.layer_norm = nn.LayerNorm(d_model, eps=cfg["layer_norm_eps"])
        # reference applies out_proj to last_hidden + deepstack taps only when
        # output_dim != d_model; Identity (no params) otherwise.
        out_dim = cfg.get("output_dim", d_model)
        self.out_proj = nn.Linear(d_model, out_dim, bias=False) if out_dim != d_model else None
        self.d_model = d_model

    def _stem(self, batch: mx.array) -> mx.array:
        """[n_chunks, n_mels, chunk_frames] -> [n_chunks, T_ds, d_model]."""
        x = batch[..., None]  # NHWC: [n_chunks, n_mels, chunk_frames, 1]
        x = nn.gelu(self.conv1(x))
        x = nn.gelu(self.conv2(x))
        x = nn.gelu(self.conv3(x))  # [n_chunks, F=16, T_ds, C=dh]
        B, Fr, Tds, C = x.shape
        # reference permute(0,3,1,2).flatten(2): channel outer, freq inner
        x = x.transpose(0, 2, 3, 1).reshape(B, Tds, C * Fr)
        x = self.stem_proj(x)
        return x + sinusoid_position_embedding(x.shape[1], self.d_model).astype(x.dtype)

    def __call__(self, mel: mx.array, feature_len: Optional[int] = None
                 ) -> Tuple[mx.array, List[mx.array]]:
        """mel: [1, n_mels, T] or [n_mels, T] -> ([1, N_valid, d], deepstack list)."""
        if mel.ndim == 3:
            mel = mel[0]
        n_mels, total = mel.shape
        if feature_len is None:
            feature_len = total
        cf = self.chunk_frames

        # Split [n_mels, T] into chunk_frames windows; pad the tail to chunk_frames.
        lengths, off = [], 0
        while off < feature_len:
            lengths.append(min(cf, feature_len - off))
            off += cf
        chunks, off = [], 0
        for L in lengths:
            c = mel[:, off:off + L]
            if L < cf:
                c = mx.pad(c, [(0, 0), (0, cf - L)])
            chunks.append(c)
            off += L
        dlens = [_conv3_downsample_len(L) for L in lengths]

        # process windows in sub-batches of conv_chunksize; attention is block-diagonal
        # per window so this is identical to one big batch, with bounded peak memory.
        last_parts: List[mx.array] = []
        deep_parts = {idx: [] for idx in self.deepstack_indexes}
        for s in range(0, len(chunks), self.conv_chunksize):
            sub_dlens = dlens[s:s + self.conv_chunksize]
            x = self._stem(mx.stack(chunks[s:s + self.conv_chunksize], axis=0))
            col = mx.arange(x.shape[1])[None, :]
            valid = col < mx.array(sub_dlens)[:, None]
            mask = mx.where(valid[:, None, None, :], 0.0, -1e9).astype(x.dtype)

            captured = {}
            for i, layer in enumerate(self.layers):
                x = layer(x, mask=mask)
                if i in self.deepstack_set:
                    captured[i] = x
            x = self.layer_norm(x)
            for j, dl in enumerate(sub_dlens):
                last_parts.append(x[j, :dl])
            for idx in self.deepstack_indexes:
                for j, dl in enumerate(sub_dlens):
                    deep_parts[idx].append(captured[idx][j, :dl])

        def finish(parts: List[mx.array]) -> mx.array:
            g = mx.concatenate(parts, axis=0)[None]       # [1, N_valid, d]
            return self.out_proj(g) if self.out_proj is not None else g

        return finish(last_parts), [finish(deep_parts[idx]) for idx in self.deepstack_indexes]
