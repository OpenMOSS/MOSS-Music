"""MLX MossMusicModel: audio encoder + adapters fused into a Qwen3 LLM.

Audio features replace the ``<|AUDIO|>`` placeholder embeddings (masked scatter),
and DeepStack features are added to the hidden states at those positions after each
of the first ``len(deepstack mergers)`` decoder layers. The Qwen3 stack itself is
reused verbatim from ``mlx_lm`` (attention, RoPE, q/k-norm, RMSNorm).
"""
from __future__ import annotations

from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import ModelArgs as Qwen3Args, Qwen3Model
from mlx_lm.models.base import create_attention_mask

from .audio_encoder import MossMusicAudioEncoder
from .adapters import GatedMLP


def _qwen3_args(lc: dict) -> Qwen3Args:
    return Qwen3Args(
        model_type="qwen3",
        hidden_size=lc["hidden_size"],
        num_hidden_layers=lc["num_hidden_layers"],
        intermediate_size=lc["intermediate_size"],
        num_attention_heads=lc["num_attention_heads"],
        rms_norm_eps=lc["rms_norm_eps"],
        vocab_size=lc["vocab_size"],
        num_key_value_heads=lc["num_key_value_heads"],
        max_position_embeddings=lc["max_position_embeddings"],
        rope_theta=lc["rope_theta"],
        head_dim=lc["head_dim"],
        tie_word_embeddings=lc.get("tie_word_embeddings", False),
        rope_scaling=lc.get("rope_scaling"),
    )


class MossMusicModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        ac = config["audio_config"]
        lc = config["language_config"]
        self.audio_token_id = int(config.get("audio_token_id", 151654))

        self.audio_encoder = MossMusicAudioEncoder(ac)
        self.audio_adapter = GatedMLP(ac["output_dim"], config["adapter_hidden_size"], lc["hidden_size"])

        k = len(ac.get("deepstack_encoder_layer_indexes") or [])
        if config.get("deepstack_num_inject_layers") is not None:
            k = min(k, int(config["deepstack_num_inject_layers"]))
        self.deepstack_audio_merger_list = [
            GatedMLP(ac["output_dim"], config["adapter_hidden_size"], lc["hidden_size"])
            for _ in range(k)
        ]

        self.language_model = Qwen3Model(_qwen3_args(lc))
        self.lm_head = nn.Linear(lc["hidden_size"], lc["vocab_size"], bias=False)

    @staticmethod
    def _scatter(h: mx.array, src: mx.array, mask_row: mx.array, idx: mx.array, add: bool) -> mx.array:
        """Place/add src[0, k] into h[0, j] for the k-th audio position j."""
        gathered = src[0][idx]                       # [T, D]
        if add:
            return h + mx.where(mask_row[:, None], gathered, 0.0)[None]
        return mx.where(mask_row[:, None], gathered, h[0])[None]

    def audio_embeds(self, mel: mx.array, feature_len: Optional[int] = None):
        """Run encoder + adapters -> (fused audio embeds, list of deepstack embeds)."""
        enc_last, deepstack = self.audio_encoder(mel, feature_len)
        adapted = self.audio_adapter(enc_last)
        merged = [self.deepstack_audio_merger_list[i](deepstack[i])
                  for i in range(len(self.deepstack_audio_merger_list))]
        return adapted, merged

    def __call__(self, input_ids: mx.array, mel: Optional[mx.array] = None,
                 audio_mask: Optional[mx.array] = None, feature_len: Optional[int] = None,
                 cache=None) -> mx.array:
        if input_ids.shape[0] != 1:
            raise ValueError("MLX MossMusicModel supports batch size 1 (single audio) only.")
        h = self.language_model.embed_tokens(input_ids)

        deepstack = []
        if mel is not None:
            if audio_mask is None:
                raise ValueError("audio_mask is required when mel is provided.")
            adapted, deepstack = self.audio_embeds(mel, feature_len)
            mask_row = audio_mask[0]
            # fail loudly on a placeholder/encoder mismatch instead of mis-gathering
            n_audio = int(mask_row.sum().item())
            if n_audio != adapted.shape[1]:
                raise ValueError(
                    f"audio token count ({n_audio}) != audio embeds ({adapted.shape[1]}); "
                    "check the processor's <|AUDIO|> placeholders vs the encoder output length.")
            for j, ds in enumerate(deepstack):
                if ds.shape[1] != n_audio:
                    raise ValueError(f"deepstack[{j}] length {ds.shape[1]} != audio tokens {n_audio}")
            idx = mx.maximum(mx.cumsum(mask_row.astype(mx.int32)) - 1, 0)
            h = self._scatter(h, adapted, mask_row, idx, add=False)

        layers = self.language_model.layers
        if cache is None:
            cache = [None] * len(layers)
        attn_mask = create_attention_mask(h, cache[0])

        for i, (layer, c) in enumerate(zip(layers, cache)):
            h = layer(h, attn_mask, c)
            if i < len(deepstack):
                h = self._scatter(h, deepstack[i], mask_row, idx, add=True)

        return self.lm_head(self.language_model.norm(h))
