"""SwiGLU adapters that project audio-encoder features into the LLM embedding space.

One ``GatedMLP`` adapts the final encoder output (for the masked-scatter into audio
token positions); ``deepstack_num_inject_layers`` more adapt the tapped encoder
hidden states for DeepStack injection into the first LLM layers. Mirrors
``GatedMLP`` in ``src/modeling_moss_music.py`` (gate/up/down, SiLU, no bias).
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class GatedMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, output_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
