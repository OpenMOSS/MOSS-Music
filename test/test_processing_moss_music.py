import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from processing_moss_music import MelConfig, MossMusicProcessor  # noqa: E402


class _StubTokenizer:
    """Minimal stand-in: the processor only patches ``convert_tokens_to_ids``."""

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, (list, tuple)):
            return [0 for _ in tokens]
        return 0


def test_non_whisper_mel_config_is_rejected_at_construction():
    with pytest.raises(ValueError, match="use_whisper_feature_extractor=False"):
        # A tokenizer is deliberately not supplied: the configuration must be
        # rejected before anything else is set up, not on the first audio batch.
        MossMusicProcessor(None, mel_config=MelConfig(use_whisper_feature_extractor=False))


def test_whisper_feature_extractor_is_the_default():
    processor = MossMusicProcessor(_StubTokenizer())
    assert processor.config.use_whisper_feature_extractor is True


def test_extract_mel_uses_the_configured_dtype_and_dim():
    processor = MossMusicProcessor(
        _StubTokenizer(), mel_config=MelConfig(mel_dtype=torch.float32)
    )
    audio = np.random.default_rng(0).standard_normal(16000).astype(np.float32)

    mel = processor._extract_mel(audio)

    assert mel.dtype == torch.float32
    assert mel.shape[0] == processor.config.mel_dim
    assert mel.shape[-1] > 0