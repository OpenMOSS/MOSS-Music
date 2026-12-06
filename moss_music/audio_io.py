from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from typing import Optional

import numpy as np

_FFMPEG_INSTALL_HINT = (
    "ffmpeg is required for audio decoding but was not found or failed. "
    "Install it with one of: "
    "`conda install -c conda-forge ffmpeg`, `apt install ffmpeg`, "
    "`brew install ffmpeg`, or `winget install ffmpeg`. "
    "Then verify with `ffmpeg -version`."
)


def torchaudio_can_decode(device: Optional[str]) -> bool:
    """Whether attempting `torchaudio.load` is worthwhile on `device`.

    This is an explicit pre-check, not exception-driven control flow.
    `torchaudio.load` only has a working audio path on true NVIDIA CUDA and
    on CPU, so anything else goes straight to ffmpeg:
    - torchaudio missing entirely;
    - XPU: torchcodec-xpu accelerates video decode only
      (see https://github.com/intel/torchlib-xpu);
    - ROCm (`cuda` device with `torch.version.hip` set): no torchcodec build
      is published for the ROCm index, so the audio backend cannot load.
    Unrecognized devices (and `None`) still attempt torchaudio — the narrowed
    `except` in `load_audio` remains the safety net for those.
    """
    if importlib.util.find_spec("torchaudio") is None:
        return False
    normalized = (device or "").strip().lower()
    if normalized.startswith("xpu"):
        return False
    if normalized.startswith("cuda"):
        # ROCm reports through torch.cuda too; only true NVIDIA CUDA (no
        # torch.version.hip) has a working torchcodec audio path. torch is
        # imported lazily: the ffmpeg path needs numpy only.
        import torch

        return getattr(torch.version, "hip", None) is None
    return True


def load_audio(path: str, sample_rate: int, device: Optional[str] = None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    if torchaudio_can_decode(device):
        # torchaudio.load routes through torchcodec in torchaudio >= 2.9, whose
        # bundled native libs are CUDA-linked and fail to load on ROCm/CPU-only
        # boxes (OSError: libtorchcodec_image.so). Try it; fall back to ffmpeg,
        # decoding + resampling in one step.
        try:
            import torchaudio

            waveform, original_sample_rate = torchaudio.load(path)
            if waveform.size(0) > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if original_sample_rate != sample_rate:
                waveform = torchaudio.functional.resample(
                    waveform, orig_freq=original_sample_rate, new_freq=sample_rate
                )
            return waveform.squeeze(0).cpu().numpy()
        except (ImportError, OSError, RuntimeError, ValueError):
            # Missing/broken torchcodec native lib or backend (torchaudio
            # raises ImportError at load time when no decode backend is
            # installed — distinct from the find_spec pre-check above, which
            # covers torchaudio itself missing), or an undecodable file for
            # the torchcodec backend -> ffmpeg fallback below. Anything else
            # (e.g. programming errors) should keep propagating, so only these
            # decode-path failures are caught here.
            pass

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(_FFMPEG_INSTALL_HINT)

    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]
    try:
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    except FileNotFoundError:
        raise RuntimeError(_FFMPEG_INSTALL_HINT) from None
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode(errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg failed to decode {path}. {_FFMPEG_INSTALL_HINT}"
            + (f"\nffmpeg stderr: {detail}" if detail else "")
        ) from exc
    return np.frombuffer(raw, dtype=np.float32).copy()
