"""HuggingFace inference wrapper for MOSS-Music."""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Optional, Any

import torch

from moss_music.audio_io import load_audio
from moss_music.modeling_moss_music import MossMusicModel
from moss_music.processing_moss_music import MelConfig, MossMusicProcessor

DEFAULT_MODEL_ID = "OpenMOSS-Team/MOSS-Music-8B-Instruct"
DEVICE_ENV_VAR = "MOSS_MUSIC_DEVICE"
QUANT_ENV_VAR = "MOSS_MUSIC_QUANT"
MAX_GPU_GB_ENV_VAR = "MOSS_MUSIC_MAX_GPU_GB"
MAX_CPU_GB_ENV_VAR = "MOSS_MUSIC_MAX_CPU_GB"
LOG_LEVEL_ENV_VAR = "MOSS_MUSIC_LOG_LEVEL"
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def read_env_model_id() -> str:
    return os.environ.get("MOSS_MUSIC_MODEL_ID", DEFAULT_MODEL_ID)


def read_env_device() -> str:
    """Device override from the environment.
    
    Examples:
    
        MOSS_MUSIC_DEVICE=cuda:1

        MOSS_MUSIC_DEVICE=cpu

    Returns the stripped value, or ``""`` when unset, so callers can write
    ``read_env_device() or resolve_device()``.
    """
    return (os.environ.get(DEVICE_ENV_VAR) or "").strip()


def _has_intel_xpu() -> bool:
    """Check whether an Intel accelerator (XPU) is available.

    Covers Intel GPUs (e.g. Arc, Data Center GPU Max series) exposed
    through ``torch.xpu``. Returns ``False`` on PyTorch builds without XPU support
    or when no Intel device is usable.
    """
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def resolve_device() -> str:
    """Auto-detect the best single device: CUDA (NVIDIA or ROCm) → XPU → CPU."""
    if torch.cuda.is_available():
        return "cuda:0"
    if _has_intel_xpu():
        return "xpu:0"
    return "cpu"


def resolve_dtype(device: str):
    """bfloat16 on any accelerator, float32 on CPU."""
    device = (device or "").strip().lower()
    if device == "cpu" or device.startswith("cpu:"):
        return torch.float32
    return torch.bfloat16


def resolve_attn_implementation(device: Optional[str] = None) -> str:
    """``flash_attention_2`` on true NVIDIA CUDA only, ``sdpa`` elsewhere.

    ROCm reports through ``torch.cuda`` too but ``torch.version.hip`` is set,
    and its flash-attention coverage is uneven — ROCm, XPU, and CPU all use
    SDPA. Flash attention is only selected when the ``flash_attn`` package is
    actually importable, so a CUDA box without it still loads.
    """
    if device is None:
        device = read_env_device() or resolve_device()
    device = device.strip().lower()
    if device.startswith("cuda") and torch.cuda.is_available():
        hip = getattr(torch.version, "hip", None)
        if not hip and importlib.util.find_spec("flash_attn") is not None:
            return "flash_attention_2"
    return "sdpa"


def read_env_quantization() -> str:
    """Weight-quantization override from the environment. For example:

        MOSS_MUSIC_QUANT=int8
    
    Returns the stripped lowercase value, or ``""`` when unset.
    """
    return (os.environ.get(QUANT_ENV_VAR) or "").strip().lower()


def resolve_quantization_config(quantization: Optional[str] = None):
    """Build a transformers quantization config for low-VRAM GPUs.

    ``quant`` is ``"int8"``, ``"int4"`` or ``""``/``None`` for no
    quantization, in which case this returns ``None``. Anything else raises
    ``ValueError``.
    
    Requires the ``quant`` extra (``bitsandbytes``).
    """

    quantization = (quantization or read_env_quantization()).strip().lower()
    if not quantization:
        return None
    if quantization not in ("int8", "int4"):
        raise ValueError(
            f"Unsupported {QUANT_ENV_VAR}={quantization!r}: expected 'int8' or 'int4'."
        )
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError(
            "bitsandbytes is required for weight quantization but is not "
            "installed. Install it alongside a platform extra, e.g. "
            '`pip install -e ".[rocm,quant]"`.'
        )
    from transformers import BitsAndBytesConfig

    # llm_int8_enable_fp32_cpu_offload is a no-op unless modules actually land
    # on CPU/disk (it just keeps those in 32-bit), but both bnb quantizers
    # refuse a mixed GPU+CPU device map without it — and that map is exactly
    # what resolve_device_map() produces when MOSS_MUSIC_MAX_GPU_GB is set.
    if quantization == "int8":
        return BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=True
        )
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True,
    )


def _parse_env_gb(env_var: str) -> Optional[int]:
    raw_env_var = (os.environ.get(env_var) or "").strip()
    if not raw_env_var:
        return None
    try:
        amount: int = int(raw_env_var)
    except ValueError:
        raise ValueError(f"{env_var}={raw_env_var!r}: expected an integer number of GB.") from None
    if amount <= 0:
        raise ValueError(f"{env_var}={raw_env_var!r}: expected a positive number of GB.")
    return amount


def read_env_max_gpu_gb() -> Optional[int]:
    """GPU memory cap in GB (e.g. ``MOSS_MUSIC_MAX_GPU_GB=12``), or ``None``."""
    return _parse_env_gb(MAX_GPU_GB_ENV_VAR)


def read_env_max_cpu_gb() -> Optional[int]:
    """CPU offload cap in GB (e.g. ``MOSS_MUSIC_MAX_CPU_GB=32``), or ``None``."""
    return _parse_env_gb(MAX_CPU_GB_ENV_VAR)


def _default_cpu_memory_gb() -> int:
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1024**3
        return max(8, total - 2)
    except (ValueError, OSError):
        return 32


def read_env_log_level() -> Optional[str]:
    """Log-level override (e.g. ``MOSS_MUSIC_LOG_LEVEL=ERROR``), or ``None``."""
    raw = (os.environ.get(LOG_LEVEL_ENV_VAR) or "").strip().upper()
    if not raw:
        return None
    if raw not in _LOG_LEVELS:
        raise ValueError(
            f"{LOG_LEVEL_ENV_VAR}={raw!r}: expected one of {', '.join(_LOG_LEVELS)}."
        )
    return raw


def configure_logging(log_level: Optional[str] = None) -> Optional[str]:
    """Apply ``log_level`` (or ``MOSS_MUSIC_LOG_LEVEL``) to noisy dependency
    loggers — currently ``bitsandbytes``, whose 8-bit matmul warns on every
    forward whenever inputs are not fp16 (ours are bf16 on accelerators).

    Returns the level applied, or ``None`` when unset (today's behavior).
    Quelling the log changes nothing numerically: LLM.int8() computes in
    fp16 either way.
    """
    level = (log_level or read_env_log_level() or "").strip().upper()
    if not level:
        return None
    if level not in _LOG_LEVELS:
        raise ValueError(
            f"{LOG_LEVEL_ENV_VAR}={level!r}: expected one of {', '.join(_LOG_LEVELS)}."
        )
    logging.getLogger("bitsandbytes").setLevel(level)
    return level


def resolve_device_map(
    device: Optional[str] = None,
    max_gpu_gb: Optional[int] = None,
    max_cpu_gb: Optional[int] = None,
):
    """Return ``(device_map, max_memory)`` for ``from_pretrained``.

    Without a GPU cap this is ``(device, None)`` — everything on one device.
    With ``max_gpu_gb`` set (arg or ``MOSS_MUSIC_MAX_GPU_GB``) on a ``cuda:N``
    device, this is ``("auto", {N: "GGB", "cpu": "CGB"})`` so accelerate
    spills overflow layers to RAM instead of OOM-killing the process. This is
    still single-GPU-plus-CPU-spill, not multi-GPU sharding; on non-CUDA
    devices the cap is ignored.
    """
    device = device or read_env_device() or resolve_device()
    if not max_gpu_gb:
        max_gpu_gb = read_env_max_gpu_gb()
    if not max_gpu_gb:
        return device, None
    normalized = device.strip().lower()
    if not normalized.startswith("cuda"):
        return device, None
    index = int(normalized.split(":")[1]) if ":" in normalized else 0
    if not max_cpu_gb:
        max_cpu_gb = read_env_max_cpu_gb() or _default_cpu_memory_gb()
    return "auto", {index: f"{max_gpu_gb}GB", "cpu": f"{max_cpu_gb}GB"}


class MossMusicHFInference:
    """Thin wrapper that loads model + processor and exposes a single
    ``generate`` method for both audio-grounded and text-only queries.

    ``device`` accepts any single-device string (``"cuda:1"``, ``"xpu:0"``,
    ``"cpu"``). When omitted, ``MOSS_MUSIC_DEVICE`` wins if set, otherwise the
    device is auto-detected.
    ``dtype="auto"`` resolves to bfloat16 on
    accelerators and float32 on CPU.
    ``quant="int8"`` (or the
    ``MOSS_MUSIC_QUANT`` env var) enables weight-only quantization for
    low-VRAM GPUs; requires the ``quant`` extra.
    ``max_gpu_gb=12`` (or ``MOSS_MUSIC_MAX_GPU_GB``) caps GPU memory, spilling overflow layers to
    RAM via ``device_map="auto"`` — still single-GPU-plus-CPU-spill, not
    multi-GPU sharding; ``MOSS_MUSIC_MAX_CPU_GB`` caps the spill (defaults to
    host RAM minus 2GB).
    """

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        dtype="auto",
        enable_time_marker: bool = True,
        attn_implementation: Optional[str] = None,
        quant: Optional[str] = None,
        max_gpu_gb: Optional[int] = None,
        max_cpu_gb: Optional[int] = None,
        log_level: Optional[str] = None,
    ):
        self.log_level = configure_logging(log_level)
        self.device = device or read_env_device() or resolve_device()
        if dtype == "auto" or dtype is None:
            dtype = resolve_dtype(self.device)
            if isinstance(dtype, torch.dtype):
                self.dtype: torch.dtype = dtype
        if attn_implementation is None:
            attn_implementation = resolve_attn_implementation(self.device)
        self.attn_implementation = attn_implementation
        self.quantization_config = resolve_quantization_config(quant)
        device_map, max_memory = resolve_device_map(
            self.device, max_gpu_gb, max_cpu_gb
        )
        self.model = MossMusicModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            dtype=dtype,
            device_map=device_map,
            max_memory=max_memory,
            attn_implementation=attn_implementation,
            quantization_config=self.quantization_config,
        )
        self.model.eval()
        self.processor = MossMusicProcessor.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            enable_time_marker=enable_time_marker,
            mel_config=MelConfig(mel_dtype=self.dtype),
        )

    @torch.no_grad()
    def generate(
        self,
        question: str,
        audio_path: Optional[str] = None,
        max_new_tokens: int = 1024,
        num_beams: int = 1,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 50,
    ) -> str:
        if audio_path is not None:
            raw_audio = load_audio(
                audio_path,
                sample_rate=self.processor.config.mel_sr,
                device=self.device,
            )
            inputs = self.processor(
                text=question, audios=[raw_audio], return_tensors="pt"
            )
        else:
            inputs = self.processor(text=question, return_tensors="pt")

        inputs = inputs.to(self.device)
        if inputs.get("audio_data") is not None:
            inputs["audio_data"] = inputs["audio_data"].to(self.model.dtype)

        audio_input_mask = inputs["input_ids"] == self.processor.audio_token_id
        inputs["audio_input_mask"] = audio_input_mask

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_beams": num_beams,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                }
            )
        else:
            gen_kwargs["do_sample"] = False

        generated_ids = self.model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        return self.processor.decode(
            generated_ids[0, input_len:], skip_special_tokens=True
        )


__all__ = [
    "MossMusicHFInference",
    "read_env_model_id",
    "read_env_device",
    "read_env_quantization",
    "read_env_max_gpu_gb",
    "read_env_max_cpu_gb",
    "read_env_log_level",
    "configure_logging",
    "resolve_quantization_config",
    "resolve_device_map",
    "resolve_device",
    "resolve_dtype",
    "resolve_attn_implementation",
]
