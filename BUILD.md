# Building and installing `moss-music` locally

This is the full local-build procedure. [README.md](README.md) has the
short version; follow the steps below verbatim for a from-scratch install.

## 0. Prerequisites

- Python >= 3.10.
- `ffmpeg` on `PATH` (mandatory at runtime, never bundled):
  `conda install -c conda-forge "ffmpeg=7" -y`, `apt install ffmpeg`,
  `brew install ffmpeg`, or `winget install ffmpeg`; check with
  `ffmpeg -version`.
- If an install command below names a version or index URL that no longer
  exists, [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)
  is the source of truth — use the current index URL from that page with the
  matching `moss-music[...]` extra.

## 1. Build the wheel

```bash
pip install build
python -m build --wheel
# -> dist/moss_music-0.1.0-py3-none-any.whl
```

The wheel contains only the `moss_music` package plus `LICENSE`. It bundles
no weights (they load from the Hugging Face Hub or a local path at runtime),
no torch, and nothing from the vendored `sglang/` tree.

## 2. Install the wheel with the extra matching your hardware

A bare `pip install dist/moss_music-*.whl` pulls **no** torch — always add one
extra. The extra selects *which* torch packages pip may install; the matching
`--extra-index-url` is still required on the same command (pip limitation).

```bash
# NVIDIA (CUDA)
pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  "dist/moss_music-0.1.0-py3-none-any.whl[nvidia]"
# NVIDIA + FlashAttention 2 (optional, auto-used when importable)
pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  "dist/moss_music-0.1.0-py3-none-any.whl[nvidia,flash-attn]"

# AMD (ROCm) — the ROCm index ships no torchcodec build, so this extra is
# torch + torchaudio only; audio decoding falls back to ffmpeg.
pip install --extra-index-url https://download.pytorch.org/whl/rocm10.0 \
  "dist/moss_music-0.1.0-py3-none-any.whl[rocm]"

# Intel (XPU) — installs the XPU-named codec package torchcodec-xpu.
pip install --extra-index-url https://download.pytorch.org/whl/xpu \
  "dist/moss_music-0.1.0-py3-none-any.whl[xpu]"

# CPU only (default PyPI index, float32 fallback)
pip install "dist/moss_music-0.1.0-py3-none-any.whl[cpu]"
```

## 3. Verify

```bash
# Package + device policy (no model download needed)
python -c "
from moss_music.hf_inference import resolve_device, resolve_dtype, resolve_attn_implementation
print('device:', resolve_device())
print('attention:', resolve_attn_implementation())
"
python -c "import torch; print(torch.__version__)"

# Per target (run the one matching your hardware)
python -c "import torch; print(torch.cuda.get_device_name(0))"   # NVIDIA / AMD
python -c "import torch; print(torch.xpu.is_available())"        # Intel XPU
ffmpeg -version                                                  # must succeed
```

Short inference smoke test (downloads ~8B weights on first run unless
`./weights/` or the HF cache already has them; CPU needs 16GB+ RAM):

```bash
MOSS_MUSIC_DEVICE=cpu python infer.py   # AUDIO_PATH at the top of infer.py
```

Expected: a non-empty transcription of the audio.

## 4. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `pip` cannot find `torch` / wrong build (`+cu128` on an AMD box, …) | Reinstall with the right extra **and** its `--extra-index-url` from step 2. |
| `OSError: .../libtorchcodec_image.so` from torchaudio | Known CUDA-linked native lib issue; the code falls back to ffmpeg automatically — make sure `ffmpeg` is on `PATH`. |
| `RuntimeError: ffmpeg is required ...` | Install ffmpeg (step 0) and re-run. |
| `soundfile` / `libsndfile` errors | Only the vendored `sglang/` tree needs those (see README); core `moss-music` does not. |
| Out of memory on CPU | Expected for an 8B model in float32; use a GPU build, or pass an explicit smaller `dtype` — quality is unverified in that mode. |
| Out of memory (OOM) on GPU | Add the `quant` extra and set `MOSS_MUSIC_QUANT=int8` (see README). The process being killed usually means GPU-side OOM. | 
| Still OOM after `int8` | Set `MOSS_MUSIC_MAX_GPU_GB=12` (spills overflow to RAM; optional `MOSS_MUSIC_MAX_CPU_GB`). |

## 5. Gradio demo

```bash
pip install "dist/moss_music-0.1.0-py3-none-any.whl[rocm,demo]"  # swap extra per hardware
MOSS_MUSIC_DEVICE=cuda:0 python app.py
```
