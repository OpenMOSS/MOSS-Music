# MOSS-Music on MLX (Apple Silicon)

A native [MLX](https://github.com/ml-explore/mlx) inference backend for **MOSS-Music-8B**,
so the model runs efficiently on Apple Silicon Macs. The recommended 8-bit recipe fits
in ~10 GB; its next-token logits match the bf16 model to cosine ≥ 0.9999 with identical
prefill argmax on the clips tested (see [Parity & quality](#parity--quality)).

**Motivation.** Under PyTorch + Apple's MPS backend several audio-encoder ops fall back
to CPU, and local generation is effectively unusable (<0.3 tok/s on an M-series laptop,
often stalling). This backend reimplements the model on MLX and reuses the repository's
own processor, so the audio→caption pipeline is unchanged; only the model runtime differs.

## Layout

```
mlx/
├── moss_music_mlx/
│   ├── audio_encoder.py   # chunked conv stem + Whisper encoder layers (+ DeepStack taps)
│   ├── adapters.py        # SwiGLU audio adapter + DeepStack mergers
│   ├── model.py           # audio↔Qwen3 fusion (masked scatter + DeepStack injection)
│   ├── convert.py         # HF safetensors → MLX + quantization
│   └── generate.py        # KV-cached audio-grounded generation + CLI
└── tests/test_parity.py   # MLX↔PyTorch prefill parity + MLX decode-path self-consistency
```

The Qwen3 decoder is reused from [`mlx-lm`](https://github.com/ml-explore/mlx-examples)
(attention, RoPE, q/k-norm, RMSNorm); only the audio encoder, the SwiGLU adapters, and
the fusion / DeepStack logic are implemented here.

## Install

```bash
pip install -e ".[mlx]"     # from the repo root: mlx, mlx-lm + CPU torch/transformers for the processor
```

This makes `moss_music_mlx` importable and `python -m moss_music_mlx.…` runnable from
anywhere. (Numbers below were produced with `mlx==0.31.2`, `mlx-lm==0.29.1`.)

## Convert

```bash
# 8-bit (recommended, validated): ~10 GB
python -m moss_music_mlx.convert <hf_model_dir> ./moss-music-8b-mlx-8bit

# bf16 (no quantization): ~18 GB
python -m moss_music_mlx.convert <hf_model_dir> ./moss-music-8b-mlx-bf16 --bits 0
```

The converter prints a per-layer quantization coverage line. The audio encoder is always
kept at bf16 to preserve audio fidelity; quantization is applied to the Qwen3 layers,
token embeddings and `lm_head`. `--bits 4` / `--bits 6` also run, but only the 8-bit
recipe has been parity-checked — treat lower bit-widths as experimental.

> Conversion materializes the full bf16 weights before quantizing — keep **~18–20 GB RAM
> free** (or convert on a larger machine). Loading a *converted* model needs only its own
> footprint (~10 GB for 8-bit).

## Generate

```bash
python -m moss_music_mlx.generate \
  --model ./moss-music-8b-mlx-8bit \
  --audio song.mp3 \
  --prompt "Analyze this track: genre, instruments, key, BPM, structure."
```

Python API (run with the repo importable, e.g. after `pip install -e .[mlx]`):

```python
from moss_music_mlx import load_pretrained, generate
from src.processing_moss_music import MossMusicProcessor

model = load_pretrained("./moss-music-8b-mlx-8bit")
proc = MossMusicProcessor.from_pretrained("<hf_model_dir>", trust_remote_code=True, enable_time_marker=True)
print(generate(model, proc, "Describe this music.", audio_path="song.mp3"))
```

Text streams through an incremental, UTF-8-safe detokenizer (Chinese / multi-byte output
is not split into replacement characters; control tokens are stripped, `<think>` kept).
Stop ids are read from the model's `generation_config.json`. `--temp 0` is greedy (the
parity-validated default); `--temp > 0` uses nucleus + top-k sampling (`--top-p 0.8`,
`--top-k 50`, matching the reference). Inference is single-audio, batch-1.

## Benchmarks (M4, 24 GB; 75 s clip, greedy)

| Backend | Disk | Load | Prefill (~1.1k tok) | Decode |
|---|---|---|---|---|
| PyTorch / MPS (bf16) | 18 GB | 17 s | stalls (>13 min) | <0.3 tok/s |
| **MLX 8-bit** | **10.2 GB** | **1.5 s** | **3.2 s** | **~23 tok/s** |

A full ~750-token analysis is ≈34 s/song on the 8-bit model. MLX bf16 also runs, but its
18 GB working set thrashes on a 24 GB Mac, so 8-bit is the recommended local recipe.

> Indicative single-run numbers (one M4, one 75 s clip), wall-clock with `mx.eval`
> barriers, not a controlled benchmark; the PyTorch/MPS row is what was observed on this
> machine and will vary by torch/MPS version. Long audio is encoded in `conv_chunksize`
> (64) windows, so encoder peak memory is bounded regardless of clip length.

## Parity & quality

`tests/test_parity.py` performs two checks:

1. **Prefill parity vs the PyTorch reference** (needs torch + the HF checkpoint): the
   next-token argmax and logit cosine must match.
2. **Decode-path self-consistency** (MLX only): a cached step-by-step decode must equal a
   single full-context forward *of the same MLX model* at every position. This validates
   the KV-cache / RoPE-offset bookkeeping; the model math itself is guarded by (1).

```bash
python mlx/tests/test_parity.py --model <hf_dir> --audio clip.wav --mlx-model ./moss-music-8b-mlx-8bit
# reproduce the bf16-vs-8bit table below:
python mlx/tests/eval_quant.py --model <hf_dir> --mlx-8bit ./moss-music-8b-mlx-8bit --clips '<clips>/*.wav' --n 5
```

Observed (greedy; logit-level — 8-bit and bf16 can still diverge after a near-tie token
over a long generation, as expected for quantization):

| Comparison | Result |
|---|---|
| 8-bit vs **fp32 reference** — prefill next token (1 clip) | argmax identical, logit cos **0.999982** |
| 8-bit vs **bf16** — prefill next token (5 clips, mixed genres¹), via `eval_quant.py` | argmax **5/5**, mean logit cos **0.99998** |
| 8-bit decode path — cached vs full forward (24 steps) | 23/24 argmax agree, min cos **0.995**² |

¹ Mandopop, Chinese indie, electronic, EDM-pop, metalcore.
² The single mismatch is a near-tie token under bf16/8-bit non-associativity (cosine stays
high and there is no cascade), not a cache/RoPE bug.

## Credits

Reuses [`mlx-lm`](https://github.com/ml-explore/mlx-examples)'s Qwen3 implementation
(MIT) for the language decoder.
