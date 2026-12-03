"""Audio-grounded generation for the MLX MOSS-Music model.

Reuses the repository's own ``MossMusicProcessor`` (mel features + audio-token
placeholders) and ``load_audio``; runs an incremental KV-cached decode loop over the
MLX model. DeepStack/audio fusion happens once, on the prefill step.

Text is emitted with an incremental detokenizer that decodes the running id list and
yields only newly-completed characters, holding back partial multi-byte UTF-8 (so
Chinese / emoji stream correctly). Special control tokens are stripped to match the
reference (``src/hf_inference.py``); ``<think>`` reasoning is preserved.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable, Iterable, Iterator, Optional

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from mlx_lm.sample_utils import make_sampler

try:  # prefer the installed package; fall back to a source checkout
    from src.processing_moss_music import MossMusicProcessor
    from src.audio_io import load_audio
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.processing_moss_music import MossMusicProcessor  # noqa: E402
    from src.audio_io import load_audio  # noqa: E402

_FALLBACK_EOS = 151645  # <|im_end|>


def resolve_stop_ids(model, processor) -> set:
    """Stop token ids: prefer the model's (read from config at load), then the
    tokenizer's eos, then the <|im_end|> fallback."""
    ids = set(getattr(model, "eos_token_ids", None) or [])
    eos = getattr(getattr(processor, "tokenizer", None), "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    ids.add(_FALLBACK_EOS)
    return ids


def generate_ids(model, processor, prompt: str, audio_path: Optional[str] = None,
                 max_new_tokens: int = 768, temp: float = 0.0, top_p: float = 0.8,
                 top_k: int = 50, stop_ids: Optional[Iterable[int]] = None) -> Iterator[int]:
    """Core decode loop: yields generated token ids (excludes the stop token).

    temp=0 is greedy (top_p/top_k ignored); temp>0 uses nucleus + top-k sampling
    matching the reference's defaults (top_p=0.8, top_k=50)."""
    if audio_path is not None:
        raw = load_audio(audio_path, sample_rate=processor.config.mel_sr)
        inputs = processor(text=prompt, audios=[raw], return_tensors="pt")
        mel = mx.array(inputs["audio_data"].float().numpy()).astype(mx.bfloat16)
        feature_len = int(inputs["audio_data_seqlens"][0])
        audio_mask = mx.array((inputs["input_ids"] == processor.audio_token_id).numpy())
    else:
        inputs = processor(text=prompt, return_tensors="pt")
        mel = audio_mask = feature_len = None

    stops = set(stop_ids) if stop_ids is not None else resolve_stop_ids(model, processor)
    sampler = make_sampler(temp=temp, top_p=top_p, top_k=top_k)
    input_ids = mx.array(inputs["input_ids"].numpy())
    cache = [KVCache() for _ in model.language_model.layers]

    logits = model(input_ids, mel=mel, audio_mask=audio_mask, feature_len=feature_len, cache=cache)
    y = sampler(mx.softmax(logits[:, -1, :], axis=-1).log())
    mx.eval(y)
    for _ in range(max_new_tokens):
        tok = int(y.item())
        if tok in stops:
            break
        yield tok
        logits = model(y[None], cache=cache)
        y = sampler(mx.softmax(logits[:, -1, :], axis=-1).log())
        mx.eval(y)


def stream_generate(model, processor, prompt: str, audio_path: Optional[str] = None,
                    max_new_tokens: int = 768, temp: float = 0.0, top_p: float = 0.8,
                    top_k: int = 50, stop_ids: Optional[Iterable[int]] = None,
                    on_token: Optional[Callable[[int], None]] = None) -> Iterator[str]:
    """Yield decoded text deltas, UTF-8-safe (holds back partial multi-byte chars)."""
    def decode(ids):
        return processor.decode(ids, skip_special_tokens=True)

    ids, emitted = [], ""
    for tok in generate_ids(model, processor, prompt, audio_path, max_new_tokens,
                            temp, top_p, top_k, stop_ids):
        if on_token is not None:
            on_token(tok)
        ids.append(tok)
        text = decode(ids)
        if text.endswith("�"):
            continue  # mid multi-byte char; wait for the completing token
        if len(text) > len(emitted):
            yield text[len(emitted):]
            emitted = text
    text = decode(ids)  # flush any remainder
    if len(text) > len(emitted):
        yield text[len(emitted):]


def generate(model, processor, prompt: str, audio_path: Optional[str] = None,
             max_new_tokens: int = 768, temp: float = 0.0, top_p: float = 0.8,
             top_k: int = 50, stop_ids: Optional[Iterable[int]] = None) -> str:
    return "".join(stream_generate(model, processor, prompt, audio_path,
                                   max_new_tokens, temp, top_p, top_k, stop_ids))


def main():
    import argparse
    from .convert import load_pretrained

    p = argparse.ArgumentParser(description="Generate with the MLX MOSS-Music model")
    p.add_argument("--model", required=True, help="converted MLX model dir")
    p.add_argument("--audio", help="audio file (wav/mp3/...)")
    p.add_argument("--prompt", default="Please describe this music.")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--temp", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--top-p", type=float, default=0.8, help="nucleus (used when temp>0)")
    p.add_argument("--top-k", type=int, default=50, help="top-k (used when temp>0)")
    args = p.parse_args()

    t = time.time()
    model = load_pretrained(args.model)
    processor = MossMusicProcessor.from_pretrained(args.model, trust_remote_code=True, enable_time_marker=True)
    print(f"[loaded in {time.time()-t:.1f}s]\n", flush=True)

    t, n = time.time(), [0]
    for piece in stream_generate(model, processor, args.prompt, args.audio,
                                 args.max_new_tokens, args.temp, args.top_p, args.top_k,
                                 on_token=lambda _t: n.__setitem__(0, n[0] + 1)):
        print(piece, end="", flush=True)
    dt = time.time() - t
    print(f"\n\n[{n[0]} tokens in {dt:.1f}s = {n[0]/max(dt,1e-9):.1f} tok/s]", flush=True)


if __name__ == "__main__":
    main()
