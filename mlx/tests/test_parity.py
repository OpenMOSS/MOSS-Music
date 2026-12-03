"""Parity / self-consistency checks for the MLX MOSS-Music port.

Two checks:
  1. Prefill parity vs the PyTorch reference (needs torch + the HF checkpoint):
     one prefill on a real clip; the next-token argmax and logit cosine must match.
  2. Decode-path (KV-cache) self-consistency (MLX only, fast): a cached step-by-step
     decode must match a single full-context forward of the same MLX model at every
     position. This validates the KVCache / RoPE-offset bookkeeping (which prefill-only
     parity never exercises); it does NOT independently re-check the math against torch
     at each decoded position — a bug shared by both MLX paths would cancel out. The
     prefill check (1) is what guards the model math.

    python mlx/tests/test_parity.py --model <hf_dir> --audio clip.wav [--mlx-model <dir>]
                                    [--decode-steps 24] [--skip-torch]
"""
import argparse
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "mlx"))

PROMPT = "Please analyze this music track: genre, instruments, key, BPM and structure."


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _processor(model_dir):
    from src.processing_moss_music import MossMusicProcessor
    return MossMusicProcessor.from_pretrained(model_dir, trust_remote_code=True, enable_time_marker=True)


def _mlx_inputs(inp, proc):
    import mlx.core as mx
    return dict(
        input_ids=mx.array(inp["input_ids"].numpy()),
        mel=mx.array(inp["audio_data"].float().numpy()).astype(mx.bfloat16),
        audio_mask=mx.array((inp["input_ids"] == proc.audio_token_id).numpy()),
        feature_len=int(inp["audio_data_seqlens"][0]),
    )


def _load_mlx(model_dir, mlx_model_dir):
    import mlx.core as mx
    from moss_music_mlx.convert import load_model, load_pretrained
    return load_pretrained(mlx_model_dir) if mlx_model_dir else load_model(model_dir, dtype=mx.bfloat16)


def torch_reference(model_dir, audio_path, proc):
    import torch
    from src.audio_io import load_audio
    from src.modeling_moss_music import MossMusicModel

    model = MossMusicModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32).eval()
    raw = load_audio(audio_path, sample_rate=proc.config.mel_sr)
    inp = proc(text=PROMPT, audios=[raw], return_tensors="pt")
    audio_mask = inp["input_ids"] == proc.audio_token_id
    with torch.no_grad():
        logits = model(input_ids=inp["input_ids"], audio_data=inp["audio_data"].float(),
                       audio_data_seqlens=inp["audio_data_seqlens"], audio_input_mask=audio_mask,
                       use_cache=False, return_dict=True).logits
    return inp, np.asarray(logits[0, -1].float())


def prefill_parity(model, proc, inp, ref):
    import mlx.core as mx
    mi = _mlx_inputs(inp, proc)
    logits = model(mi["input_ids"], mel=mi["mel"], audio_mask=mi["audio_mask"], feature_len=mi["feature_len"])
    mx.eval(logits)
    mlx = np.asarray(logits[0, -1].astype(mx.float32))
    cos = _cos(ref, mlx)
    print(f"[prefill] cos={cos:.6f}  argmax ref={int(ref.argmax())} mlx={int(mlx.argmax())}")
    assert int(ref.argmax()) == int(mlx.argmax()), "prefill next-token argmax mismatch"
    assert cos > 0.999, f"prefill logit cosine too low: {cos}"


def decode_consistency(model, proc, inp, steps):
    """Cached decode logits must equal a full-context forward at every position."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    mi = _mlx_inputs(inp, proc)
    P = mi["input_ids"].shape[1]

    cache = [KVCache() for _ in model.language_model.layers]
    logits = model(mi["input_ids"], mel=mi["mel"], audio_mask=mi["audio_mask"],
                   feature_len=mi["feature_len"], cache=cache)
    cached = [np.asarray(logits[0, -1].astype(mx.float32))]
    toks = []
    y = mx.argmax(logits[:, -1, :], axis=-1)
    for _ in range(steps):
        toks.append(int(y.item()))
        logits = model(y[None], cache=cache)
        cached.append(np.asarray(logits[0, -1].astype(mx.float32)))
        y = mx.argmax(logits[:, -1, :], axis=-1)

    forced = toks[:-1]
    full_ids = mx.concatenate([mi["input_ids"], mx.array([forced])], axis=1) if forced else mi["input_ids"]
    full_mask = (mx.concatenate([mi["audio_mask"], mx.zeros((1, len(forced)), dtype=mi["audio_mask"].dtype)], axis=1)
                 if forced else mi["audio_mask"])
    full = model(full_ids, mel=mi["mel"], audio_mask=full_mask, feature_len=mi["feature_len"], cache=None)
    mx.eval(full)

    agree, mincos = 0, 1.0
    for i in range(steps):
        fl = np.asarray(full[0, P - 1 + i].astype(mx.float32))
        cos = _cos(fl, cached[i])
        mincos = min(mincos, cos)
        agree += int(fl.argmax() == cached[i].argmax())
    print(f"[decode]  {agree}/{steps} steps argmax-agree, min cos={mincos:.6f}")
    # A cache/RoPE-offset bug tanks the cosine and cascades; a lone argmax flip at
    # high cosine is just a near-tie token under bf16/8-bit non-associativity.
    assert mincos > 0.99, f"decode-path logit cosine too low (cache/RoPE bug?): {mincos}"
    assert agree >= int(0.9 * steps), f"cached decode diverges systematically ({agree}/{steps})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint dir")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--mlx-model", default=None, help="converted MLX dir (else build from HF)")
    ap.add_argument("--decode-steps", type=int, default=48)
    ap.add_argument("--skip-torch", action="store_true", help="run only the MLX decode-path check")
    args = ap.parse_args()

    from moss_music_mlx.convert import load_config
    proc = _processor(args.model)
    model = _load_mlx(args.model, args.mlx_model)
    if args.mlx_model:
        q = load_config(args.mlx_model).get("quantization")
        print(f"[artifact] {args.mlx_model} — {q['bits']}-bit (group {q['group_size']})" if q
              else f"[artifact] {args.mlx_model} — bf16 (no quantization)")
    else:
        print("[artifact] un-quantized bf16 MLX built from the HF checkpoint")

    if not args.skip_torch:
        inp, ref = torch_reference(args.model, args.audio, proc)
        prefill_parity(model, proc, inp, ref)
    else:
        from src.audio_io import load_audio
        inp = proc(text=PROMPT, audios=[load_audio(args.audio, sample_rate=proc.config.mel_sr)],
                   return_tensors="pt")

    decode_consistency(model, proc, inp, args.decode_steps)
    print("PARITY OK ✅")


if __name__ == "__main__":
    main()
