"""Reproduce the README's 8-bit-vs-bf16 prefill parity numbers.

Loads the bf16 MLX model (the port baseline) and the converted 8-bit model one at a
time (both don't fit in 24 GB together) and, for each clip, compares the next-token
prefill logits — cosine + argmax. The bf16-vs-8bit delta is the quantization cost.

    python mlx/tests/eval_quant.py --model <hf_dir> --mlx-8bit <8bit_dir> \
        --clips '/path/to/clips/*.wav' --n 5
"""
import argparse
import glob
import gc
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "mlx"))

PROMPT = "Analyze this music track. Output CAPTION, KEY, BPM, STRUCTURE."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint dir (for bf16 baseline + processor)")
    ap.add_argument("--mlx-8bit", required=True, help="converted 8-bit MLX dir")
    ap.add_argument("--clips", required=True, help="glob for audio clips")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    import mlx.core as mx
    from moss_music_mlx.convert import load_model, load_pretrained
    from src.processing_moss_music import MossMusicProcessor
    from src.audio_io import load_audio

    clips = sorted(glob.glob(args.clips))[: args.n]
    assert clips, f"no clips matched {args.clips}"
    proc = MossMusicProcessor.from_pretrained(args.model, trust_remote_code=True, enable_time_marker=True)

    pre = []
    for c in clips:
        inp = proc(text=PROMPT, audios=[load_audio(c, sample_rate=proc.config.mel_sr)], return_tensors="pt")
        pre.append((mx.array(inp["input_ids"].numpy()),
                    mx.array(inp["audio_data"].float().numpy()).astype(mx.bfloat16),
                    mx.array((inp["input_ids"] == proc.audio_token_id).numpy()),
                    int(inp["audio_data_seqlens"][0])))

    def prefill(model):
        out = []
        for ids, mel, am, fl in pre:
            logits = model(ids, mel=mel, audio_mask=am, feature_len=fl)
            mx.eval(logits)
            out.append(np.asarray(logits[0, -1].astype(mx.float32)))
        return out

    print(f"{len(clips)} clips. loading bf16 baseline...", flush=True)
    m = load_model(args.model, dtype=mx.bfloat16); bf16 = prefill(m)
    del m; gc.collect(); mx.clear_cache()
    print("loading 8-bit...", flush=True)
    m = load_pretrained(args.mlx_8bit); q8 = prefill(m); del m; gc.collect()

    cosall, match = [], 0
    print("\n=== bf16 vs 8-bit (prefill next-token logits) ===")
    for c, a, b in zip(clips, bf16, q8):
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        am = int(a.argmax() == b.argmax()); match += am; cosall.append(cos)
        print(f"  {os.path.basename(c)[:40]:40}  cos={cos:.5f}  argmax {'=' if am else 'x'}")
    print(f"\nmean cos = {np.mean(cosall):.5f}   argmax match = {match}/{len(clips)}")


if __name__ == "__main__":
    main()
