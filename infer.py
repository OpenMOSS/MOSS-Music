import torch

from moss_music.audio_io import load_audio
from moss_music.hf_inference import (
    configure_logging,
    read_env_device,
    resolve_attn_implementation,
    resolve_device,
    resolve_device_map,
    resolve_dtype,
    resolve_quantization_config,
)
from moss_music.modeling_moss_music import MossMusicModel
from moss_music.processing_moss_music import MossMusicProcessor


MODEL_PATH = "./weights/MOSS-Music-8B-Instruct"
AUDIO_PATH = "test/tonghua.mp3"
TEMPERATURE = 1.0
TOP_P = 0.8
TOP_K = 50


def main():
    configure_logging()
    device = read_env_device() or resolve_device()
    device_map, max_memory = resolve_device_map(device)
    model = MossMusicModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        dtype=resolve_dtype(device),
        device_map=device_map,
        max_memory=max_memory,
        attn_implementation=resolve_attn_implementation(device),
        quantization_config=resolve_quantization_config(),
    )
    model.eval()

    processor = MossMusicProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        enable_time_marker=True,
    )

    raw_audio = load_audio(
        AUDIO_PATH, sample_rate=processor.config.mel_sr, device=device
    )

    prompt = "Transcribe the lyrics of this song" # 转录出这首歌的歌词
    inputs = processor(text=prompt, audios=[raw_audio], return_tensors="pt")

    inputs = inputs.to(device)
    if inputs.get("audio_data") is not None:
        inputs["audio_data"] = inputs["audio_data"].to(model.dtype)

    audio_input_mask = inputs["input_ids"] == processor.audio_token_id
    inputs["audio_input_mask"] = audio_input_mask

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            num_beams=1,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            use_cache=True,
        )

    input_len = inputs["input_ids"].shape[1]
    transcription = processor.decode(
        generated_ids[0, input_len:], skip_special_tokens=True
    )
    print(transcription)


if __name__ == "__main__":
    main()
