from __future__ import annotations

from pathlib import Path
import re

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, VitsModel, Wav2Vec2Model, Wav2Vec2Processor

from .audio_io import load_audio, save_audio


def extract_speaker_embedding(
    voice_reference_wav: str | Path,
    output_path: str | Path,
    model_name: str,
) -> None:
    wav, sr = load_audio(voice_reference_wav, 16000)
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name)
    inputs = processor(wav.squeeze(0).numpy(), sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
    embedding = hidden.mean(dim=1).squeeze(0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(embedding, output_path)


def synthesize_text(
    text: str,
    model_name: str,
    output_wav: str | Path,
    sample_rate: int,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VitsModel.from_pretrained(model_name)
    text_chunks = split_text_for_tts(text, tokenizer=tokenizer, max_words=20, max_tokens=140)
    waveform_parts: list[torch.Tensor] = []
    silence = torch.zeros(1, int(sample_rate * 0.2))
    for chunk in text_chunks:
        try:
            inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=160)
            input_length = int(inputs["input_ids"].shape[-1])
            if input_length < 2:
                continue
            with torch.no_grad():
                waveform = model(**inputs).waveform.cpu()
            if waveform.numel() == 0:
                continue
            waveform_parts.append(waveform)
            waveform_parts.append(silence.clone())
        except RuntimeError:
            continue
    if not waveform_parts:
        waveform_parts = [torch.zeros(1, sample_rate)]
    concatenated = torch.cat(waveform_parts, dim=-1)
    if getattr(model.config, "sampling_rate", sample_rate) != sample_rate:
        source_sr = int(getattr(model.config, "sampling_rate", sample_rate))
        concatenated = F.interpolate(
            concatenated.unsqueeze(0),
            size=int(concatenated.size(-1) * sample_rate / source_sr),
            mode="linear",
            align_corners=False,
        ).squeeze(0)
    save_audio(output_wav, concatenated, sample_rate)


def split_text_for_tts(
    text: str,
    tokenizer: AutoTokenizer,
    max_words: int = 20,
    max_tokens: int = 140,
) -> list[str]:
    text = sanitize_tts_text(text)
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        candidate = " ".join(current).strip()
        token_count = int(tokenizer(candidate, return_tensors="pt", truncation=False)["input_ids"].shape[-1])
        if len(current) >= max_words or token_count >= max_tokens or word.endswith((".", "!", "?")):
            if len(current) == 1:
                chunks.append(candidate)
                current = []
            else:
                last = current.pop()
                chunks.append(" ".join(current).strip())
                current = [last]
    if current:
        chunks.append(" ".join(current).strip())
    return [chunk for chunk in chunks if chunk and len(chunk) > 1]


def sanitize_tts_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"[^\w\s.,!?'\-\u0900-\u097f]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text
