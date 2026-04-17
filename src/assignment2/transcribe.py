from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, WhisperForConditionalGeneration, pipeline

from .audio_io import load_audio


def transcribe_with_bias(
    audio_path: str | Path,
    model_name: str,
    terms_path: str | Path,
    output_json: str | Path,
    language: str | None,
    task: str,
    bias_strength: float,
    max_new_tokens: int,
    chunk_length_s: int,
    stride_length_s: int,
    batch_size: int,
) -> dict[str, Any]:
    del terms_path
    del bias_strength
    del stride_length_s
    del batch_size

    processor = AutoProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name, low_cpu_mem_usage=True)
    safe_max_new_tokens = _safe_whisper_max_new_tokens(
        model=model,
        processor=processor,
        language=language,
        task=task,
        requested_max_new_tokens=max_new_tokens,
    )

    asr = pipeline(
        task="automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=0 if torch.cuda.is_available() else -1,
    )

    waveform, sample_rate = load_audio(audio_path, sample_rate=16000)
    samples_per_chunk = int(chunk_length_s * sample_rate)
    total_samples = waveform.size(-1)

    chunks: list[dict[str, Any]] = []
    cleaned_text_parts: list[str] = []

    for chunk_index, start_sample in enumerate(range(0, total_samples, samples_per_chunk)):
        end_sample = min(start_sample + samples_per_chunk, total_samples)
        chunk_waveform = waveform[:, start_sample:end_sample]
        raw_result = asr(
            {
                "raw": chunk_waveform.squeeze(0).numpy(),
                "sampling_rate": sample_rate,
            },
            return_timestamps=False,
            generate_kwargs={
                "task": task,
                "max_new_tokens": safe_max_new_tokens,
                "condition_on_prev_tokens": False,
                "temperature": 0.0,
                "do_sample": False,
                "num_beams": 1,
                "compression_ratio_threshold": None,
                "logprob_threshold": None,
                "no_speech_threshold": None,
            },
        )

        raw_text = raw_result.get("text", "").strip()
        cleaned_text = clean_transcript_text(raw_text)
        chunk_start_sec = round(start_sample / sample_rate, 2)
        chunk_end_sec = round(end_sample / sample_rate, 2)

        if not cleaned_text:
            continue

        chunks.append(
            {
                "id": chunk_index,
                "text": cleaned_text,
                "timestamp": [chunk_start_sec, chunk_end_sec],
            }
        )
        cleaned_text_parts.append(cleaned_text)

    result = {
        "text": " ".join(cleaned_text_parts).strip(),
        "chunks": chunks,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def build_pseudo_lid_labels(
    transcript: dict[str, Any],
    output_json: str | Path,
    frame_hop_sec: float = 0.01,
) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = []
    for chunk in transcript.get("chunks", []):
        text = chunk.get("text", "").strip()
        start, end = chunk.get("timestamp", [None, None])
        if start is None or end is None or not text:
            continue
        words = text.split()
        if not words:
            continue
        duration = max(end - start, frame_hop_sec)
        per_word = duration / len(words)
        current = start
        for word in words:
            label = infer_token_language(word)
            word_end = min(end, current + per_word)
            frame = current
            while frame < word_end:
                labels.append(
                    {
                        "start": round(frame, 3),
                        "end": round(min(frame + frame_hop_sec, word_end), 3),
                        "text": word,
                        "label": label,
                    }
                )
                frame += frame_hop_sec
            current = word_end
    Path(output_json).write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    return labels


def infer_token_language(text: str) -> str:
    devanagari = any("\u0900" <= char <= "\u097f" for char in text)
    if devanagari:
        return "hi"
    hindi_roman_cues = {"hai", "nahi", "kya", "ka", "ki", "aur", "kyunki", "samjho", "nahi", "haan"}
    lower = re.sub(r"[^a-zA-Z\u0900-\u097f]+", " ", text.lower())
    if any(token in lower.split() for token in hindi_roman_cues):
        return "hi"
    return "en"


def clean_transcript_text(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = _remove_long_repetitions(text)
    text = _remove_duplicate_words(text)
    text = re.sub(r"\b([A-Za-z]{1,4})\1{2,}\b", "", text)
    text = re.sub(r"\s+", " ", text).strip(" .,")
    if _looks_like_gibberish(text):
        return ""
    return text


def _remove_long_repetitions(text: str) -> str:
    pattern = re.compile(r"([A-Za-z]{2,20})(?:\1){2,}", re.IGNORECASE)
    previous = None
    while previous != text:
        previous = text
        text = pattern.sub(r"\1", text)
    return text


def _remove_duplicate_words(text: str) -> str:
    words = text.split()
    cleaned: list[str] = []
    prev_norm = None
    repeat_count = 0
    for word in words:
        norm = re.sub(r"[^a-zA-Z0-9\u0900-\u097f]+", "", word.lower())
        if norm and norm == prev_norm:
            repeat_count += 1
            if repeat_count >= 2:
                continue
        else:
            repeat_count = 0
        cleaned.append(word)
        prev_norm = norm
    return " ".join(cleaned)


def _looks_like_gibberish(text: str) -> bool:
    words = text.split()
    if not words:
        return True
    long_alpha_words = [w for w in words if re.fullmatch(r"[A-Za-z]+", w) and len(w) >= 5]
    vowelish = sum(any(ch in "aeiouAEIOU" for ch in w) for w in long_alpha_words)
    if long_alpha_words and vowelish / len(long_alpha_words) < 0.35:
        return True
    unique_ratio = len(set(words)) / max(len(words), 1)
    if len(words) > 10 and unique_ratio < 0.25:
        return True
    return False


def _safe_whisper_max_new_tokens(
    model: WhisperForConditionalGeneration,
    processor: Any,
    language: str | None,
    task: str,
    requested_max_new_tokens: int,
) -> int:
    max_target_positions = int(getattr(model.config, "max_target_positions", requested_max_new_tokens))
    if language:
        prompt_ids = processor.get_decoder_prompt_ids(language=language, task=task)
        prompt_token_count = len(prompt_ids)
    else:
        prompt_token_count = 1
    safe_budget = max(16, max_target_positions - prompt_token_count - 4)
    return min(int(requested_max_new_tokens), safe_budget)
