from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adversarial import run_fgsm_on_segment
from .anti_spoof import train_and_evaluate_spoof
from .audio_io import load_audio, save_audio
from .config import PipelineConfig
from .download import download_youtube_segment
from .ipa import write_ipa
from .lid import train_lid_model
from .preprocess import spectral_subtraction_denoise
from .prosody import align_and_warp_prosody
from .transcribe import build_pseudo_lid_labels, transcribe_with_bias
from .translation import write_translation
from .tts import extract_speaker_embedding, synthesize_text


def run_stage(config: PipelineConfig, stage: str) -> None:
    paths = config.section("paths")
    models = config.section("models")
    transcription = config.section("transcription")
    lid_cfg = config.section("lid")
    anti_spoof = config.section("anti_spoof")
    sample_rate = int(config.get("sample_rate", 22050))

    if stage in {"download", "all"}:
        download_youtube_segment(
            url=config.get("youtube_url"),
            start_time=config.get("segment_start"),
            duration_sec=int(config.get("segment_duration_sec")),
            raw_dir=config.resolve_path("raw_dir"),
            output_wav=config.resolve_path("original_wav"),
            sample_rate=sample_rate,
        )

    if stage in {"preprocess", "all"}:
        waveform, sr = load_audio(config.resolve_path("original_wav"), sample_rate)
        denoised = spectral_subtraction_denoise(waveform)
        save_audio(config.resolve_path("denoised_wav"), denoised, sr)

    if stage in {"stt", "all"}:
        transcription_audio_key = transcription.get("input_audio", "denoised_wav")
        transcript = transcribe_with_bias(
            audio_path=config.resolve_path(transcription_audio_key),
            model_name=models["stt_model"],
            terms_path=config.resolve_path("syllabus_terms"),
            output_json=config.resolve_path("transcript_json"),
            language=transcription["language"],
            task=transcription["task"],
            bias_strength=float(transcription["bias_strength"]),
            max_new_tokens=int(transcription["max_new_tokens"]),
            chunk_length_s=int(transcription["chunk_length_s"]),
            stride_length_s=int(transcription["stride_length_s"]),
            batch_size=int(transcription["batch_size"]),
        )
        build_pseudo_lid_labels(
            transcript,
            output_json=config.resolve_path("lid_pseudo_labels_json"),
        )

    if stage in {"text", "all"}:
        transcript_path = config.resolve_path("transcript_json")
        if not transcript_path.exists():
            raise FileNotFoundError(
                f"Transcript not found at {transcript_path}. Run the `stt` stage first."
            )
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
        transcript_text = transcript.get("text", "")
        if not transcript_text.strip():
            raise ValueError("Transcript JSON exists but contains no `text` field.")
        write_ipa(transcript_text, config.resolve_path("unified_ipa_txt"))
        write_translation(
            transcript_text,
            config.resolve_path("translation_dictionary_csv"),
            config.resolve_path("translated_txt"),
        )

    if stage == "tts":
        translated_path = config.resolve_path("translated_txt")
        if translated_path.exists():
            synth_text = translated_path.read_text(encoding="utf-8").strip()
        else:
            transcript_path = config.resolve_path("transcript_json")
            if not transcript_path.exists():
                raise FileNotFoundError(
                    f"Neither translated text nor transcript was found. Run the `text` stage first."
                )
            transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            synth_text = transcript.get("text", "").strip()
        if not synth_text:
            raise ValueError("No text available for TTS synthesis.")
        synthesize_text(
            text=synth_text,
            model_name=models["tts_model"],
            output_wav=config.resolve_path("final_wav"),
            sample_rate=sample_rate,
        )

    if stage in {"lid-train", "all"}:
        train_lid_model(
            audio_path=config.resolve_path("denoised_wav"),
            labels_path=config.resolve_path("lid_pseudo_labels_json"),
            model_out=config.resolve_path("lid_model_pt"),
            batch_size=int(lid_cfg["batch_size"]),
            epochs=int(lid_cfg["epochs"]),
            learning_rate=float(lid_cfg["learning_rate"]),
        )

    if stage in {"speaker", "all"}:
        voice_ref = config.resolve_path("voice_reference_wav")
        if voice_ref.exists():
            extract_speaker_embedding(
                voice_reference_wav=voice_ref,
                output_path=config.resolve_path("speaker_embedding_pt"),
                model_name=models["speaker_model"],
            )

    if stage in {"prosody", "all"}:
        align_and_warp_prosody(
            reference_wav=config.resolve_path("original_wav"),
            synthesized_wav=config.resolve_path("final_wav"),
            output_wav=config.resolve_path("final_wav"),
            alignment_json=config.resolve_path("prosody_alignment_json"),
            sample_rate=sample_rate,
        )

    if stage == "anti-spoof":
        train_and_evaluate_spoof(
            real_wav=config.resolve_path("voice_reference_wav"),
            spoof_wav=config.resolve_path("final_wav"),
            model_out=config.resolve_path("spoof_model_pt"),
            metrics_out=config.resolve_path("spoof_metrics_json"),
            batch_size=int(anti_spoof["batch_size"]),
            epochs=int(anti_spoof["epochs"]),
            learning_rate=float(anti_spoof["learning_rate"]),
        )

    if stage == "adversarial":
        run_fgsm_on_segment(
            lid_model_path=config.resolve_path("lid_model_pt"),
            audio_path=config.resolve_path("denoised_wav"),
            metrics_out=config.resolve_path("fgsm_metrics_json"),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage",
        default="all",
        choices=[
            "all",
            "download",
            "preprocess",
            "stt",
            "text",
            "tts",
            "lid-train",
            "speaker",
            "prosody",
            "anti-spoof",
            "adversarial",
        ],
    )
    args = parser.parse_args()
    config = PipelineConfig.from_file(args.config)
    run_stage(config, args.stage)


if __name__ == "__main__":
    main()
