# Assignment 2 Speech Understanding Pipeline

This repository gives you a runnable starter pipeline for Assignment 2 using a 10-minute YouTube segment as the lecture source.

Default source:

- YouTube: `https://youtu.be/ZPUtA3W-7_I?si=wCClM6UD1HmuYHTa`
- Start: `02:20:00`
- Duration: `600` seconds
- Default target LRL: `Maithili (mai)`

## Folder Structure

```text
.
├── configs/
│   └── default.yaml
├── data/
│   ├── manifests/
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
├── outputs/
│   └── .gitkeep
├── resources/
│   ├── maithili_dictionary.csv
│   └── syllabus_terms.txt
├── src/
│   └── assignment2/
│       ├── __init__.py
│       ├── adversarial.py
│       ├── anti_spoof.py
│       ├── audio_io.py
│       ├── cli.py
│       ├── config.py
│       ├── download.py
│       ├── ipa.py
│       ├── lid.py
│       ├── lm.py
│       ├── preprocess.py
│       ├── prosody.py
│       ├── transcribe.py
│       ├── translation.py
│       └── tts.py
├── pipeline.py
└── requirements.txt
```

## Setup

1. Create a virtual environment.
2. Install Python dependencies.
3. Make sure `ffmpeg` is installed and available in your shell.
4. Make sure `yt-dlp` is available. It is also included in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

Run the default end-to-end pipeline:

```bash
python pipeline.py --config configs/default.yaml
```

This will:

- download the configured 10-minute lecture segment
- denoise and normalize it
- build an n-gram language model from the syllabus terms
- run Whisper transcription with a custom term-biasing logits processor
- generate pseudo frame-level LID labels
- convert transcript to a simplified IPA representation
- translate with the included dictionary-based Maithili mapping
- synthesize target speech with MMS-TTS
- extract speaker embedding from `student_voice_ref.wav` if present
- compute prosody alignment artifacts

## Important Notes

- For Part I Task 1.1, you should manually improve the pseudo LID labels in `outputs/lid_pseudo_labels.json` and then train the LID model on those corrected labels.
- For Part II Task 2.2, extend `resources/maithili_dictionary.csv` toward the required 500-word technical glossary.
- For Part III, place your 60-second voice reference at `data/student_voice_ref.wav`.
- The default TTS backend is `facebook/mms-tts-mai`, which is a practical LRL option for this assignment.
- The prosody step currently saves alignment paths and energy-warped output. It is a strong starter implementation, but you should report its limitations honestly in your write-up.

## Useful Commands

Download and trim only:

```bash
python pipeline.py --config configs/default.yaml --stage download
```

Transcribe only:

```bash
python pipeline.py --config configs/default.yaml --stage stt
```

Train the LID model after you prepare frame labels:

```bash
python pipeline.py --config configs/default.yaml --stage lid-train
```

Run spoofing evaluation:

```bash
python pipeline.py --config configs/default.yaml --stage anti-spoof
```

Run FGSM robustness check:

```bash
python pipeline.py --config configs/default.yaml --stage adversarial
```

## Output Artifacts

Expected outputs go into `outputs/`:

- `original_segment.wav`
- `denoised_segment.wav`
- `transcript.json`
- `lid_pseudo_labels.json`
- `unified_ipa.txt`
- `translated_mai.txt`
- `output_LRL_cloned.wav`
- `speaker_embedding.pt`
- `prosody_alignment.json`
- `spoof_metrics.json`
- `fgsm_metrics.json`

## Model References

- STT: `openai/whisper-small`
- TTS: `facebook/mms-tts-mai`
- Speaker embedding proxy: `facebook/wav2vec2-base`

## Report Advice

Use this repo as your implementation base, but in the report make sure you clearly distinguish:

- what is fully implemented here
- what you manually corrected or fine-tuned
- what assumptions were made for Hinglish phonology and LRL translation
