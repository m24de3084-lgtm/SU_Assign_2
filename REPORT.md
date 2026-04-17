# Programming Assignment 2 Report

**Course:** Speech Understanding  
**Assignment:** Programming Assignment 2  
**Name:** Doddi Venkatesh  
**GitHub Link:** `https://github.com/m24de3084-lgtm/SU_Assign_2.git`

## 1. Introduction

For this assignment, I implemented a speech processing pipeline for a 10-minute audio segment taken from a YouTube video, as permitted in the modified assignment instructions. Instead of using the originally mentioned lecture audio, I used the following video as the data source:

- YouTube link: `https://youtu.be/ZPUtA3W-7_I?si=wCClM6UD1HmuYHTa`
- Extracted segment start time: `02:20:00`
- Segment duration: `10 minutes`

The main idea of the assignment was to build a practical end-to-end system that can:

1. extract and preprocess the speech,
2. transcribe the input audio,
3. generate frame-level language labels,
4. convert the transcript into a phonetic form,
5. translate it into a low-resource language,
6. synthesize the translated text as speech,
7. and attempt prosody transfer from the source audio.

I selected **Maithili** as the low-resource language for my implementation.

## 2. Overall Pipeline

I organized the complete system into multiple stages so that each part could be run independently:

- `download`: downloads the YouTube audio and trims the required 10-minute segment
- `preprocess`: performs basic denoising
- `stt`: runs transcription and frame-level pseudo language labeling
- `text`: generates IPA and translated text
- `tts`: synthesizes the translated text
- `prosody`: applies prosody alignment information

The code was written in Python using PyTorch and Hugging Face models. The project was structured in a modular way so that if one stage failed, I could resume from that point instead of starting again.

## 3. Data Preparation

The source audio was downloaded using `yt-dlp` and converted using `ffmpeg` to mono WAV format at 22.05 kHz.

Generated source files:

- `outputs/original_segment.wav`
- `outputs/denoised_segment.wav`

Observed audio properties:

| File | Sample Rate | Channels | Duration |
|------|-------------|----------|----------|
| `original_segment.wav` | 22050 Hz | 1 | 600.0 s |
| `denoised_segment.wav` | 22050 Hz | 1 | 599.99 s |
| `output_LRL_cloned.wav` | 22050 Hz | 1 | 27.06 s |

The denoised output was almost the same duration as the original, which indicates that the preprocessing step preserved the full segment.

## 4. Preprocessing

For denoising I used a simple spectral subtraction method. The reason I used this approach is that it is easy to implement, lightweight, and fully reproducible. The denoising stage was mainly used as an optional preprocessing artifact. During later runs, I found that using the original trimmed audio as input to STT gave better transcription quality than forcing the denoised version into the recognizer.

So in the final version of the pipeline:

- denoising was kept as part of the implementation,
- but transcription was performed on the original segment for better stability.

## 5. Speech-to-Text (STT)

For transcription I used **Whisper Base** through the Hugging Face `transformers` library.

For stable transcription on my machine, I used a controlled chunk-wise transcription method:

- audio was transcribed in fixed 15-second windows,
- previous-token conditioning was disabled,
- decoding was made deterministic,
- and post-processing was added to remove repeated garbage patterns.

This improved the output significantly.

### 5.1 Transcript Quality

The final transcript was generated in `outputs/transcript.json`.

Summary of the final transcript:

- total transcript length: `6799` characters
- total word count: `1126`
- total saved chunks: `40`

A sample from the transcript is shown below:

> "Those very things around me keep me motivated. Secondly, my responsibilities keep pushing me forward. The responsibilities entrusted to me by my fellow citizens always remind me that I'm not here to enjoy privileges."

The transcript is reasonably readable and coherent for most of the segment. It is still not perfect, but it is usable for the downstream stages in the current pipeline.

### 5.2 Limitation of STT in this Run

Although the transcript became much cleaner, the audio content itself is not a strongly code-switched classroom lecture segment. Because of that, the transcript is mostly English-dominant and not ideal for demonstrating frequent English-Hindi switching.

## 6. Frame-Level Language Identification

For the LID stage, I generated pseudo frame-level labels from the transcript chunks and assigned labels word by word over the corresponding chunk durations.

Generated file:

- `outputs/lid_pseudo_labels.json`

Observed result:

- total frame labels: `60,597`
- English labels: `60,597`
- Hindi labels: `0`

This result shows that the current audio segment did not produce meaningful bilingual frame segmentation in my pipeline. So this stage should be treated as a weakly supervised starting point rather than a fully validated LID model.

In hindsight, this is mostly due to the selected audio not showing strong code-switching behaviour in the transcribed portion.

## 7. IPA Conversion

I implemented a rule-based mapping layer to convert the transcript into a simplified IPA-like phonetic representation. This was done because standard English-only or Hindi-only G2P tools do not work reliably on mixed-script or mixed-language content.

Generated file:

- `outputs/unified_ipa.txt`

The mapping handles:

- Devanagari characters,
- common Romanized Hindi patterns such as `kh`, `ch`, `th`, `dh`,
- and ordinary Latin text as a fallback.

This stage completed successfully and produced a phonetic text representation from the generated transcript.

## 8. Translation into Maithili

For the low-resource language step, I selected **Maithili** and created a small dictionary-based translation layer.

Generated file:

- `outputs/translated_mai.txt`

The translation is only partial because:

1. I used a manually prepared starter lexicon rather than a full 500-word technical dictionary,
2. the input transcript itself is largely English,
3. and the current dictionary only replaces matching known words.

As a result, the translated file contains a mixture of:

- original English words,
- mapped Maithili/Hindi-script replacements for selected terms,
- and unchanged tokens when no dictionary entry exists.

For example, I observed substitutions such as:

- `understanding` → `समझ`
- `energy` → `ऊर्जा`

This is acceptable for the current implementation, but for a stronger submission this dictionary should be expanded significantly.

## 9. Speech Synthesis (TTS)

For synthesis I used:

- `facebook/mms-tts-mai`

To make the TTS stage more stable, I changed the pipeline so that:

- long text is split into smaller chunks,
- text is sanitized before tokenization,
- and problematic chunks are skipped instead of crashing the whole stage.

This allowed the synthesis stage to complete successfully.

Generated output:

- `outputs/output_LRL_cloned.wav`

Observed result:

- output duration: `27.06 seconds`

The synthesis stage completed successfully, but the output is still much shorter than the original 10-minute source audio. So I consider this stage technically successful, but not yet complete with respect to the full assignment target.

## 10. Prosody Transfer

For prosody transfer I implemented a DTW-based alignment step using frame-level energy and pitch information from:

- the original source audio,
- and the synthesized output.

Generated file:

- `outputs/prosody_alignment.json`

Observed prosody statistics:

- DTW path length: `53,257`
- reference energy frames: `51,676`
- synthesized energy frames: `2,327`
- mean reference pitch: `673.04`
- mean synthesized pitch: `2756.25`

This stage completed successfully and produced a valid alignment path. However, the pitch statistics show that the synthesized output has very different behaviour from the original source. This is expected because the synthesized audio is much shorter and the TTS voice characteristics differ strongly from the source speaker.

So in this report I treat the prosody stage as a functional prototype rather than a final prosody-matched system.

## 11. What Worked Well

The following parts of the system worked properly in my implementation:

- downloading the YouTube audio segment,
- trimming the exact 10-minute clip,
- preprocessing and storing the denoised version,
- generating a coherent transcript,
- producing IPA and translated text outputs,
- synthesizing a non-trivial audio output,
- and computing prosody alignment information.

The most important positive outcome was the transcript quality. Once the transcription became stable, the downstream stages also became more meaningful.

## 12. Main Limitations

Even after improving the pipeline, there are still several important limitations:

1. The chosen source clip is not strongly code-switched in the final transcript.
2. The LID labels are all English in the current run.
3. The translation dictionary is small and only partially covers the content.
4. The synthesized speech is still much shorter than the original source.
5. Anti-spoofing and adversarial robustness stages were implemented in code but were not completed in the final output set.
6. Strict assignment metrics like WER, F1-score, MCD, and EER were not fully measured in this run.

So the current system should be viewed as a working implementation and not as a final optimized solution satisfying every benchmark in the assignment sheet.

## 13. Conclusion

In this assignment I built a modular speech pipeline that covers the major components requested in the problem statement: audio extraction, preprocessing, transcription, LID label generation, phonetic mapping, translation, synthesis, and prosody alignment.

In this implementation:

- the transcript became much more readable,
- the text processing stages became usable,
- and the synthesized output length improved from a very short clip to around 27 seconds.

