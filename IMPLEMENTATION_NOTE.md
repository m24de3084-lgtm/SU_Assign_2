# Implementation Note

This note explains one design decision from each important part of my implementation.

## 1. STT Design Choice

I used fixed-window Whisper transcription with lightweight text cleanup. I chose this because it gave a cleaner and more stable transcript for this audio than a more aggressive decoding setup.

## 2. LID Design Choice

Instead of manually labeling the full 10-minute clip, I generated pseudo frame-level labels from the transcript chunks. My purpose here was to create a simple starting point that could later be refined manually. This saved time during implementation and still allowed me to build the complete LID pipeline structure.

## 3. Phonetic Mapping Design Choice

I used a rule-based Hinglish-aware mapping layer for IPA conversion. I chose this because code-switched text in Roman script often does not work well with standard single-language G2P tools, so a small hand-designed layer was easier to control and debug.

## 4. Translation Design Choice

For the low-resource language step, I selected Maithili and used a dictionary-driven mapping instead of a full machine translation model. I chose this because it is transparent, easy to extend, and suitable for gradually building toward the 500-word technical lexicon expected in the assignment.

## 5. TTS Design Choice

I split the input text into smaller synthesis chunks before passing it to the TTS model. I had to do this because long inputs caused instability and failures in the model. Chunked synthesis made the stage slower, but much more reliable on my machine.

## 6. Prosody Transfer Design Choice

I used dynamic time warping on frame-level energy features and also measured pitch statistics for analysis. I chose this because DTW provides an interpretable alignment path that is useful both for implementation and for reporting.

## 7. Practical Engineering Choice

I organized the project into separate stages such as `stt`, `text`, `tts`, and `prosody` so that I could resume execution from the point of failure. This turned out to be very useful because the full pipeline required several debugging iterations, and restarting everything from the beginning each time would have been inefficient.
