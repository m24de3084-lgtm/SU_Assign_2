from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dictionary(path: str | Path) -> dict[str, str]:
    frame = pd.read_csv(path)
    return dict(zip(frame["source"].astype(str).str.lower(), frame["target_mai"].astype(str)))


def translate_text(text: str, dictionary_path: str | Path) -> str:
    lexicon = load_dictionary(dictionary_path)
    translated = []
    for token in text.split():
        clean = token.strip(".,!?;:").lower()
        translated.append(lexicon.get(clean, token))
    return " ".join(translated)


def write_translation(text: str, dictionary_path: str | Path, output_path: str | Path) -> str:
    translated = translate_text(text, dictionary_path)
    Path(output_path).write_text(translated, encoding="utf-8")
    return translated

