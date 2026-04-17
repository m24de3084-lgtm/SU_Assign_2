from __future__ import annotations

from pathlib import Path


DEVANAGARI_TO_IPA = {
    "अ": "ə",
    "आ": "aː",
    "इ": "i",
    "ई": "iː",
    "उ": "u",
    "ऊ": "uː",
    "ए": "eː",
    "ओ": "oː",
    "क": "k",
    "ख": "kʰ",
    "ग": "g",
    "च": "tʃ",
    "ज": "dʒ",
    "ट": "ʈ",
    "ड": "ɖ",
    "त": "t̪",
    "द": "d̪",
    "न": "n",
    "प": "p",
    "ब": "b",
    "म": "m",
    "य": "j",
    "र": "r",
    "ल": "l",
    "व": "ʋ",
    "स": "s",
    "ह": "ɦ",
    "ा": "aː",
    "ि": "i",
    "ी": "iː",
    "ु": "u",
    "ू": "uː",
    "े": "eː",
    "ो": "oː",
    "ं": "ŋ",
}

LATIN_HINTS = {
    "sh": "ʃ",
    "ch": "tʃ",
    "kh": "kʰ",
    "th": "t̪ʰ",
    "dh": "d̪ʱ",
    "aa": "aː",
    "ii": "iː",
    "oo": "uː",
}


def hinglish_to_ipa(text: str) -> str:
    result = []
    index = 0
    lower = text.lower()
    while index < len(lower):
        matched = False
        for pattern, ipa in LATIN_HINTS.items():
            if lower[index : index + len(pattern)] == pattern:
                result.append(ipa)
                index += len(pattern)
                matched = True
                break
        if matched:
            continue
        char = text[index]
        result.append(DEVANAGARI_TO_IPA.get(char, lower[index]))
        index += 1
    return "".join(result)


def write_ipa(text: str, output_path: str | Path) -> str:
    ipa = hinglish_to_ipa(text)
    Path(output_path).write_text(ipa, encoding="utf-8")
    return ipa

