from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path


class NGramLanguageModel:
    def __init__(self, order: int = 3) -> None:
        self.order = order
        self.context_counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

    def fit_text(self, text: str) -> None:
        tokens = ["<s>"] * (self.order - 1) + text.lower().split() + ["</s>"]
        for index in range(self.order - 1, len(tokens)):
            context = tuple(tokens[index - self.order + 1 : index])
            word = tokens[index]
            self.context_counts[context][word] += 1

    def fit_file(self, path: str | Path) -> None:
        text = Path(path).read_text(encoding="utf-8")
        self.fit_text(text)

    def score(self, context: list[str], word: str) -> float:
        context_tuple = tuple((context or ["<s>"] * (self.order - 1))[-(self.order - 1) :])
        counter = self.context_counts.get(context_tuple, Counter())
        total = sum(counter.values()) + len(counter) + 1
        return (counter[word.lower()] + 1) / total


def load_bias_terms(path: str | Path) -> list[str]:
    return [
        line.strip().lower()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

