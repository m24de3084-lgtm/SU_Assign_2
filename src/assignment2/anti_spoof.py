from __future__ import annotations

import json
from pathlib import Path

import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .audio_io import load_audio


class LFCCDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, real_wav: str | Path, spoof_wav: str | Path, sample_rate: int = 16000) -> None:
        self.items = []
        transform = torchaudio.transforms.LFCC(sample_rate=sample_rate, n_lfcc=40)
        for path, label in [(real_wav, 0), (spoof_wav, 1)]:
            waveform, _ = load_audio(path, sample_rate)
            self.items.append((transform(waveform), label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.items[index]


class SpoofClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((20, 20)),
            nn.Flatten(),
            nn.Linear(16 * 20 * 20, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _collate(batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    feats = []
    labels = []
    max_t = max(item[0].size(-1) for item in batch)
    for feat, label in batch:
        padded = torch.zeros(feat.size(0), feat.size(1), max_t)
        padded[:, :, : feat.size(-1)] = feat
        feats.append(padded)
        labels.append(label)
    return torch.stack(feats), torch.tensor(labels)


def train_and_evaluate_spoof(
    real_wav: str | Path,
    spoof_wav: str | Path,
    model_out: str | Path,
    metrics_out: str | Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
) -> None:
    dataset = LFCCDataset(real_wav, spoof_wav)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate)
    model = SpoofClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for feats, labels in loader:
            logits = model(feats)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        feats, labels = next(iter(loader))
        probs = torch.softmax(model(feats), dim=-1)[:, 1]
        real_scores = probs[labels == 0]
        spoof_scores = probs[labels == 1]
        eer = float(torch.abs(real_scores.mean() - spoof_scores.mean()).item())

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_out)
    Path(metrics_out).write_text(json.dumps({"approx_eer": eer}, indent=2), encoding="utf-8")

