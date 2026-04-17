from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .audio_io import load_audio


LABEL_TO_ID = {"en": 0, "hi": 1}


class FrameLanguageIdentifier(nn.Module):
    def __init__(self, n_mels: int = 80, hidden_dim: int = 128, num_classes: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_mels, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.classifier = nn.Conv1d(hidden_dim, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(features)
        return self.classifier(hidden)


@dataclass
class FrameExample:
    feature: torch.Tensor
    label: int


class LIDDataset(Dataset[FrameExample]):
    def __init__(self, audio_path: str | Path, labels_path: str | Path, sample_rate: int = 16000) -> None:
        waveform, sr = load_audio(audio_path, sample_rate)
        self.examples: list[FrameExample] = []
        labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=80)(waveform).squeeze(0)
        hop_sec = 256 / sr
        for row in labels:
            start_idx = int(row["start"] / hop_sec)
            end_idx = max(start_idx + 1, int(row["end"] / hop_sec))
            frame_feat = mel[:, start_idx:end_idx]
            if frame_feat.numel() == 0:
                continue
            self.examples.append(
                FrameExample(
                    feature=frame_feat,
                    label=LABEL_TO_ID[row["label"]],
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> FrameExample:
        return self.examples[index]


def _collate(batch: list[FrameExample]) -> tuple[torch.Tensor, torch.Tensor]:
    max_frames = max(item.feature.size(-1) for item in batch)
    feats = []
    labels = []
    for item in batch:
        padded = torch.zeros(item.feature.size(0), max_frames)
        padded[:, : item.feature.size(-1)] = item.feature
        feats.append(padded)
        labels.append(item.label)
    return torch.stack(feats), torch.tensor(labels)


def train_lid_model(
    audio_path: str | Path,
    labels_path: str | Path,
    model_out: str | Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
) -> None:
    dataset = LIDDataset(audio_path, labels_path)
    if len(dataset) == 0:
        raise ValueError("No LID training examples found. Check pseudo labels first.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate)
    model = FrameLanguageIdentifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for feats, labels in loader:
            logits = model(feats)
            pooled = logits.mean(dim=-1)
            loss = criterion(pooled, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_out)


def load_lid_model(path: str | Path) -> FrameLanguageIdentifier:
    model = FrameLanguageIdentifier()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
