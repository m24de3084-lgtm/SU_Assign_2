from __future__ import annotations

import json
from pathlib import Path

import torch
import torchaudio
from torch import nn

from .audio_io import load_audio
from .lid import load_lid_model


def _snr_db(clean: torch.Tensor, noise: torch.Tensor) -> float:
    clean_power = clean.pow(2).mean().clamp_min(1e-8)
    noise_power = noise.pow(2).mean().clamp_min(1e-8)
    return float(10 * torch.log10(clean_power / noise_power).item())


def run_fgsm_on_segment(
    lid_model_path: str | Path,
    audio_path: str | Path,
    metrics_out: str | Path,
    epsilon: float = 0.0005,
) -> None:
    model = load_lid_model(lid_model_path)
    model.train()
    waveform, sr = load_audio(audio_path, 16000)
    features = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=80)(waveform).unsqueeze(0)
    features.requires_grad_(True)
    target = torch.tensor([0])
    logits = model(features)
    pooled = logits.mean(dim=-1)
    loss = nn.CrossEntropyLoss()(pooled, target)
    loss.backward()
    perturbation = epsilon * features.grad.sign()
    attacked = features + perturbation
    attacked_logits = model(attacked).mean(dim=-1)
    predicted = int(attacked_logits.argmax(dim=-1).item())
    snr = _snr_db(features.detach(), perturbation.detach())
    Path(metrics_out).write_text(
        json.dumps(
            {
                "epsilon": epsilon,
                "predicted_label_after_attack": predicted,
                "snr_db": snr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

