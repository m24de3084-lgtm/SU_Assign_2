from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_audio(path: str | Path, sample_rate: int | None = None) -> tuple[torch.Tensor, int]:
    sr, waveform_np = wavfile.read(str(path))
    waveform_np = _to_float32(waveform_np)
    if waveform_np.ndim == 1:
        waveform = torch.from_numpy(waveform_np).unsqueeze(0)
    else:
        waveform = torch.from_numpy(waveform_np.T)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate is not None and sr != sample_rate:
        waveform = torch.from_numpy(
            _resample_linear(waveform.squeeze(0).numpy(), sr, sample_rate)
        ).unsqueeze(0)
        sr = sample_rate
    return waveform, sr


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    ensure_parent(path)
    clipped = waveform.squeeze(0).detach().cpu().numpy().clip(-1.0, 1.0)
    wavfile.write(str(path), sample_rate, (clipped * 32767.0).astype(np.int16))


def _to_float32(waveform_np: np.ndarray) -> np.ndarray:
    if np.issubdtype(waveform_np.dtype, np.integer):
        return waveform_np.astype(np.float32) / np.iinfo(waveform_np.dtype).max
    return waveform_np.astype(np.float32)


def _resample_linear(waveform: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    if orig_sr == new_sr:
        return waveform.astype(np.float32)
    duration = len(waveform) / float(orig_sr)
    old_times = np.linspace(0.0, duration, num=len(waveform), endpoint=False)
    new_length = max(1, int(round(duration * new_sr)))
    new_times = np.linspace(0.0, duration, num=new_length, endpoint=False)
    return np.interp(new_times, old_times, waveform).astype(np.float32)
