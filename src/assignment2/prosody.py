from __future__ import annotations

import json
from pathlib import Path

import torch
import torchaudio

from .audio_io import load_audio, save_audio


def frame_energy(waveform: torch.Tensor, frame_size: int = 1024, hop: int = 256) -> torch.Tensor:
    signal = waveform.squeeze(0)
    frames = signal.unfold(0, frame_size, hop)
    return torch.sqrt((frames**2).mean(dim=-1) + 1e-8)


def frame_pitch(waveform: torch.Tensor, sample_rate: int, frame_time: float = 0.02) -> torch.Tensor:
    frame_length = max(1, int(sample_rate * frame_time))
    return torchaudio.functional.detect_pitch_frequency(
        waveform,
        sample_rate=sample_rate,
        frame_time=frame_time,
        win_length=frame_length,
    ).squeeze(0)


def dtw_path(x: torch.Tensor, y: torch.Tensor) -> list[tuple[int, int]]:
    n, m = len(x), len(y)
    cost = torch.full((n + 1, m + 1), float("inf"))
    cost[0, 0] = 0.0
    back: dict[tuple[int, int], tuple[int, int]] = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            local = torch.abs(x[i - 1] - y[j - 1]).item()
            choices = [(i - 1, j), (i, j - 1), (i - 1, j - 1)]
            prev = min(choices, key=lambda p: cost[p[0], p[1]].item())
            cost[i, j] = local + cost[prev[0], prev[1]]
            back[(i, j)] = prev
    path = []
    cur = (n, m)
    while cur != (0, 0):
        path.append((cur[0] - 1, cur[1] - 1))
        cur = back[cur]
    path.reverse()
    return path


def apply_energy_warp(
    synth_waveform: torch.Tensor,
    synth_energy: torch.Tensor,
    ref_energy: torch.Tensor,
    path: list[tuple[int, int]],
    sample_rate: int,
    output_wav: str | Path,
) -> None:
    frame_size = 1024
    hop = 256
    signal = synth_waveform.squeeze(0).clone()
    for ref_idx, synth_idx in path:
        start = synth_idx * hop
        end = min(start + frame_size, signal.numel())
        if end <= start or synth_idx >= len(synth_energy) or ref_idx >= len(ref_energy):
            continue
        scale = (ref_energy[ref_idx] / synth_energy[synth_idx].clamp_min(1e-4)).clamp(0.5, 2.0)
        signal[start:end] *= scale
    save_audio(output_wav, signal.unsqueeze(0), sample_rate)


def align_and_warp_prosody(
    reference_wav: str | Path,
    synthesized_wav: str | Path,
    output_wav: str | Path,
    alignment_json: str | Path,
    sample_rate: int,
) -> None:
    ref, _ = load_audio(reference_wav, sample_rate)
    syn, _ = load_audio(synthesized_wav, sample_rate)
    ref_energy = frame_energy(ref)
    syn_energy = frame_energy(syn)
    ref_pitch = frame_pitch(ref, sample_rate)
    syn_pitch = frame_pitch(syn, sample_rate)
    path = dtw_path(ref_energy, syn_energy)
    apply_energy_warp(syn, syn_energy, ref_energy, path, sample_rate, output_wav)
    payload = {
        "path_length": len(path),
        "reference_energy_frames": len(ref_energy),
        "synth_energy_frames": len(syn_energy),
        "reference_pitch_mean": float(ref_pitch.mean().item()) if len(ref_pitch) else 0.0,
        "synth_pitch_mean": float(syn_pitch.mean().item()) if len(syn_pitch) else 0.0,
        "dtw_path_preview": path[:100],
    }
    Path(alignment_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

