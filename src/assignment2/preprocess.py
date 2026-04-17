from __future__ import annotations

import torch


def spectral_subtraction_denoise(
    waveform: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    noise_frames: int = 30,
) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=waveform.device)
    spec = torch.stft(
        waveform.squeeze(0),
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    magnitude = spec.abs()
    phase = torch.angle(spec)
    noise_profile = magnitude[:, :noise_frames].mean(dim=1, keepdim=True)
    cleaned_mag = torch.clamp(magnitude - noise_profile, min=0.01 * magnitude.mean())
    cleaned_spec = torch.polar(cleaned_mag, phase)
    denoised = torch.istft(cleaned_spec, n_fft=n_fft, hop_length=hop_length, window=window)
    denoised = denoised / denoised.abs().max().clamp_min(1e-6)
    return denoised.unsqueeze(0)

