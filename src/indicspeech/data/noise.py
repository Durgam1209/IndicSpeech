"""Deterministic additive noise mixing for E5 noise robustness evaluation."""

from __future__ import annotations

import numpy as np


def _generate_pink_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    """Generate approximate 1/f pink noise via Voss-McCartney / spectral shaping."""
    white = rng.standard_normal(length)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    pink = np.fft.irfft(fft * scale, n=length)
    std = np.std(pink)
    if std > 0:
        pink = pink / std
    return pink.astype(np.float32)


def add_deterministic_noise(
    waveform: np.ndarray,
    snr_db: float | None,
    *,
    seed: int = 42,
    noise_type: str = "pink",
) -> np.ndarray:
    """Mix clean waveform with seeded noise at an exact target SNR (in dB).

    Args:
        waveform: Clean 1D float32 audio signal.
        snr_db: Target SNR in decibels. If None, returns clean copy unchanged.
        seed: RNG seed for reproducibility across models (E1, E2, E3).
        noise_type: 'white' or 'pink'.

    Returns:
        Noisy waveform clipped to [-1.0, 1.0] as float32.
    """
    sig = np.asarray(waveform, dtype=np.float32)
    if snr_db is None:
        return sig.copy()

    sig_power = float(np.mean(sig**2))
    if sig_power <= 1e-12:
        return sig.copy()

    rng = np.random.default_rng(seed)
    if noise_type == "white":
        noise = rng.standard_normal(len(sig)).astype(np.float32)
    elif noise_type == "pink":
        noise = _generate_pink_noise(len(sig), rng)
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type!r}")

    noise_power = float(np.mean(noise**2))
    if noise_power <= 1e-12:
        return sig.copy()

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    mixed = sig + scale * noise
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)
