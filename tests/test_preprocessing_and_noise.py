"""Unit tests for audio preprocessing, duration checks, and deterministic SNR noise."""

import numpy as np

from indicspeech.data.noise import add_deterministic_noise
from indicspeech.data.preprocessing import (
    compute_duration_seconds,
    is_valid_duration,
    resample_to_mono_16k,
)


def test_resample_stereo_48k_to_mono_16k():
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=0)
    mono_16k = resample_to_mono_16k(stereo, orig_sr=sr, target_sr=16000)
    assert mono_16k.ndim == 1
    assert mono_16k.dtype == np.float32
    assert len(mono_16k) == 16000
    assert is_valid_duration(compute_duration_seconds(len(mono_16k), 16000))


def test_deterministic_noise_snr_and_reproducibility():
    rng = np.random.default_rng(0)
    clean = (0.2 * rng.standard_normal(16000)).astype(np.float32)

    assert np.allclose(add_deterministic_noise(clean, None), clean)

    n1 = add_deterministic_noise(clean, snr_db=10.0, seed=42, noise_type="pink")
    n2 = add_deterministic_noise(clean, snr_db=10.0, seed=42, noise_type="pink")
    assert np.allclose(n1, n2)

    # Verify realized SNR is close to 10 dB
    noise_est = n1 - clean
    realized_snr = 10.0 * np.log10(np.mean(clean**2) / np.mean(noise_est**2))
    assert abs(realized_snr - 10.0) < 0.5
