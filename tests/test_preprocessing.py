import numpy as np
import pytest

from musique.config import PreprocessConfig
from musique.preprocessing import PreprocessError, preprocess_audio

SR = 44100


def make_hum(seconds=3.0, sr=SR, freq=220.0, noise=0.02, lead=0.8, trail=0.8, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * freq * t)
    y = np.concatenate([np.zeros(int(lead * sr)), tone, np.zeros(int(trail * sr))])
    return (y + noise * rng.standard_normal(len(y))).astype(np.float32)


def test_output_is_mono_and_resampled():
    cfg = PreprocessConfig()
    y, sr = preprocess_audio(make_hum(), SR, cfg)
    assert sr == cfg.sample_rate
    assert y.ndim == 1 and y.dtype == np.float32


def test_stereo_is_converted_to_mono():
    stereo = np.stack([make_hum(seed=1), make_hum(seed=2)])
    y, _ = preprocess_audio(stereo, SR)
    assert y.ndim == 1


def test_silence_is_trimmed():
    y, sr = preprocess_audio(make_hum(seconds=3, lead=1.0, trail=1.0), SR)
    assert 2.5 < len(y) / sr < 3.5  # ~3s hum, ~2s padding removed


def test_long_internal_pause_is_shortened():
    a = make_hum(seconds=1.5, lead=0, trail=0, seed=1)
    gap = np.zeros(int(2.0 * SR), dtype=np.float32)
    y_in = np.concatenate([a, gap, a])
    y, sr = preprocess_audio(y_in, SR, PreprocessConfig(denoise=False))
    assert len(y) / sr < 3.0 + 0.6  # 2s pause capped near 0.35s


def test_volume_is_normalized_and_not_clipped():
    quiet, _ = preprocess_audio(make_hum() * 0.05, SR)
    loud, _ = preprocess_audio(make_hum() * 3.0, SR)
    rms = lambda x: np.sqrt(np.mean(x ** 2))
    assert abs(rms(quiet) - rms(loud)) / rms(loud) < 0.15
    assert np.max(np.abs(quiet)) <= 0.951 and np.max(np.abs(loud)) <= 0.951


def test_noise_is_reduced():
    noisy = make_hum(noise=0.05)
    cleaned, sr = preprocess_audio(noisy, SR)
    # noise floor (quietest 10% of frames) should be lower after denoising
    def floor(x):
        frames = np.abs(x[: len(x) // 512 * 512]).reshape(-1, 512).mean(axis=1)
        return np.percentile(frames, 10) / frames.max()
    raw_trim, _ = preprocess_audio(noisy, SR, PreprocessConfig(denoise=False))
    assert floor(cleaned) <= floor(raw_trim)


def test_silent_input_raises():
    with pytest.raises(PreprocessError):
        preprocess_audio(np.zeros(SR * 2, dtype=np.float32), SR)


def test_too_short_raises():
    with pytest.raises(PreprocessError):
        preprocess_audio(make_hum(seconds=0.3, lead=0.1, trail=0.1), SR)
