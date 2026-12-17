"""Audio preprocessing for hummed recordings.

Pipeline:
    load/convert -> denoise -> trim & shorten silence -> normalize volume

Output is a mono float32 waveform at a fixed sample rate, ready for
feature extraction (pitch, melody contour, rhythm).
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

from .config import PreprocessConfig


class PreprocessError(ValueError):
    """Raised when a recording cannot be used (empty, too short, silent)."""


# ---------------------------------------------------------------- loading
def load_audio(path: str | Path, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Load any supported file (wav/mp3/m4a/ogg/flac...) as mono float32 at cfg.sample_rate."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    y, _ = librosa.load(path, sr=cfg.sample_rate, mono=cfg.mono)
    return y.astype(np.float32)


# ---------------------------------------------------------- noise removal
def _quietest_segment(y: np.ndarray, sr: int, frac: float = 0.1, frame_s: float = 0.05) -> np.ndarray | None:
    """Concatenate the quietest ~frac of frames: a good estimate of background noise."""
    frame = int(frame_s * sr)
    n = len(y) // frame
    if n < 10:
        return None
    frames = y[: n * frame].reshape(n, frame)
    energy = np.sqrt((frames ** 2).mean(axis=1))
    k = max(2, int(n * frac))
    return frames[np.argsort(energy)[:k]].reshape(-1)


def reduce_noise(y: np.ndarray, sr: int, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Spectral-gating noise reduction.

    The noise profile is learned from the quietest frames of the recording
    (hums usually start/end with background-only audio).
    """
    import noisereduce as nr

    noise = _quietest_segment(y, sr)
    kwargs = dict(y=y, sr=sr, stationary=True, prop_decrease=cfg.noise_prop_decrease)
    if noise is not None:
        kwargs["y_noise"] = noise
    return nr.reduce_noise(**kwargs).astype(np.float32)


# ------------------------------------------------------------ silence
def trim_silence(y: np.ndarray, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Remove leading and trailing silence."""
    trimmed, _ = librosa.effects.trim(y, top_db=cfg.trim_top_db)
    return trimmed


def shorten_internal_silence(
    y: np.ndarray, sr: int, cfg: PreprocessConfig = PreprocessConfig()
) -> np.ndarray:
    """Cap long pauses inside the recording at cfg.max_internal_silence_s.

    Short pauses are kept (they carry rhythm information); only long
    dead-air stretches are shortened.
    """
    intervals = librosa.effects.split(y, top_db=cfg.split_top_db)
    if len(intervals) <= 1:
        return y

    max_gap = int(cfg.max_internal_silence_s * sr)
    pieces = [y[intervals[0][0]:intervals[0][1]]]
    for (_, prev_end), (start, end) in zip(intervals[:-1], intervals[1:]):
        gap = start - prev_end
        keep = min(gap, max_gap)
        pieces.append(y[prev_end:prev_end + keep])  # kept (shortened) pause
        pieces.append(y[start:end])
    return np.concatenate(pieces)


# ------------------------------------------------------- normalization
def normalize_volume(y: np.ndarray, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """RMS-match to cfg.target_rms_db, then clip-safe peak limit to cfg.target_peak."""
    rms = np.sqrt(np.mean(y ** 2))
    if rms < 1e-8:
        raise PreprocessError("Recording is silent.")
    target_rms = 10 ** (cfg.target_rms_db / 20)
    y = y * (target_rms / rms)
    peak = np.max(np.abs(y))
    if peak > cfg.target_peak:
        y = y * (cfg.target_peak / peak)
    return y.astype(np.float32)


# ------------------------------------------------------------ pipeline
def preprocess_audio(
    y: np.ndarray, sr: int, cfg: PreprocessConfig = PreprocessConfig()
) -> Tuple[np.ndarray, int]:
    """Run the full pipeline on an in-memory waveform. Returns (waveform, sr)."""
    if y.ndim > 1:  # (channels, samples) -> mono
        y = librosa.to_mono(y)
    if sr != cfg.sample_rate:
        y = librosa.resample(y, orig_sr=sr, target_sr=cfg.sample_rate)
        sr = cfg.sample_rate
    y = y.astype(np.float32)

    if y.size == 0 or np.max(np.abs(y)) < 1e-6:
        raise PreprocessError("Recording is empty or silent.")

    if cfg.denoise:
        y = reduce_noise(y, sr, cfg)
    y = trim_silence(y, cfg)
    y = shorten_internal_silence(y, sr, cfg)

    if len(y) / sr < cfg.min_duration_s:
        raise PreprocessError(
            f"Recording too short after cleanup ({len(y) / sr:.2f}s < {cfg.min_duration_s}s)."
        )
    y = normalize_volume(y, cfg)
    return y, sr


def preprocess_file(
    in_path: str | Path,
    out_path: str | Path | None = None,
    cfg: PreprocessConfig = PreprocessConfig(),
) -> np.ndarray:
    """Load a file, preprocess it, and optionally save as 16-bit WAV."""
    y = load_audio(in_path, cfg)
    y, sr = preprocess_audio(y, cfg.sample_rate, cfg)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, y, sr, subtype="PCM_16")
    return y
