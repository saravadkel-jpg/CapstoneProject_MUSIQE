"""Central configuration for the MUSIQUE pipeline."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PreprocessConfig:
    # 1. Consistent format
    sample_rate: int = 22050          # Hz, everything is resampled to this
    mono: bool = True

    # 2. Noise reduction (spectral gating)
    denoise: bool = True
    noise_prop_decrease: float = 0.85  # 0..1, how aggressively to cut noise

    # 3. Silence handling
    trim_top_db: float = 30.0         # dB below peak considered silence (edges)
    split_top_db: float = 35.0        # dB below peak considered silence (inside)
    max_internal_silence_s: float = 0.35  # long pauses are shortened to this
    min_duration_s: float = 1.0       # reject recordings shorter than this

    # 4. Volume normalization
    target_peak: float = 0.95         # peak-normalize to this amplitude
    target_rms_db: float = -20.0      # then gently match loudness (RMS) to this
