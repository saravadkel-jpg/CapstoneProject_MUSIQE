# 🎵 MUSIQUE

**Identify a song from a hummed melody**, even when you don't know the lyrics, title, or artist.

Most recognition apps match the *original recording*. MUSIQUE is built for the harder case: you only remember the tune. It uses audio processing and machine learning to recognise melodies from humming or whistling.

## Pipeline

| Stage | Status | What happens |
|---|---|---|
| 1. Preprocessing | ✅ done | Convert to a consistent format, remove noise, trim silence, normalize volume |
| 2. Feature extraction | ⏳ next | Pitch (Librosa `pyin`), melody contour, rhythm |
| 3. Feature normalization | ⏳ | Handle different humming speeds and keys |
| 4. Matching | ⏳ | Dynamic Time Warping (DTW) against reference-song melodies, ranked by distance |
| 5. App / API | ⏳ | Record in browser/mobile, return top matches |

### Preprocessing details (`src/musique/preprocessing.py`)

1. **Consistent format** – any input (wav/mp3/m4a/ogg/flac) → mono, 22,050 Hz, float32.
2. **Noise reduction** – spectral gating; the noise profile is learned from the quietest frames.
3. **Silence handling** – leading/trailing silence trimmed; long internal pauses capped at 0.35 s (short pauses are kept because they carry rhythm).
4. **Volume normalization** – RMS-matched to -20 dB, peak-limited to avoid clipping.

Unusable recordings (silent, or too short after cleanup) raise a clear `PreprocessError`.
All parameters live in `src/musique/config.py`.

## Setup

```bash
git clone https://github.com/<your-username>/musique.git
cd musique
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
# For mp3/m4a input you may need ffmpeg:  sudo apt install ffmpeg  |  brew install ffmpeg
```

## Usage

```bash
# CLI
python -m musique.cli data/raw/my_hum.m4a -o data/processed/my_hum.wav
```

```python
from musique import preprocess_file

y = preprocess_file("data/raw/my_hum.wav", "data/processed/my_hum.wav")
```

## Tests

```bash
pip install pytest
pytest
```

## Project structure

```
musique/
├── src/musique/
│   ├── config.py          # pipeline parameters
│   ├── preprocessing.py   # load, denoise, trim, normalize
│   └── cli.py             # command-line entry point
├── tests/                 # synthetic-audio unit tests
├── data/raw|processed/    # your recordings (git-ignored)
└── .github/workflows/     # CI
```

## License
MIT
