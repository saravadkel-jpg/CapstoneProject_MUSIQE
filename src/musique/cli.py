"""Command-line interface: python -m musique.cli input.m4a -o out.wav"""
import argparse
import sys
from pathlib import Path

from .preprocessing import PreprocessError, preprocess_file


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Preprocess a hummed recording.")
    p.add_argument("input", type=Path, help="input audio file (wav/mp3/m4a/ogg/flac)")
    p.add_argument("-o", "--output", type=Path, help="output WAV path "
                   "(default: data/processed/<name>.wav)")
    args = p.parse_args(argv)

    out = args.output or Path("data/processed") / f"{args.input.stem}.wav"
    try:
        y = preprocess_file(args.input, out)
    except (PreprocessError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Saved {out} ({len(y)} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
