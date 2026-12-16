#!/usr/bin/env python3
"""Split long recordings of one phrase said many times ("Hey Auri ... Hey Auri ...") into one clip each.

Finds stretches of sound well above the recording's own noise floor, merges stretches closer than
--min-gap-s, keeps those between --min-s and --max-s long, and writes each with --pad-s of audio on
both sides as 16 kHz mono wav. Prints how many clips each recording gave, so a count far from what
was said is easy to spot.

  python split_utterances.py /data/bench_reserved/real_hey_auri /fast/bench/real_hey_auri_clips
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME = 480  # 30 ms
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".mp4"}


def load(path: Path) -> np.ndarray:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE),
                          "-f", "s16le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16)


def segments(samples: np.ndarray, min_gap_s: float, min_s: float, max_s: float, margin_db: float) -> list[tuple[int, int]]:
    frames = len(samples) // FRAME
    if frames == 0:
        return []
    x = samples[: frames * FRAME].astype(np.float32).reshape(frames, FRAME)
    db = 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1.0)
    floor = np.percentile(db, 20)
    loud = db > floor + margin_db
    found, start = [], None
    for i, on in enumerate(loud):
        if on and start is None:
            start = i
        elif not on and start is not None:
            found.append([start, i])
            start = None
    if start is not None:
        found.append([start, frames])
    gap = int(min_gap_s * SAMPLE_RATE / FRAME)
    merged: list[list[int]] = []
    for s, e in found:
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    keep = []
    for s, e in merged:
        seconds = (e - s) * FRAME / SAMPLE_RATE
        if min_s <= seconds <= max_s:
            keep.append((s * FRAME, e * FRAME))
    return keep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="a recording or a folder of recordings")
    parser.add_argument("target", help="folder for the clips")
    parser.add_argument("--min-gap-s", type=float, default=0.6, help="quieter gaps shorter than this stay in one clip")
    parser.add_argument("--min-s", type=float, default=0.35)
    parser.add_argument("--max-s", type=float, default=2.5)
    parser.add_argument("--pad-s", type=float, default=0.4)
    parser.add_argument("--margin-db", type=float, default=12.0, help="how far above the noise floor counts as speech")
    args = parser.parse_args()

    import soundfile as sf

    source, target = Path(args.source), Path(args.target)
    files = sorted(f for f in source.rglob("*") if f.suffix.lower() in AUDIO_EXTENSIONS) if source.is_dir() else [source]
    target.mkdir(parents=True, exist_ok=True)
    pad = int(args.pad_s * SAMPLE_RATE)
    total = 0
    for f in files:
        samples = load(f)
        found = segments(samples, args.min_gap_s, args.min_s, args.max_s, args.margin_db)
        for n, (s, e) in enumerate(found):
            clip = samples[max(0, s - pad): min(len(samples), e + pad)]
            sf.write(str(target / f"{f.stem}_{n:03d}.wav"), clip, SAMPLE_RATE)
        total += len(found)
        print(f"{f.name}: {len(found)} clips ({len(samples) / SAMPLE_RATE / 60:.1f} min)")
    print(f"{total} clips in {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
