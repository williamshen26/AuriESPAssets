#!/usr/bin/env python3
"""Check generated "Hey Auri" samples before they're used for training.

Months of work went into a model trained on thousands of malformed positives that said "Hey Or"
(see the training summary). This lists every clip that doesn't clearly say the phrase:
- the speech is too short or too long once silence is trimmed (--min-s, --max-s);
- Whisper hears something other than "hey" + an "ori / auri / orie" word.

Writes a CSV (file, speech seconds, transcript, verdict) and prints the counts. Verdicts:
ok, short, long, hey_or (the old failure: "hey or", "hey oh", "hey"), other (listen to these).

  PYTHONPATH=/fast/pylib python check_positives.py --input /fast/work_wavs/wake_word_samples \
      --out /fast/bench/results/positives_check.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME = 320  # 20 ms

# "hey" (or a close hearing of it) followed by one "ori"-like word.
OK = re.compile(r"^(hey|hay|hei|heh|hi|a|eh|hey there)?\s*(au|aw|o|oh|or|ah)\s*-?\s*"
                r"(ree|rie|ri|ry|rey|re|rhee|rhy|ari|uri)$")
OK_WORDS = {"aury", "auri", "aurie", "ori", "orie", "oree", "orey", "ory", "orri", "orrie", "awry", "aree", "ari",
            "ory", "oary", "orly"}
HEY_OR = re.compile(r"^(hey|hay|hi|a)?\s*(or|oh|o|all|ah|awe|aw|ow)?$")


def speech_seconds(samples: np.ndarray, margin_db: float = 25.0) -> float:
    frames = len(samples) // FRAME
    if frames == 0:
        return 0.0
    x = samples[: frames * FRAME].astype(np.float32).reshape(frames, FRAME)
    db = 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-6)
    loud = np.flatnonzero(db > db.max() - margin_db)
    return 0.0 if len(loud) == 0 else (loud[-1] - loud[0] + 1) * FRAME / SAMPLE_RATE


def read_16k(path: Path) -> np.ndarray:
    """Mono int16 at 16 kHz (Piper writes 22.05 kHz; Whisper and the frame sizes here expect 16 kHz)."""
    import librosa

    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)


def normalize(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def verdict(text: str, seconds: float, min_s: float, max_s: float) -> str:
    if seconds < min_s:
        return "short"
    if seconds > max_s:
        return "long"
    words = text.split()
    if words and words[0] in {"hey", "hay", "hi", "a", "eh"} and len(words) == 2 and words[1] in OK_WORDS:
        return "ok"
    if len(words) == 1 and words[0].startswith(("hey", "hay")) and words[0][3:] in OK_WORDS:
        return "ok"  # "heyori" written as one word
    if OK.match(text):
        return "ok"
    if HEY_OR.match(text):
        return "hey_or"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", required=True, help="folder of wav files; repeat")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="small.en", help="Whisper model (small.en hears names better than base.en)")
    parser.add_argument("--model-dir", default="/fast/whisper_models")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-s", type=float, default=0.45)
    parser.add_argument("--max-s", type=float, default=1.9)
    parser.add_argument("--limit", type=int, default=0, help="check only the first N files (0: all)")
    parser.add_argument("--batch", type=int, default=32, help="clips decoded together on the GPU")
    args = parser.parse_args()

    from concurrent.futures import ThreadPoolExecutor

    import torch
    import whisper

    files = sorted(f for d in args.input for f in Path(d).rglob("*.wav"))
    if args.limit:
        files = files[: args.limit]
    model = whisper.load_model(args.model, device=args.device, download_root=args.model_dir)
    options = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=args.device == "cuda")
    counts: Counter[str] = Counter()
    with open(args.out, "w", newline="", encoding="utf-8") as f, ThreadPoolExecutor(8) as readers:
        out = csv.writer(f)
        out.writerow(["file", "speech_s", "transcript", "verdict"])
        for start in range(0, len(files), args.batch):
            batch = files[start:start + args.batch]
            clips = list(readers.map(read_16k, batch))  # file reads overlap (the trainer folder is a slow mount)
            mels = [whisper.log_mel_spectrogram(whisper.pad_or_trim(c.astype(np.float32) / 32768.0), model.dims.n_mels)
                    for c in clips]
            results = whisper.decode(model, torch.stack(mels).to(model.device), options)
            for path, samples, result in zip(batch, clips, results):
                seconds = speech_seconds(samples)
                text = normalize(result.text)
                v = verdict(text, seconds, args.min_s, args.max_s)
                counts[v] += 1
                out.writerow([str(path), round(seconds, 3), text, v])
            done = start + len(batch)
            if done % 1024 < args.batch or done == len(files):
                print(f"  {done}/{len(files)}  {dict(counts)}", flush=True)
    total = sum(counts.values())
    print(f"\n{total} clips: " + ", ".join(f"{k} {v} ({v / total:.1%})" for k, v in counts.most_common()))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
