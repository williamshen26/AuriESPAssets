#!/usr/bin/env python3
"""Score microWakeWord models the way the satellites run them.

False accepts: long recordings (TV, movies, conversation) are streamed through each model
with its state carried along, as on the device. A detection is the firmware's rule: the sum of
the last `window` uint8 probabilities is greater than cutoff * window (ESPHome micro_wake_word,
streaming_model.cpp). After a detection the window is cleared and detections are ignored for
--refractory-s seconds, as the satellite is busy with the request then.

Recall: each short clip (one "Hey Auri") is padded with quiet noise, the model starts from a
reset state, and the clip counts as heard if a detection happens anywhere in it.

Recall on training-style features (--positive-features, e.g. a run's testing split): each saved
spectrogram is streamed from a reset state; as in microWakeWord's own streaming test, the first
--skip-inferences outputs are skipped and the clip is heard if its best window average is above
the cutoff. Comparing models at the same recall this way needs no new recordings.

Cutoffs are uint8 values as in the firmware (230, 237, 245 for Very, Moderately and Slightly
sensitive); values up to 1.0 are read as probabilities and rounded to uint8.

Example (inside the trainer container, with AuriESPAssets mounted at /assets):
  python /assets/wakeword_bench.py \
    --model v17=/assets/models/hey_auri/hey_auri.tflite \
    --model okay_nabu=/assets/bench/models/okay_nabu.tflite \
    --negatives /fast/bench/tv --positives /fast/bench/real_hey_auri \
    --out /fast/bench/results/v17
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
SLICE_MS = 10  # one feature slice per 10 ms (feature_step_size in the model's json)
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".mp4"}

_MODELS: dict[str, "StreamingModel"] = {}


# ---------------------------------------------------------------------------------------------
# Audio and features


def load_audio(path: Path) -> np.ndarray:
    """16 kHz mono int16 samples; anything that isn't already 16 kHz wav-like goes through ffmpeg."""
    try:
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="int16", always_2d=True)
        mono = data.mean(axis=1).astype(np.int16) if data.shape[1] > 1 else data[:, 0]
        if rate == SAMPLE_RATE:
            return mono
        import soxr  # other sample rates (e.g. YODAS's 24 kHz wavs) without needing ffmpeg

        return soxr.resample(mono, rate, SAMPLE_RATE, quality="HQ")
    except Exception:
        pass
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"{path}: not 16 kHz audio soundfile can read, and ffmpeg isn't installed")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.int16)


def features_for(samples: np.ndarray) -> np.ndarray:
    """The microfrontend features the device computes (40 bins every 10 ms), as microWakeWord scales them."""
    from microwakeword.audio.audio_utils import generate_features_for_clip

    spectrogram = generate_features_for_clip(samples, step_ms=SLICE_MS)
    if np.issubdtype(spectrogram.dtype, np.uint16):
        spectrogram = spectrogram.astype(np.float32) * 0.0390625
    return spectrogram.astype(np.float32)


def quiet_noise(seconds: float, seed: int) -> np.ndarray:
    """Room-like quiet noise (about -60 dBFS) to pad recall clips, so the frontend and model settle first."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0, 33, int(seconds * SAMPLE_RATE)), -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------------------------------------
# The model, streamed like the firmware


class StreamingModel:
    def __init__(self, path: str):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # pragma: no cover - older images
            from tensorflow.lite import Interpreter
        self.interpreter = Interpreter(model_path=path, num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.slices = int(self.input["shape"][1])  # feature slices per inference (the model's stride)
        self.scale, self.zero_point = self.input["quantization"]
        if self.output["dtype"] != np.uint8:
            raise RuntimeError(f"{path}: expected a uint8 output (a quantized streaming model)")

    def probabilities(self, spectrogram: np.ndarray) -> np.ndarray:
        """uint8 probability for every inference over the spectrogram, from a reset state."""
        self.interpreter.reset_all_variables()
        if self.scale:
            info = np.iinfo(self.input["dtype"])
            quantized = np.clip(np.round(spectrogram / self.scale + self.zero_point), info.min, info.max)
            quantized = quantized.astype(self.input["dtype"])
        else:
            quantized = spectrogram.astype(self.input["dtype"])
        count = len(quantized) // self.slices
        out = np.zeros(count, dtype=np.uint8)
        set_tensor, invoke, get_tensor = self.interpreter.set_tensor, self.interpreter.invoke, self.interpreter.get_tensor
        shape, in_index, out_index = self.input["shape"], self.input["index"], self.output["index"]
        for i in range(count):
            set_tensor(in_index, quantized[i * self.slices:(i + 1) * self.slices].reshape(shape))
            invoke()
            out[i] = get_tensor(out_index)[0][0]
        return out


def detections(probs: np.ndarray, slices: int, cutoff: int, window: int, ignore_slices: int,
               refractory_slices: int) -> list[tuple[int, float, int]]:
    """Firmware detections: (inference index, window average, window max).

    As in ESPHome's streaming_model.cpp: after a reset the model must cool off; the counter only
    moves (one per 10 ms feature slice) while the latest probability is below the cutoff, so a long
    high stretch can't fire twice. After a detection the cool-off is the longer of the firmware's
    and --refractory-s, so one false wake is counted once.
    """
    found = []
    recent = np.zeros(window, dtype=np.int64)
    position = -1
    ignore = -ignore_slices  # detections allowed once this reaches 0
    threshold = cutoff * window
    for i, p in enumerate(probs):
        position = (position + 1) % window
        recent[position] = p
        if p < cutoff:
            ignore = min(ignore + slices, 0)
        if ignore < 0:
            continue
        total = int(recent.sum())
        if total > threshold:
            found.append((i, total / window, int(recent.max())))
            recent[:] = 0
            ignore = -max(ignore_slices, refractory_slices)
    return found


# ---------------------------------------------------------------------------------------------
# Workers


def _init_worker(model_paths: dict[str, str]) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    for name, path in model_paths.items():
        _MODELS[name] = StreamingModel(path)


_FEATURE_SETS: dict[str, object] = {}


def _feature_set(path: str):
    from mmap_ninja.ragged import RaggedMmap

    if path not in _FEATURE_SETS:
        _FEATURE_SETS[path] = RaggedMmap(path)
    return _FEATURE_SETS[path]


def _score_file(task: tuple[str, str, int]) -> tuple[str, str, float, dict[str, tuple[int, bytes]]]:
    kind, path, seed = task
    if kind == "positive_features":
        spectrogram = np.asarray(_feature_set(path)[seed], dtype=np.float32)
        return kind, f"{path}#{seed}", len(spectrogram) * SLICE_MS / 1000, {
            name: (m.slices, m.probabilities(spectrogram).tobytes()) for name, m in _MODELS.items()}
    samples = load_audio(Path(path))
    if kind == "positive":
        samples = np.concatenate([quiet_noise(1.5, seed), samples, quiet_noise(1.0, seed + 1)])
    seconds = len(samples) / SAMPLE_RATE
    spectrogram = features_for(samples)
    return kind, path, seconds, {name: (m.slices, m.probabilities(spectrogram).tobytes()) for name, m in _MODELS.items()}


# ---------------------------------------------------------------------------------------------
# Main


@dataclass
class Row:
    model: str
    cutoff: int
    false_accepts: int = 0
    hours: float = 0.0
    heard: int = 0
    clips: int = 0


def audio_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTENSIONS))
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"Not found: {p}")
    return files


def feature_sets(paths: list[str]) -> list[tuple[str, int]]:
    """RaggedMmap folders (microWakeWord's *_mmap feature folders) and their entry counts."""
    sets = []
    for raw in paths:
        p = Path(raw)
        if not p.is_dir():
            raise SystemExit(f"Not found: {p}")
        folders = [p] if p.name.endswith("_mmap") else sorted(d for d in p.rglob("*_mmap") if d.is_dir())
        if not folders:
            raise SystemExit(f"No *_mmap feature folders in {p}")
        sets.extend((str(d), len(_feature_set(str(d)))) for d in folders)
    return sets


def parse_cutoffs(raw: str) -> list[int]:
    values = []
    for item in raw.split(","):
        value = float(item)
        values.append(int(round(value * 255)) if value <= 1.0 else int(value))
    return sorted(set(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True,
                        help="NAME=PATH[@CUTOFFS] to a quantized streaming .tflite, with its own cutoffs if they "
                             "differ from --cutoffs (okay_nabu's firmware ones: 217,176,143); repeat")
    parser.add_argument("--negatives", action="append", default=[], help="long recordings: files or folders; repeat")
    parser.add_argument("--positives", action="append", default=[], help="one-utterance clips: files or folders; repeat")
    parser.add_argument("--positive-features", action="append", default=[],
                        help="microWakeWord feature folders of positives (a *_mmap folder or a folder holding them, "
                             "e.g. a testing split); repeat")
    parser.add_argument("--skip-inferences", type=int, default=25,
                        help="outputs skipped at the start of each --positive-features clip (microWakeWord's test: 25)")
    parser.add_argument("--cutoffs", default="230,237,245", help="uint8 cutoffs (or probabilities <= 1.0)")
    parser.add_argument("--window", type=int, default=5, help="sliding window size (the firmware uses 5)")
    parser.add_argument("--refractory-s", type=float, default=3.0, help="seconds ignored after a detection")
    parser.add_argument("--ignore-slices", type=int, default=100, help="feature slices ignored after a reset")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", required=True, help="folder for summary.json, false_accepts.csv, recall.csv")
    parser.add_argument("--save-clips", type=float, default=0.0,
                        help="save each false accept with this many seconds before it (and 1 s after) as wav")
    args = parser.parse_args()

    model_paths, model_cutoffs = {}, {}
    default_cutoffs = parse_cutoffs(args.cutoffs)
    for item in args.model:
        name, _, rest = item.partition("=")
        path, _, own = rest.partition("@")
        if not path:
            raise SystemExit(f"--model needs NAME=PATH[@CUTOFFS], got {item!r}")
        model_paths[name] = path
        model_cutoffs[name] = parse_cutoffs(own) if own else default_cutoffs
    negatives, positives = audio_files(args.negatives), audio_files(args.positives)
    positive_sets = feature_sets(args.positive_features)
    if not negatives and not positives and not positive_sets:
        raise SystemExit("Give --negatives and/or --positives / --positive-features")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = {(m, c): Row(m, c) for m in model_paths for c in model_cutoffs[m]}
    fa_rows, recall_rows = [], []
    tasks = [("negative", str(p), 0) for p in negatives] + [("positive", str(p), i) for i, p in enumerate(positives)]
    tasks += [("positive_features", folder, i) for folder, count in positive_sets for i in range(count)]
    print(f"Scoring {len(negatives)} recordings and {len(tasks) - len(negatives)} clips with "
          f"{', '.join(f'{m} {model_cutoffs[m]}' for m in model_paths)} (window {args.window}, {args.workers} workers)",
          flush=True)
    done = 0
    with futures.ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(model_paths,)) as pool:
        for kind, path, seconds, results in pool.map(_score_file, tasks, chunksize=1 if kind_heavy(tasks) else 8):
            done += 1
            for name, (slices, blob) in results.items():
                probs = np.frombuffer(blob, dtype=np.uint8)
                per_inference_s = slices * SLICE_MS / 1000
                if kind == "positive_features":
                    sums = np.convolve(probs[args.skip_inferences:].astype(np.int64),
                                       np.ones(args.window, dtype=np.int64), "valid")
                    best_sum = int(sums.max()) if len(sums) else 0
                    for cutoff in model_cutoffs[name]:
                        rows[(name, cutoff)].clips += 1
                        rows[(name, cutoff)].heard += best_sum > cutoff * args.window
                    recall_rows.append([name, path, round(best_sum / args.window, 1)])
                    continue
                for cutoff in model_cutoffs[name]:
                    row = rows[(name, cutoff)]
                    found = detections(probs, slices, cutoff, args.window, args.ignore_slices,
                                       int(args.refractory_s * 1000 / SLICE_MS))
                    if kind == "negative":
                        row.hours += seconds / 3600
                        row.false_accepts += len(found)
                        for index, average, peak in found:
                            fa_rows.append([name, cutoff, path, round((index + 1) * per_inference_s, 2), average, peak])
                    else:
                        row.clips += 1
                        row.heard += bool(found)
                if kind == "positive":
                    # The best window average in the clip, for the misses list.
                    sums = np.convolve(probs.astype(np.int64), np.ones(args.window, dtype=np.int64), "valid")
                    best = float(sums.max() / args.window) if len(sums) else 0.0
                    recall_rows.append([name, path, round(best, 1)])
            if done % (25 if kind == "negative" else 1000) == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} files", flush=True)

    summary = []
    print(f"\n{'model':<16}{'cutoff':>7}{'false accepts':>15}{'hours':>8}{'per hour':>10}{'recall':>16}")
    for (name, cutoff), row in rows.items():
        per_hour = row.false_accepts / row.hours if row.hours else None
        recall = row.heard / row.clips if row.clips else None
        summary.append({"model": name, "cutoff": cutoff, "probability": round(cutoff / 255, 3),
                        "false_accepts": row.false_accepts, "hours": round(row.hours, 2),
                        "false_accepts_per_hour": None if per_hour is None else round(per_hour, 3),
                        "heard": row.heard, "clips": row.clips,
                        "recall": None if recall is None else round(recall, 4)})
        print(f"{name:<16}{cutoff:>7}{row.false_accepts:>15}{row.hours:>8.2f}"
              f"{'' if per_hour is None else f'{per_hour:.3f}':>10}"
              f"{'' if recall is None else f'{recall:.1%} ({row.heard}/{row.clips})':>16}")

    settings = {"window": args.window, "refractory_s": args.refractory_s, "ignore_slices": args.ignore_slices,
                "models": model_paths, "cutoffs": model_cutoffs, "negatives": args.negatives,
                "positives": args.positives, "positive_features": args.positive_features,
                "skip_inferences": args.skip_inferences}
    (out / "summary.json").write_text(json.dumps({"settings": settings, "results": summary}, indent=1), encoding="utf-8")
    with open(out / "false_accepts.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["model", "cutoff", "file", "time_s", "window_average", "window_max"], *fa_rows])
    with open(out / "recall.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["model", "file", "best_window_average"], *recall_rows])

    if args.save_clips and fa_rows:
        import soundfile as sf

        clip_dir = out / "false_accept_clips"
        clip_dir.mkdir(exist_ok=True)
        cache: dict[str, np.ndarray] = {}
        for name, cutoff, path, time_s, average, _peak in fa_rows:
            if cutoff != max(model_cutoffs[name]):
                continue  # only the strictest cutoff's false accepts, the ones that matter most
            samples = cache.setdefault(path, load_audio(Path(path)))
            start = max(0, int((time_s - args.save_clips) * SAMPLE_RATE))
            end = min(len(samples), int((time_s + 1.0) * SAMPLE_RATE))
            target = clip_dir / f"{name}_{cutoff}_{Path(path).stem}_{time_s:.2f}s_avg{average:.0f}.wav"
            sf.write(str(target), samples[start:end], SAMPLE_RATE)
    print(f"\nWrote {out / 'summary.json'}", flush=True)
    return 0


def kind_heavy(tasks: list[tuple[str, str, int]]) -> bool:
    """Long recordings go one at a time per worker; many short clips go in batches."""
    return any(kind == "negative" for kind, _, _ in tasks)


if __name__ == "__main__":
    sys.exit(main())
