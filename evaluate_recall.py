#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

from microwakeword.data import FeatureHandler, fixed_length_spectrogram
from microwakeword.inference import Model

DEFAULT_CUTOFFS = "0.84,0.88,0.90,0.92,0.94,0.96,0.97,0.99"
DEFAULT_WINDOW_SIZES = "3"
DEFAULT_POSITIVE_SKIP_SLICES = 25


def parse_float_list(raw: str) -> list[float]:
    values = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Cutoff must be between 0 and 1: {value}")
        values.append(value)
    if not values:
        raise ValueError("At least one cutoff is required.")
    return sorted(set(values))


def parse_int_list(raw: str) -> list[int]:
    values = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 1:
            raise ValueError(f"Window size must be >= 1: {value}")
        values.append(value)
    if not values:
        raise ValueError("At least one window size is required.")
    return sorted(set(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate microWakeWord recall and identify failed positive samples."
    )
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cutoffs", default=DEFAULT_CUTOFFS)
    parser.add_argument("--window-sizes", default=DEFAULT_WINDOW_SIZES)
    parser.add_argument(
        "--positive-skip-slices",
        type=int,
        default=DEFAULT_POSITIVE_SKIP_SLICES,
    )
    parser.add_argument(
        "--show-failures-at",
        default="",
        help="Comma-separated cutoffs to print failures for, e.g. 0.92",
    )
    parser.add_argument(
        "--failure-limit",
        type=int,
        default=100,
        help="Maximum printed failures per cutoff; 0 means unlimited.",
    )
    parser.add_argument(
        "--failures-csv",
        default="",
        help="Optional path to write all failed tracks as CSV.",
    )
    return parser.parse_args()


def moving_average(values: Sequence[float], window_size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.size == 0:
        return array
    if window_size <= 1:
        return array
    if array.size < window_size:
        return np.asarray([float(array.mean())], dtype=np.float32)
    cumsum = np.cumsum(np.insert(array, 0, 0.0))
    averaged = (cumsum[window_size:] - cumsum[:-window_size]) / float(window_size)
    return averaged.astype(np.float32)


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle.read(), Loader=yaml.Loader)


def deterministic_source_split(source_dir: Path, mode: str) -> list[Path]:
    files = sorted(source_dir.glob("*.wav"))
    if not files:
        return []

    shuffled = files[:]
    random.Random(10).shuffle(shuffled)

    n = len(shuffled)
    n_val = max(1, int(0.10 * n))
    n_test = max(1, int(0.10 * n))
    n_train = max(0, n - n_val - n_test)

    if mode == "validation":
        return shuffled[n_train:n_train + n_val]
    if mode == "testing":
        return shuffled[n_train + n_val:]
    if mode == "training":
        return shuffled[:n_train]
    return []


def infer_source_wav_dir(features_dir: Path) -> Path | None:
    name = features_dir.name

    if name == "wake_word_samples_augmented":
        return features_dir.parent / "wake_word_samples"

    if name == "personal_augmented_features":
        return features_dir.parent.parent / "personal_samples"

    if name == "generated_augmented_features":
        return features_dir.parent / "generated_samples"

    if name == "personal_features":
        return features_dir.parent / "personal_samples"

    return None


def reconstruct_mmap_paths(features_dir: Path) -> list[str]:
    paths = []
    for mode in (
        "testing",
        "training",
        "validation",
        "testing_ambient",
        "validation_ambient",
    ):
        search_dir = features_dir / mode
        paths.extend(
            str(path)
            for path in Path(os.path.abspath(search_dir)).glob("**/*_mmap/")
        )
    return paths


def load_positive_records(handler: FeatureHandler, config: dict, mode: str) -> list[dict]:
    records = []

    for provider_index, (provider, feature_cfg) in enumerate(
        zip(handler.feature_providers, config["features"])
    ):
        if not bool(getattr(provider, "label", feature_cfg.get("truth", False))):
            continue
        if provider.get_mode_size(mode) <= 0:
            continue

        features_dir = Path(feature_cfg.get("features_dir", ""))
        source_dir = infer_source_wav_dir(features_dir)
        source_files = (
            deterministic_source_split(source_dir, mode)
            if source_dir is not None and source_dir.exists()
            else []
        )

        if not hasattr(provider, "feature_sets") or not hasattr(provider, "loaded_features"):
            for generic_index, spectrogram in enumerate(
                provider.get_feature_generator(
                    mode, config["spectrogram_length"], "none"
                )
            ):
                records.append({
                    "track": np.asarray(spectrogram),
                    "provider_index": provider_index,
                    "features_dir": str(features_dir),
                    "mmap_path": "",
                    "subindex": generic_index,
                    "slide_index": "",
                    "source_file": "",
                    "feature_ref": f"provider={provider_index}:track={generic_index}",
                })
            continue

        mmap_paths = reconstruct_mmap_paths(features_dir)
        mode_features = provider.feature_sets[mode]

        features_per_source = None
        if source_files and len(mode_features) % len(source_files) == 0:
            candidate = len(mode_features) // len(source_files)
            if candidate >= 1:
                features_per_source = candidate

        for feature in mode_features:
            loaded_feature_index = int(feature["loaded_feature_index"])
            subindex = int(feature["subindex"])

            spectrogram = provider.loaded_features[loaded_feature_index][subindex]
            if np.issubdtype(spectrogram.dtype, np.uint16):
                spectrogram = spectrogram.astype(np.float32) * 0.0390625

            mmap_path = (
                mmap_paths[loaded_feature_index]
                if loaded_feature_index < len(mmap_paths)
                else f"<loaded_feature_index={loaded_feature_index}>"
            )

            source_file = ""
            slide_index: int | str = ""

            if features_per_source and source_files:
                source_index = subindex // features_per_source
                slide_index = subindex % features_per_source
                if source_index < len(source_files):
                    source_file = str(source_files[source_index])

            for right_cutoff in getattr(provider, "fixed_right_cutoffs", [0]):
                fixed_spectrogram = fixed_length_spectrogram(
                    spectrogram,
                    config["spectrogram_length"],
                    "none",
                    right_cutoff,
                )

                feature_ref = f"{mmap_path}#subindex={subindex}"
                if slide_index != "":
                    feature_ref += f":slide={slide_index}"

                records.append({
                    "track": np.asarray(fixed_spectrogram),
                    "provider_index": provider_index,
                    "features_dir": str(features_dir),
                    "mmap_path": mmap_path,
                    "subindex": subindex,
                    "slide_index": slide_index,
                    "source_file": source_file,
                    "feature_ref": feature_ref,
                })

    return records


def choose_positive_mode(handler: FeatureHandler, config: dict) -> tuple[str, list[dict]]:
    for mode in ("validation", "testing"):
        records = load_positive_records(handler, config, mode)
        if records:
            return mode, records
    raise RuntimeError("No positive validation/testing data was found.")


def predict_records(model: Model, records: list[dict]) -> list[np.ndarray]:
    predictions = []
    total = len(records)
    print(f"→ Running streaming inference on {total} positive track(s)")

    for index, record in enumerate(records, start=1):
        values = np.asarray(
            model.predict_spectrogram(record["track"]),
            dtype=np.float32,
        )
        predictions.append(values)
        if index == total or index % 25 == 0:
            print(f"   positive: {index}/{total}")

    return predictions


def source_label(record: dict) -> str:
    return str(record.get("source_file") or record.get("feature_ref") or "<unknown>")



def build_source_stats(records: list[dict], maxima: np.ndarray, cutoff: float) -> dict:
    """
    Group validation features/slides back to their original source WAV.

    Only records with a reconstructed source_file are included. Each source
    can have multiple validation slides/features.
    """
    total_by_source: dict[str, int] = defaultdict(int)
    failed_by_source: dict[str, int] = defaultdict(int)
    scores_by_source: dict[str, list[float]] = defaultdict(list)

    for index, record in enumerate(records):
        source = str(record.get("source_file") or "")
        if not source:
            continue

        score = float(maxima[index])
        total_by_source[source] += 1
        scores_by_source[source].append(score)

        if score <= cutoff:
            failed_by_source[source] += 1

    mapped_sources = len(total_by_source)
    any_failed_sources = sum(
        1
        for source, total in total_by_source.items()
        if failed_by_source.get(source, 0) > 0
    )
    all_failed_sources = sum(
        1
        for source, total in total_by_source.items()
        if total > 0 and failed_by_source.get(source, 0) == total
    )
    detected_at_least_once = mapped_sources - all_failed_sources

    distribution = Counter(
        (
            failed_by_source.get(source, 0),
            total,
        )
        for source, total in total_by_source.items()
    )

    fully_failed = []
    for source, total in total_by_source.items():
        failed = failed_by_source.get(source, 0)
        if total > 0 and failed == total:
            source_scores = scores_by_source[source]
            fully_failed.append(
                {
                    "source_file": source,
                    "failed": failed,
                    "total": total,
                    "best_score": max(source_scores) if source_scores else 0.0,
                    "worst_score": min(source_scores) if source_scores else 0.0,
                    "mean_score": (
                        float(np.mean(source_scores))
                        if source_scores
                        else 0.0
                    ),
                }
            )

    # Most severe failures first: even the source's best slide scored poorly.
    fully_failed.sort(
        key=lambda item: (
            item["best_score"],
            item["mean_score"],
            item["source_file"],
        )
    )

    return {
        "mapped_sources": mapped_sources,
        "any_failed_sources": any_failed_sources,
        "all_failed_sources": all_failed_sources,
        "detected_at_least_once": detected_at_least_once,
        "distribution": distribution,
        "failed_by_source": failed_by_source,
        "total_by_source": total_by_source,
        "fully_failed": fully_failed,
    }


def print_source_stats(stats: dict) -> None:
    mapped = int(stats["mapped_sources"])
    any_failed = int(stats["any_failed_sources"])
    all_failed = int(stats["all_failed_sources"])
    detected_once = int(stats["detected_at_least_once"])

    def pct(value: int) -> float:
        return (100.0 * value / mapped) if mapped else 0.0

    print(
        f"      source WAVs={mapped}; "
        f"any_failed={any_failed} ({pct(any_failed):.2f}%); "
        f"all_failed={all_failed} ({pct(all_failed):.2f}%); "
        f"detected_at_least_once={detected_once}/{mapped} "
        f"({pct(detected_once):.2f}%)"
    )

    # Print each failure count / total-slide-count bucket. This remains correct
    # even if a future dataset has something other than 10 slides per source.
    print("      source failure distribution:")
    distribution: Counter = stats["distribution"]
    for (failed, total), count in sorted(
        distribution.items(),
        key=lambda item: (item[0][1], item[0][0]),
    ):
        print(
            f"        {failed:2d}/{total:<2d} slides failed: "
            f"{count:5d} source WAV(s)"
        )

def main() -> int:
    args = parse_args()

    config_path = Path(args.training_config)
    model_path = Path(args.model)

    if not config_path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Streaming TFLite model not found: {model_path}")
    if args.positive_skip_slices < 0:
        raise ValueError("--positive-skip-slices must be >= 0")
    if args.failure_limit < 0:
        raise ValueError("--failure-limit must be >= 0")

    cutoffs = parse_float_list(args.cutoffs)
    window_sizes = parse_int_list(args.window_sizes)
    show_failures_at = (
        parse_float_list(args.show_failures_at)
        if args.show_failures_at.strip()
        else []
    )

    print("===== microWakeWord Recall Evaluation =====")
    print(f"→ Model: {model_path}")
    print(f"→ Training config: {config_path}")
    print("→ Cutoffs: " + ", ".join(f"{v:.2f}" for v in cutoffs))
    print("→ Window sizes: " + ", ".join(str(v) for v in window_sizes))
    print(f"→ Positive skip slices: {args.positive_skip_slices}")

    config = load_config(config_path)
    config["flags"] = config.get("flags", {})

    handler = FeatureHandler(config)
    positive_mode, records = choose_positive_mode(handler, config)

    mapped_count = sum(bool(r.get("source_file")) for r in records)
    print(f"→ Using {positive_mode} positives: {len(records)} track(s)")
    print(f"→ Source WAV mapping available for {mapped_count}/{len(records)} track(s)")

    model = Model(str(model_path), stride=config["stride"])
    positive_predictions = predict_records(model, records)

    csv_rows = []

    print()
    print("===== Recall Results =====")

    for window_size in window_sizes:
        positive_maxima = []

        for track in positive_predictions:
            search = (
                track[args.positive_skip_slices:]
                if track.size > args.positive_skip_slices
                else track
            )

            averaged = moving_average(search, window_size)
            if averaged.size == 0:
                averaged = moving_average(track, window_size)

            positive_maxima.append(
                float(np.max(averaged)) if averaged.size else 0.0
            )

        maxima = np.asarray(positive_maxima, dtype=np.float32)

        print()
        print(f"Window = {window_size}")

        for cutoff in cutoffs:
            passed_mask = maxima > cutoff
            detected = int(np.count_nonzero(passed_mask))
            total = int(maxima.size)
            missed = total - detected
            recall = detected / total if total else 0.0
            failed_indices = np.flatnonzero(~passed_mask)

            source_stats = build_source_stats(
                records,
                maxima,
                cutoff,
            )

            unique_failed_sources = {
                source_label(records[int(index)])
                for index in failed_indices
            }

            print(
                f"  cutoff={cutoff:.2f}  "
                f"recall={recall:.2%}  "
                f"detected={detected}/{total}  "
                f"missed={missed}  "
                f"unique_sources={len(unique_failed_sources)}"
            )
            print_source_stats(source_stats)

            failed_by_source = source_stats["failed_by_source"]
            total_by_source = source_stats["total_by_source"]

            for index in failed_indices:
                record = records[int(index)]
                source = str(record.get("source_file") or "")
                source_failed = (
                    int(failed_by_source.get(source, 0))
                    if source
                    else ""
                )
                source_total = (
                    int(total_by_source.get(source, 0))
                    if source
                    else ""
                )
                source_all_failed = (
                    "yes"
                    if (
                        source
                        and source_total
                        and source_failed == source_total
                    )
                    else "no"
                )

                csv_rows.append({
                    "window_size": window_size,
                    "cutoff": f"{cutoff:.4f}",
                    "max_rolling_score": f"{float(maxima[index]):.8f}",
                    "source_file": record.get("source_file", ""),
                    "slide_index": record.get("slide_index", ""),
                    "source_failed_slides": source_failed,
                    "source_total_slides": source_total,
                    "source_all_failed": source_all_failed,
                    "features_dir": record.get("features_dir", ""),
                    "mmap_path": record.get("mmap_path", ""),
                    "subindex": record.get("subindex", ""),
                    "feature_ref": record.get("feature_ref", ""),
                })

            if any(
                abs(cutoff - requested) < 1e-6
                for requested in show_failures_at
            ):
                print()
                print(
                    f"  Fully failed source WAVs at cutoff={cutoff:.2f}, "
                    f"window={window_size}:"
                )

                fully_failed = source_stats["fully_failed"]
                source_limit = (
                    len(fully_failed)
                    if args.failure_limit == 0
                    else min(args.failure_limit, len(fully_failed))
                )

                if not fully_failed:
                    print("    None — every mapped source WAV passed at least one slide.")
                else:
                    for rank, item in enumerate(
                        fully_failed[:source_limit],
                        start=1,
                    ):
                        print(
                            f"    {rank:4d}. "
                            f"best={item['best_score']:.6f}  "
                            f"mean={item['mean_score']:.6f}  "
                            f"failed={item['failed']}/{item['total']}  "
                            f"source={item['source_file']}"
                        )

                    if source_limit < len(fully_failed):
                        print(
                            f"    ... {len(fully_failed) - source_limit} "
                            f"more fully failed source WAVs not printed "
                            f"(use --failure-limit 0 for all)"
                        )

                print()
                print(
                    f"  Individual failed validation slides at "
                    f"cutoff={cutoff:.2f}, window={window_size}:"
                )

                ordered = sorted(
                    failed_indices,
                    key=lambda idx: float(maxima[idx]),
                )

                if args.failure_limit > 0:
                    ordered = ordered[:args.failure_limit]

                for rank, index in enumerate(ordered, start=1):
                    record = records[int(index)]
                    slide_text = (
                        f"  slide={record['slide_index']}"
                        if record.get("slide_index") != ""
                        else ""
                    )
                    print(
                        f"    {rank:4d}. "
                        f"score={float(maxima[index]):.6f}  "
                        f"source={source_label(record)}"
                        f"{slide_text}"
                    )

                if (
                    args.failure_limit > 0
                    and len(failed_indices) > args.failure_limit
                ):
                    print(
                        f"    ... {len(failed_indices) - args.failure_limit} "
                        f"more failed slides not printed "
                        f"(use --failure-limit 0 for all)"
                    )
                print()

    if args.failures_csv:
        csv_path = Path(args.failures_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "window_size",
            "cutoff",
            "max_rolling_score",
            "source_file",
            "slide_index",
            "source_failed_slides",
            "source_total_slides",
            "source_all_failed",
            "features_dir",
            "mmap_path",
            "subindex",
            "feature_ref",
        ]

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

        print(f"📝 Wrote all failures to: {csv_path}")

    print()
    print(
        "Note: source_file is the original unaugmented WAV. "
        "The validation feature was augmented before being stored in the mmap, "
        "so listening to source_file will not exactly reproduce the evaluated audio."
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
