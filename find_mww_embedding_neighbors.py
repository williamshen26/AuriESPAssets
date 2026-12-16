#!/usr/bin/env python3
"""
Find positive WAVs whose penultimate-layer representation is closest to a
known microWakeWord false trigger.

Example:
  python find_mww_embedding_neighbors.py \
    --training-config /data/work/trained_models/wakeword/training_config.yaml \
    --query /data/probes/i_warn.wav \
    --positive-dir /data/work/wake_word_samples \
    --top 30 \
    --copy-top /data/i_warn_neighbors
"""

import argparse
import csv
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
import yaml
from scipy.signal import resample_poly

from microwakeword.audio.audio_utils import generate_features_for_clip
import microwakeword.inception as inception
import microwakeword.mixednet as mixednet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--training-config", required=True, type=Path)
    p.add_argument("--query", required=True, type=Path)
    p.add_argument("--positive-dir", required=True, action="append", type=Path)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--copy-top", type=Path, default=None)
    p.add_argument("--csv", type=Path, default=Path("embedding_neighbors.csv"))
    p.add_argument("--scan-hop", type=int, default=1)
    p.add_argument("--step-ms", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def load_pcm16(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    audio = audio.mean(axis=1)

    if sr != 16000:
        from math import gcd
        g = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)

    audio = np.clip(audio, -1.0, 1.0)
    return np.round(audio * 32767.0).astype(np.int16)


def make_features(path: Path, step_ms: int) -> np.ndarray:
    pcm16 = load_pcm16(path)
    spec = generate_features_for_clip(pcm16, step_ms=step_ms)

    if np.issubdtype(spec.dtype, np.uint16):
        spec = spec.astype(np.float32) * 0.0390625
    else:
        spec = spec.astype(np.float32)

    if spec.ndim != 2 or spec.shape[1] != 40:
        raise ValueError(f"{path}: expected [time,40], got {spec.shape}")

    return spec


def rebuild_model(config_path: Path, weights_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    flags_dict = config.get("flags")
    if not flags_dict:
        raise RuntimeError("training_config.yaml has no 'flags' section")

    flags = Namespace(**flags_dict)
    model_name = getattr(flags, "model_name", None)

    if model_name == "mixednet":
        model_module = mixednet
    elif model_name == "inception":
        model_module = inception
    else:
        raise RuntimeError(f"Unsupported model_name: {model_name!r}")

    shape = tuple(int(x) for x in config["training_input_shape"])

    model = model_module.model(flags, shape=shape, batch_size=None)

    if weights_path is None:
        weights_path = Path(config["train_dir"]) / "best_weights.weights.h5"

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model.load_weights(str(weights_path))

    final_layer = model.layers[-1]
    if not isinstance(final_layer, tf.keras.layers.Dense):
        raise RuntimeError(
            f"Expected final Dense layer, got {type(final_layer).__name__}"
        )

    embedding_model = tf.keras.Model(
        inputs=model.input,
        outputs=[final_layer.input, model.output],
    )

    return config, model, embedding_model, weights_path


def windows_from_spec(spec, n_frames, hop):
    if len(spec) < n_frames:
        pad = n_frames - len(spec)
        spec = np.pad(spec, ((pad, 0), (0, 0)), mode="constant")

    starts = list(range(0, len(spec) - n_frames + 1, hop))
    last = len(spec) - n_frames

    if not starts or starts[-1] != last:
        starts.append(last)

    windows = np.stack([spec[s:s+n_frames] for s in starts], axis=0)
    return windows, starts


def best_embedding_for_wav(path, embedding_model, n_frames, step_ms, scan_hop):
    spec = make_features(path, step_ms)
    windows, starts = windows_from_spec(spec, n_frames, scan_hop)

    embeddings, probs = embedding_model(windows, training=False)
    embeddings = np.asarray(embeddings)
    probs = np.asarray(probs).reshape(-1)
    embeddings = embeddings.reshape((embeddings.shape[0], -1))

    best_idx = int(np.argmax(probs))
    emb = embeddings[best_idx].astype(np.float32)
    prob = float(probs[best_idx])

    norm = float(np.linalg.norm(emb))
    if norm > 0:
        emb /= norm

    start_frame = starts[best_idx]
    end_frame = start_frame + n_frames

    return {
        "embedding": emb,
        "prob": prob,
        "start_sec": start_frame * step_ms / 1000.0,
        "end_sec": end_frame * step_ms / 1000.0,
    }


def main():
    args = parse_args()

    config, model, embedding_model, weights_path = rebuild_model(
        args.training_config, args.weights
    )

    n_frames = int(model.input_shape[1])
    step_ms = (
        args.step_ms
        if args.step_ms is not None
        else int(config.get("window_step_ms", 10))
    )

    print(f"Model:         {config['flags'].get('model_name', '?')}")
    print(f"Weights:       {weights_path}")
    print(f"Input frames:  {n_frames}")
    print(f"Feature step:  {step_ms} ms")
    print()

    query = best_embedding_for_wav(
        args.query, embedding_model, n_frames, step_ms, args.scan_hop
    )

    print(f"Query: {args.query}")
    print(
        f"Query best Keras probability: {query['prob']:.6f} "
        f"at {query['start_sec']:.3f}-{query['end_sec']:.3f}s"
    )
    print("Note: float non-streaming Keras can differ slightly from quantized streaming TFLite.")
    print()

    positives = []
    seen = set()

    for root in args.positive_dir:
        if not root.exists():
            print(f"WARNING: missing positive dir: {root}", file=sys.stderr)
            continue

        for p in sorted(root.rglob("*.wav")):
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                positives.append(p)

    if args.limit is not None:
        positives = positives[:args.limit]

    if not positives:
        raise RuntimeError("No positive WAVs found")

    print(f"Scanning {len(positives)} positive WAVs...")

    q = query["embedding"]
    results = []

    for idx, wav in enumerate(positives, 1):
        try:
            r = best_embedding_for_wav(
                wav, embedding_model, n_frames, step_ms, args.scan_hop
            )
            sim = float(np.dot(q, r["embedding"]))

            results.append({
                "file": str(wav),
                "cosine_similarity": sim,
                "positive_probability": r["prob"],
                "best_start_sec": r["start_sec"],
                "best_end_sec": r["end_sec"],
            })
        except Exception as e:
            print(f"\nWARNING: failed {wav}: {e}", file=sys.stderr)

        if idx % 100 == 0 or idx == len(positives):
            print(f"\rProcessed {idx}/{len(positives)}", end="", flush=True)

    print()
    results.sort(key=lambda x: x["cosine_similarity"], reverse=True)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "file",
                "cosine_similarity",
                "positive_probability",
                "best_start_sec",
                "best_end_sec",
            ],
        )
        writer.writeheader()

        for rank, r in enumerate(results, 1):
            writer.writerow({
                "rank": rank,
                "file": r["file"],
                "cosine_similarity": f"{r['cosine_similarity']:.6f}",
                "positive_probability": f"{r['positive_probability']:.6f}",
                "best_start_sec": f"{r['best_start_sec']:.3f}",
                "best_end_sec": f"{r['best_end_sec']:.3f}",
            })

    top_n = min(args.top, len(results))

    print(f"\nTop {top_n} nearest positive WAVs:")
    print("-" * 100)

    for rank, r in enumerate(results[:top_n], 1):
        print(
            f"{rank:3d}. sim={r['cosine_similarity']:.5f} "
            f"p={r['positive_probability']:.5f} "
            f"{r['file']}"
        )

    if args.copy_top is not None:
        args.copy_top.mkdir(parents=True, exist_ok=True)

        for rank, r in enumerate(results[:top_n], 1):
            src = Path(r["file"])
            dst = args.copy_top / f"{rank:03d}_{src.name}"
            if dst.exists():
                dst = args.copy_top / f"{rank:03d}_{src.parent.name}_{src.name}"
            shutil.copy2(src, dst)

        print(f"\nCopied top {top_n} WAVs to: {args.copy_top}")

    print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
