#!/usr/bin/env python3
"""
Conservative automatic grouping of near-duplicate WAV hard negatives.

Why this version exists:
- The previous version used pairwise Union-Find clustering.
- With speech, MFCC cosine similarities can be high even for unrelated clips.
- Single-linkage/Union-Find can "chain" A~B, B~C, C~D ... until everything
  collapses into one giant group.

This version avoids that by:
1. Using Whisper transcript similarity as the PRIMARY signal.
2. Never grouping by acoustic similarity alone by default.
3. Comparing a candidate against the cluster REPRESENTATIVE, not just any
   member, so similarity cannot chain across the whole dataset.

Input:
    some_folder/*.wav

Output:
    some_folder/deduplicated/
        0001/
        0002/
        ...
        clusters.csv

Every input WAV is MOVED into exactly one numbered group.
"""

import argparse
import csv
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
import librosa
from rapidfuzz import fuzz
from faster_whisper import WhisperModel


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    chars = []
    prev_space = False

    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("L") or cat.startswith("N"):
            chars.append(ch)
            prev_space = False
        else:
            if not prev_space:
                chars.append(" ")
                prev_space = True

    return " ".join("".join(chars).split())


def transcribe(model, wav: Path, language):
    segments, info = model.transcribe(
        str(wav),
        language=language,
        beam_size=3,
        vad_filter=False,
        condition_on_previous_text=False,
    )

    text = " ".join(seg.text.strip() for seg in segments).strip()

    return (
        text,
        normalize_text(text),
        getattr(info, "language", "") or "",
    )


def acoustic_vector(wav: Path) -> np.ndarray:
    """
    Secondary acoustic representation.
    Used only to confirm a reasonably similar transcript.
    """
    y, sr = librosa.load(str(wav), sr=16000, mono=True)

    if len(y) == 0:
        return np.zeros(80, dtype=np.float32)

    trimmed, _ = librosa.effects.trim(y, top_db=40)
    if len(trimmed) >= int(0.20 * sr):
        y = trimmed

    if len(y) < int(0.10 * sr):
        y = np.pad(y, (0, int(0.10 * sr) - len(y)))

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=20,
        n_fft=400,
        hop_length=160,
    )

    if mfcc.shape[1] >= 9:
        delta = librosa.feature.delta(mfcc)
    else:
        delta = np.zeros_like(mfcc)

    vec = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.std(delta, axis=1),
    ]).astype(np.float32)

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm

    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if not np.any(a) or not np.any(b):
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def transcript_scores(a: str, b: str):
    if not a or not b:
        return 0.0, 0.0, 0.0

    ratio = float(fuzz.ratio(a, b))
    token = float(fuzz.token_set_ratio(a, b))
    partial = float(fuzz.partial_ratio(a, b))

    return ratio, token, partial


def same_group(a, b, args):
    """
    Conservative duplicate decision.

    Strong rule:
      full transcript similarity is very high.

    Secondary rule:
      transcript is already fairly similar AND acoustics are very similar.

    Acoustic similarity by itself is intentionally NOT enough.
    """
    ta = a["norm_text"]
    tb = b["norm_text"]

    if not ta or not tb:
        return False, 0.0, 0.0, 0.0, 0.0

    ratio, token, partial = transcript_scores(ta, tb)
    audio = cosine_similarity(a["audio_vec"], b["audio_vec"])

    min_chars = min(len(ta), len(tb))
    min_words = min(len(ta.split()), len(tb.split()))

    # Very short Whisper outputs are dangerous ("yes", "okay", etc.).
    if min_chars < 6 or min_words < 2:
        return False, ratio, token, partial, audio

    # Strong transcript match.
    if ratio >= args.text_threshold:
        return True, ratio, token, partial, audio

    # One clip may include a little extra context around the same phrase.
    # Require both a strong partial match and strong acoustic confirmation.
    if (
        partial >= args.partial_threshold
        and ratio >= args.combo_text_threshold
        and audio >= args.combo_audio_threshold
    ):
        return True, ratio, token, partial, audio

    return False, ratio, token, partial, audio


def parse_args():
    p = argparse.ArgumentParser(
        description="Conservatively group repeated/near-duplicate WAV phrases."
    )

    p.add_argument("folder", type=Path)
    p.add_argument("--model", default="small")
    p.add_argument("--language", default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--compute-type", default=None)

    # Conservative defaults.
    p.add_argument("--text-threshold", type=float, default=94.0)
    p.add_argument("--partial-threshold", type=float, default=95.0)
    p.add_argument("--combo-text-threshold", type=float, default=82.0)
    p.add_argument("--combo-audio-threshold", type=float, default=0.985)

    return p.parse_args()


def main():
    args = parse_args()
    folder = args.folder.resolve()

    if not folder.is_dir():
        print(f"ERROR: folder does not exist: {folder}", file=sys.stderr)
        return 2

    out_root = folder / "deduplicated"

    if out_root.exists():
        print(
            f"ERROR: {out_root} already exists.\n"
            "Move/delete the old deduplicated folder before running this version.",
            file=sys.stderr,
        )
        return 2

    wavs = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    )

    if not wavs:
        print(f"No top-level WAV files found in: {folder}")
        return 0

    compute_type = args.compute_type
    if compute_type is None:
        compute_type = "float16" if args.device == "cuda" else "int8"

    print(f"Found {len(wavs)} WAV files")
    print(
        f"Whisper model={args.model}, device={args.device}, "
        f"compute_type={compute_type}"
    )

    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=compute_type,
    )

    records = []

    print("\nStep 1/3: transcribing + extracting acoustic features...")
    for idx, wav in enumerate(wavs, 1):
        raw, norm, lang = transcribe(model, wav, args.language)
        vec = acoustic_vector(wav)

        rec = {
            "path": wav,
            "raw_text": raw,
            "norm_text": norm,
            "language": lang,
            "audio_vec": vec,
        }
        records.append(rec)

        print(f"[{idx:4d}/{len(wavs)}] {wav.name}")
        print(f"              {raw!r}")

    # Process more informative / longer transcripts first.
    # They make better cluster representatives.
    order = sorted(
        range(len(records)),
        key=lambda i: (
            -len(records[i]["norm_text"].split()),
            -len(records[i]["norm_text"]),
            records[i]["path"].name,
        ),
    )

    print("\nStep 2/3: conservative representative-based clustering...")

    clusters = []
    assignments = {}
    diagnostics = {}

    for pos, rec_idx in enumerate(order, 1):
        rec = records[rec_idx]

        best_cluster = None
        best_key = None
        best_diag = None

        for cluster_idx, cluster in enumerate(clusters):
            rep_idx = cluster["representative"]
            rep = records[rep_idx]

            match, ratio, token, partial, audio = same_group(rec, rep, args)

            if not match:
                continue

            # Prefer the strongest full-transcript match, then partial, then audio.
            key = (ratio, partial, audio)

            if best_key is None or key > best_key:
                best_key = key
                best_cluster = cluster_idx
                best_diag = (ratio, token, partial, audio, rep_idx)

        if best_cluster is None:
            clusters.append({
                "representative": rec_idx,
                "members": [rec_idx],
            })
            cluster_idx = len(clusters) - 1
            assignments[rec_idx] = cluster_idx
            diagnostics[rec_idx] = (100.0, 100.0, 100.0, 1.0, rec_idx)
        else:
            clusters[best_cluster]["members"].append(rec_idx)
            assignments[rec_idx] = best_cluster
            diagnostics[rec_idx] = best_diag

        if pos % 25 == 0 or pos == len(order):
            print(
                f"\rProcessed {pos}/{len(order)} files; "
                f"current groups={len(clusters)}",
                end="",
                flush=True,
            )

    print()

    # Stable numbering based on representative filename.
    cluster_order = sorted(
        range(len(clusters)),
        key=lambda ci: records[clusters[ci]["representative"]]["path"].name,
    )

    remap = {
        old_ci: new_num
        for new_num, old_ci in enumerate(cluster_order, start=1)
    }

    sizes = sorted(
        (len(clusters[ci]["members"]) for ci in cluster_order),
        reverse=True,
    )

    print(f"\nDetected {len(clusters)} groups from {len(records)} WAV files")
    print(f"Largest group sizes: {sizes[:20]}")

    print("\nStep 3/3: moving WAVs into numbered folders...")
    out_root.mkdir(parents=True, exist_ok=False)

    rows = []

    for old_ci in cluster_order:
        group_num = remap[old_ci]
        group_name = f"{group_num:04d}"
        group_dir = out_root / group_name
        group_dir.mkdir()

        cluster = clusters[old_ci]
        rep_idx = cluster["representative"]

        members = sorted(
            cluster["members"],
            key=lambda i: records[i]["path"].name,
        )

        print(f"{group_name}: {len(members)} file(s)")

        for rec_idx in members:
            rec = records[rec_idx]
            src = rec["path"]
            dst = group_dir / src.name

            ratio, token, partial, audio, matched_rep_idx = diagnostics[rec_idx]

            rows.append({
                "group": group_name,
                "file": src.name,
                "is_representative": "yes" if rec_idx == rep_idx else "no",
                "representative_file": records[rep_idx]["path"].name,
                "detected_language": rec["language"],
                "transcript": rec["raw_text"],
                "text_ratio": f"{ratio:.2f}",
                "token_set_ratio": f"{token:.2f}",
                "partial_ratio": f"{partial:.2f}",
                "audio_similarity_to_rep": f"{audio:.6f}",
            })

            shutil.move(str(src), str(dst))

    csv_path = out_root / "clusters.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "file",
                "is_representative",
                "representative_file",
                "detected_language",
                "transcript",
                "text_ratio",
                "token_set_ratio",
                "partial_ratio",
                "audio_similarity_to_rep",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nDone")
    print(f"Original WAVs: {len(records)}")
    print(f"Groups:        {len(clusters)}")
    print(f"Extra copies:  {len(records) - len(clusters)}")
    print(f"Output:        {out_root}")
    print(f"Manifest:      {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
