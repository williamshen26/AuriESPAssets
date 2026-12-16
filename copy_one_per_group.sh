#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEDUP="$ROOT/deduplicated"

count=0

for group in "$DEDUP"/[0-9][0-9][0-9][0-9]; do
    [[ -d "$group" ]] || continue

    # Get the first WAV alphabetically from this group
    first=""

    while IFS= read -r -d '' file; do
        first="$file"
        break
    done < <(
        find "$group" \
            -maxdepth 1 \
            -type f \
            -iname '*.wav' \
            -print0 |
        sort -z
    )

    if [[ -z "$first" ]]; then
        echo "WARNING: No WAV in $(basename "$group")"
        continue
    fi

    filename="$(basename "$first")"
    target="$ROOT/$filename"

    # Prevent overwrite
    if [[ -e "$target" ]]; then
        group_name="$(basename "$group")"
        target="$ROOT/${group_name}_${filename}"
    fi

    cp "$first" "$target"

    echo "$(basename "$group") -> $(basename "$target")"
    ((++count))
done

echo
echo "Copied $count representative WAV files to:"
echo "$ROOT"