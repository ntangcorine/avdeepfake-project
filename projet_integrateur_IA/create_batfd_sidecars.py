#!/usr/bin/env python3
"""
create_batfd_sidecars.py

Create one .json sidecar next to each .mp4 video for BATFD.

BATFD's loader expects, for example:

    my_dataset_folder/train/vox_celeb_2/.../video.mp4
    my_dataset_folder/train/vox_celeb_2/.../video.json

This script reads:
    my_dataset_folder/train_metadata.json
    my_dataset_folder/val_metadata.json

and writes the corresponding sidecar JSON files beside the videos.

Usage:
    python create_batfd_sidecars.py --data_root my_dataset_folder
"""

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Create BATFD sidecar JSON files.")
    parser.add_argument(
        "--data_root",
        default="my_dataset_folder",
        help="Dataset root containing train_metadata.json and val_metadata.json",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Splits to process, usually: train val",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level. Use 0 for compact JSON.",
    )
    return parser.parse_args()


def write_sidecars_for_split(data_root: Path, split: str, indent: int):
    metadata_path = data_root / f"{split}_metadata.json"

    if not metadata_path.exists():
        print(f"[skip] Missing metadata file: {metadata_path}")
        return

    with metadata_path.open("r", encoding="utf-8") as f:
        entries = json.load(f)

    if not isinstance(entries, list):
        raise ValueError(f"{metadata_path} should contain a JSON list.")

    written = 0
    missing_mp4 = 0
    skipped_no_file = 0

    for entry in entries:
        rel_file = entry.get("file")

        if not rel_file:
            skipped_no_file += 1
            continue

        mp4_path = data_root / split / rel_file

        if not mp4_path.exists():
            missing_mp4 += 1
            continue

        json_path = mp4_path.with_suffix(".json")
        json_path.parent.mkdir(parents=True, exist_ok=True)

        with json_path.open("w", encoding="utf-8") as f:
            if indent and indent > 0:
                json.dump(entry, f, indent=indent, ensure_ascii=False)
            else:
                json.dump(entry, f, separators=(",", ":"), ensure_ascii=False)

        written += 1

    print(
        f"[{split}] wrote={written}, missing_mp4={missing_mp4}, "
        f"skipped_no_file={skipped_no_file}, metadata_entries={len(entries)}"
    )


def main():
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()

    print("=== Create BATFD sidecars ===")
    print(f"Data root: {data_root}")
    print(f"Splits   : {args.splits}")

    for split in args.splits:
        write_sidecars_for_split(data_root, split, args.indent)

    print("Done.")


if __name__ == "__main__":
    main()
