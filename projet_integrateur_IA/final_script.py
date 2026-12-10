"""
build_subset_by_direct_download.py

Build a 5000-video train/val subset by sampling from the official val metadata
and directly trying to download each selected video from your Hugging Face repo.

This script avoids list_repo_files(), which can hang on very large repos.

Target:
    total = 5000 videos
    real  = 25% = 1250
    fake  = 75% = 3750

Split:
    train = 4000 videos = 1000 real + 3000 fake
    val   = 1000 videos = 250 real + 750 fake

Source repo:
    cocothenm/unzip_avdeepfake

Expected repo structure may include:
    val/vox_celeb2/...
    val/val/vox_celeb2/...
    val/lrs3/...
    val/silent_videos/...

The script:
    1. Loads original/full val metadata.
    2. Separates real/fake entries.
    3. Randomly tries direct downloads from the Hugging Face repo.
    4. Saves successful downloads into local train/ or val folder.
    5. Writes train_metadata.json and val_metadata.json containing only
       successfully downloaded files.

Usage:
    export HF_TOKEN=hf_xxx    # if repo is private

    python build_subset_by_direct_download.py \
        --data_root my_dataset_folder \
        --repo_id cocothenm/unzip_avdeepfake

"""

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import List, Optional

from huggingface_hub import hf_hub_download


def is_real(entry: dict) -> bool:
    return (
        not entry.get("fake_segments", [])
        and not entry.get("visual_fake_segments", [])
        and not entry.get("audio_fake_segments", [])
    )


def load_original_val_metadata(data_root: str) -> List[dict]:
    root = Path(data_root)

    candidates = [
        root / "val_metadata_full.json",
        root / "val_metadata_before_uploaded_val_subset.json",
        root / "val_metadata.json",
    ]

    for path in candidates:
        if path.exists():
            print(f"Loading metadata from: {path}")
            with open(path, "r") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"{path} must contain a JSON list.")
            return data

    raise FileNotFoundError(
        "Could not find original val metadata. Expected one of: "
        "val_metadata_full.json, val_metadata_before_uploaded_val_subset.json, val_metadata.json"
    )


def normalize_relpath(rel: str) -> str:
    """
    Normalize folder names from metadata to uploaded repo names.
    Extend this if you discover another naming mismatch.
    """
    rel = rel.strip()

    replacements = {
        "vox_celeb_2/": "vox_celeb2/",
        "vox_celeb_1/": "vox_celeb1/",
    }

    for old, new in replacements.items():
        if rel.startswith(old):
            return new + rel[len(old):]

    return rel


def candidate_repo_paths(rel: str) -> List[str]:
    """
    Generate possible repo paths for one metadata file.

    If metadata says:
        vox_celeb_2/id.../file.mp4

    We try:
        val/vox_celeb2/id.../file.mp4
        val/val/vox_celeb2/id.../file.mp4
        val/vox_celeb_2/id.../file.mp4
        val/val/vox_celeb_2/id.../file.mp4
    """
    raw = rel.strip()
    norm = normalize_relpath(raw)

    candidates = [
        f"val/{norm}",
        f"val/val/{norm}",
    ]

    if raw != norm:
        candidates.extend([
            f"val/{raw}",
            f"val/val/{raw}",
        ])

    # Remove duplicates while keeping order
    out = []
    seen = set()
    for c in candidates:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def safe_backup(path: Path) -> None:
    if path.exists():
        backup = path.with_name(path.stem + "_before_direct_download_subset" + path.suffix)
        if not backup.exists():
            shutil.copy2(path, backup)
            print(f"Backup written: {backup}")


def write_metadata(data_root: str, split: str, entries: List[dict]) -> None:
    path = Path(data_root) / f"{split}_metadata.json"
    safe_backup(path)

    with open(path, "w") as f:
        json.dump(entries, f, indent=2)

    print(f"Wrote {path} with {len(entries)} entries")


def download_one(
    repo_id: str,
    token: Optional[str],
    data_root: str,
    split: str,
    entry: dict,
    max_retries: int = 2,
) -> bool:
    """
    Try to download one metadata entry from several possible repo paths.
    Save locally as:
        data_root/split/<entry["file"]>
    """
    rel = entry["file"]
    target_path = Path(data_root) / split / rel

    if target_path.exists():
        return True

    target_path.parent.mkdir(parents=True, exist_ok=True)

    for repo_path in candidate_repo_paths(rel):
        for attempt in range(max_retries + 1):
            try:
                cached = hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=repo_path,
                    token=token,
                )
                shutil.copy2(cached, target_path)
                return True

            except Exception as e:
                msg = str(e)

                # 404 means this candidate path does not exist. Try next candidate immediately.
                if "404" in msg or "Entry Not Found" in msg:
                    break

                # Temporary network / rate-limit problems: wait and retry.
                if "429" in msg or "Too Many Requests" in msg:
                    wait = 90
                    print(f"  [rate limit] sleeping {wait}s...")
                    time.sleep(wait)
                    continue

                if attempt < max_retries:
                    time.sleep(5)
                    continue

                break

    return False


def fill_split(
    repo_id: str,
    token: Optional[str],
    data_root: str,
    split: str,
    real_pool: List[dict],
    fake_pool: List[dict],
    n_real: int,
    n_fake: int,
    seed: int,
) -> List[dict]:
    """
    Keep trying random entries until we successfully download the requested
    number of real/fake videos.
    """
    rng = random.Random(seed)

    real_candidates = real_pool[:]
    fake_candidates = fake_pool[:]
    rng.shuffle(real_candidates)
    rng.shuffle(fake_candidates)

    selected_real = []
    selected_fake = []

    print(f"\nBuilding local split '{split}'")
    print(f"Need real={n_real}, fake={n_fake}")

    def consume(candidates: List[dict], selected: List[dict], needed: int, label: str) -> None:
        tried = 0
        failures = 0

        while len(selected) < needed and candidates:
            entry = candidates.pop()
            tried += 1

            ok = download_one(
                repo_id=repo_id,
                token=token,
                data_root=data_root,
                split=split,
                entry=entry,
            )

            if ok:
                selected.append(entry)
            else:
                failures += 1

            if tried % 25 == 0 or len(selected) == needed:
                print(
                    f"  {split}/{label}: selected={len(selected)}/{needed}, "
                    f"tried={tried}, failed={failures}, remaining_pool={len(candidates)}"
                )

        if len(selected) < needed:
            raise RuntimeError(
                f"Could not collect enough {label} videos for {split}. "
                f"Needed {needed}, got {len(selected)}. "
                f"This probably means the uploaded repo contains fewer matching files than expected "
                f"or another path normalization rule is needed."
            )

    consume(real_candidates, selected_real, n_real, "real")
    consume(fake_candidates, selected_fake, n_fake, "fake")

    selected = selected_real + selected_fake
    rng.shuffle(selected)
    return selected


def print_stats(split: str, entries: List[dict]) -> None:
    real = sum(1 for e in entries if is_real(e))
    fake = len(entries) - real
    total = len(entries)
    print(
        f"{split}: total={total}, real={real} ({real/total:.2%}), "
        f"fake={fake} ({fake/total:.2%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--repo_id", default="cocothenm/unzip_avdeepfake")
    parser.add_argument("--total_size", type=int, default=5000)
    parser.add_argument("--real_ratio", type=float, default=0.25)
    parser.add_argument("--train_ratio", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    total_real = int(round(args.total_size * args.real_ratio))
    total_fake = args.total_size - total_real

    train_total = int(round(args.total_size * args.train_ratio))
    val_total = args.total_size - train_total

    train_real = int(round(train_total * args.real_ratio))
    train_fake = train_total - train_real

    val_real = total_real - train_real
    val_fake = total_fake - train_fake

    print("Requested subset:")
    print(f"  total: real={total_real}, fake={total_fake}, total={args.total_size}")
    print(f"  train: real={train_real}, fake={train_fake}, total={train_total}")
    print(f"  val: real={val_real}, fake={val_fake}, total={val_total}")

    metadata = load_original_val_metadata(args.data_root)
    metadata = [e for e in metadata if "file" in e and str(e["file"]).endswith(".mp4")]

    real_pool = [e for e in metadata if is_real(e)]
    fake_pool = [e for e in metadata if not is_real(e)]

    print(f"Metadata pool: total={len(metadata)}, real={len(real_pool)}, fake={len(fake_pool)}")

    if len(real_pool) < total_real:
        raise RuntimeError(f"Not enough real metadata entries: need {total_real}, have {len(real_pool)}")
    if len(fake_pool) < total_fake:
        raise RuntimeError(f"Not enough fake metadata entries: need {total_fake}, have {len(fake_pool)}")

    train_entries = fill_split(
        repo_id=args.repo_id,
        token=args.hf_token,
        data_root=args.data_root,
        split="train",
        real_pool=real_pool,
        fake_pool=fake_pool,
        n_real=train_real,
        n_fake=train_fake,
        seed=args.seed,
    )

    used_files = {e["file"] for e in train_entries}
    remaining_real = [e for e in real_pool if e["file"] not in used_files]
    remaining_fake = [e for e in fake_pool if e["file"] not in used_files]

    val_entries = fill_split(
        repo_id=args.repo_id,
        token=args.hf_token,
        data_root=args.data_root,
        split="val",
        real_pool=remaining_real,
        fake_pool=remaining_fake,
        n_real=val_real,
        n_fake=val_fake,
        seed=args.seed + 1,
    )

    print("\nFinal subset:")
    print_stats("train", train_entries)
    print_stats("val", val_entries)

    write_metadata(args.data_root, "train", train_entries)
    write_metadata(args.data_root, "val", val_entries)

    print("\nDone.")
    print("Verify:")
    print(f"  find {args.data_root}/train -name '*.mp4' | wc -l")
    print(f"  find {args.data_root}/val -name '*.mp4' | wc -l")


if __name__ == "__main__":
    main()
