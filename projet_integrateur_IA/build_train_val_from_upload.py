"""
build_train_val_from_uploaded_val.py

Build a 5000-video train/val subset using ONLY files that already exist in
your Hugging Face repo cocothenm/unzip_avdeepfake, under val/.

Goal:
    total: 5000 videos
    fake: 75% = 3750
    real: 25% = 1250

    train: 80% = 4000 videos
        real: 1000
        fake: 3000

    val: 20% = 1000 videos
        real: 250
        fake: 750

The script:
    1. Lists available .mp4 files in cocothenm/unzip_avdeepfake under val/
    2. Loads original val metadata from val_metadata_full.json or val_metadata.json
    3. Keeps only metadata entries whose video exists in the uploaded repo
    4. Samples train/val with the required real/fake ratios
    5. Writes train_metadata.json and val_metadata.json
    6. Downloads selected files from repo val/... into local train/... and val/...

Usage:
    export HF_TOKEN=hf_xxx   # if repo is private or auth is needed

    python build_train_val_from_uploaded_val.py \
        --data_root my_dataset_folder \
        --repo_id cocothenm/unzip_avdeepfake
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def is_real(entry: dict) -> bool:
    return (
        not entry.get("fake_segments", [])
        and not entry.get("visual_fake_segments", [])
        and not entry.get("audio_fake_segments", [])
    )


def load_val_metadata(data_root: str) -> list:
    data_root_path = Path(data_root)

    full_path = data_root_path / "val_metadata_full.json"
    normal_path = data_root_path / "val_metadata.json"

    if full_path.exists():
        path = full_path
    elif normal_path.exists():
        path = normal_path
    else:
        raise FileNotFoundError(
            f"Could not find {full_path} or {normal_path}. "
            "You need the original/full val metadata."
        )

    print(f"Loading metadata from: {path}")

    with open(path, "r") as f:
        metadata = json.load(f)

    if not isinstance(metadata, list):
        raise ValueError(f"{path} should contain a JSON list.")

    return metadata


def list_available_val_mp4s(repo_id: str, token: str | None) -> set:
    print(f"Listing files in Hugging Face repo: {repo_id}")
    api = HfApi(token=token)

    files = api.list_repo_files(
        repo_id=repo_id,
        repo_type="dataset",
    )

    val_mp4s = {
        f[len("val/"):]
        for f in files
        if f.startswith("val/") and f.endswith(".mp4")
    }

    print(f"Available uploaded val .mp4 files: {len(val_mp4s)}")

    if not val_mp4s:
        raise RuntimeError(
            "No .mp4 files found under val/ in the repo. "
            "Check that your uploaded repo contains paths like val/xxx.mp4."
        )

    return val_mp4s


def write_metadata(data_root: str, split: str, entries: list) -> None:
    path = Path(data_root) / f"{split}_metadata.json"
    backup = Path(data_root) / f"{split}_metadata_before_uploaded_val_subset.json"

    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backup written: {backup}")

    with open(path, "w") as f:
        json.dump(entries, f, indent=2)

    print(f"Wrote {path} with {len(entries)} entries")

import concurrent.futures

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # pip install hf_transfer


def _download_one(task):
    repo_id, token, data_root, split, entry = task
    rel = entry["file"]
    source_repo_path = f"val/{rel}"
    target_path = Path(data_root) / split / rel

    if target_path.exists():
        return ("ok", source_repo_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = hf_hub_download(
            repo_id=repo_id, repo_type="dataset",
            filename=source_repo_path, token=token,
        )
        if os.path.lexists(target_path):
            os.remove(target_path)
        os.symlink(downloaded, target_path)  # symlink instead of full copy
        return ("ok", source_repo_path)
    except Exception as e:
        return ("fail", source_repo_path, str(e))

from huggingface_hub import snapshot_download

def download_selected(repo_id, token, data_root, train_entries, val_entries):
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # pip install hf_transfer

    staging_dir = os.path.join(data_root, "_staging")
    os.makedirs(staging_dir, exist_ok=True)

    # Liste exacte des chemins nécessaires (mp4 + json sidecar)
    needed = []
    for entry in train_entries + val_entries:
        needed.append(f"val/{entry['file']}")
        needed.append(f"val/{entry['file'].replace('.mp4', '.json')}")

    print(f"Bulk download de {len(needed)} fichiers (1 seul appel)...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        allow_patterns=needed,
        local_dir=staging_dir,
        local_dir_use_symlinks=False,   # écrit directement, pas de symlink cache
        max_workers=32,
    )
    print("Bulk download terminé. Répartition train/val...")

    def place(entries, split):
        for entry in entries:
            rel = entry["file"]
            src = os.path.join(staging_dir, "val", rel)
            dst = os.path.join(data_root, split, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.move(src, dst)
            jsrc, jdst = src.replace(".mp4", ".json"), dst.replace(".mp4", ".json")
            if os.path.exists(jsrc) and not os.path.exists(jdst):
                shutil.move(jsrc, jdst)

    place(train_entries, "train")
    place(val_entries, "val")
    shutil.rmtree(staging_dir, ignore_errors=True)
    print("Done.")

                
def print_stats(name: str, entries: list) -> None:
    real = sum(1 for e in entries if is_real(e))
    fake = len(entries) - real
    total = len(entries)
    real_pct = real / total if total else 0
    fake_pct = fake / total if total else 0
    print(
        f"{name}: total={total}, real={real} ({real_pct:.2%}), "
        f"fake={fake} ({fake_pct:.2%})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--repo_id", default="cocothenm/unzip_avdeepfake")
    parser.add_argument("--total_size", type=int, default=5000)
    parser.add_argument("--real_ratio", type=float, default=0.25)
    parser.add_argument("--train_ratio", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_download", action="store_true")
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

    available_files = list_available_val_mp4s(args.repo_id, args.hf_token)
    metadata = load_val_metadata(args.data_root)

    eligible = [e for e in metadata if e.get("file") in available_files]

    print(f"Original val metadata entries: {len(metadata)}")
    print(f"Metadata entries available in uploaded repo: {len(eligible)}")

    if not eligible:
        raise RuntimeError("No overlap between val metadata and uploaded repo files.")

    rng = random.Random(args.seed)

    real_entries = [e for e in eligible if is_real(e)]
    fake_entries = [e for e in eligible if not is_real(e)]

    print(f"Eligible real: {len(real_entries)}")
    print(f"Eligible fake: {len(fake_entries)}")

    if len(real_entries) < total_real:
        raise RuntimeError(f"Not enough real videos for total subset: need {total_real}, have {len(real_entries)}")
    if len(fake_entries) < total_fake:
        raise RuntimeError(f"Not enough fake videos for total subset: need {total_fake}, have {len(fake_entries)}")

    selected_real = rng.sample(real_entries, total_real)
    selected_fake = rng.sample(fake_entries, total_fake)

    rng.shuffle(selected_real)
    rng.shuffle(selected_fake)

    train_entries = selected_real[:train_real] + selected_fake[:train_fake]
    val_entries = selected_real[train_real:] + selected_fake[train_fake:]

    rng.shuffle(train_entries)
    rng.shuffle(val_entries)

    print_stats("train selected", train_entries)
    print_stats("val selected", val_entries)

    write_metadata(args.data_root, "train", train_entries)
    write_metadata(args.data_root, "val", val_entries)

    if args.skip_download:
        print("skip_download enabled: metadata written, videos not downloaded.")
        return

    download_selected(args.repo_id, args.hf_token, args.data_root, train_entries, val_entries)

    print("Done.")
    print("Verify with:")
    print(f"  find {args.data_root}/train -name '*.mp4' | wc -l")
    print(f"  find {args.data_root}/val -name '*.mp4' | wc -l")


if __name__ == "__main__":
    main()
