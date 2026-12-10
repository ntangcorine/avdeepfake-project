"""
stratified_sample.py — Build a stratified (real/fake) subset of AV-Deepfake1M
by sampling directly from the FULL metadata JSON you already have locally,
then downloading ONLY the selected video files from HuggingFace.

Why this works:
    train_metadata.json / val_metadata.json list ALL videos in the official
    split (with their "fake_segments" labels), even if you haven't downloaded
    the corresponding .mp4 files yet. We use this to pick a stratified sample
    BEFORE downloading anything heavy.

A video is classified as:
    REAL  -> fake_segments == [] AND visual_fake_segments == [] AND audio_fake_segments == []
    FAKE  -> otherwise

──────────────────────────────────────────────────────────────────────────────
USAGE
──────────────────────────────────────────────────────────────────────────────

1) Dry run (no download) — just see how many real/fake are available and
   which files WOULD be selected:

   python stratified_sample.py plan \
       --data_root my_dataset_folder \
       --splits train val \
       --target_size 2500 \
       --real_ratio 0.75

2) Actually sample + download videos from HuggingFace, and write new
   filtered metadata JSON files (originals are backed up as *_full.json):

   export HF_TOKEN=hf_xxx...
   python stratified_sample.py run \
       --data_root my_dataset_folder \
       --splits train val \
       --target_size 2500 \
       --real_ratio 0.75 \
       --seed 42

3) testA (no public labels — see note below):

   python stratified_sample.py plan --data_root my_dataset_folder --splits testA \
       --target_size 500 --real_ratio 0.75
   (will print a warning if no fake_segments info is available for testA)
"""

import argparse
import json
import os
import random
import shutil

REPO_ID = "cocothenm/unzip_avdeepfake"


# ─────────────────────────────────────────────────────────────────────────────
# Label classification
# ─────────────────────────────────────────────────────────────────────────────
def is_real(entry: dict) -> bool:
    """A video is REAL iff it has no fake segments of any kind."""
    fake_segments    = entry.get("fake_segments", [])
    visual_fake_segs = entry.get("visual_fake_segments", [])
    audio_fake_segs  = entry.get("audio_fake_segments", [])
    return not fake_segments and not visual_fake_segs and not audio_fake_segs


def load_metadata(data_root: str, split: str) -> list:
    path = os.path.join(data_root, f"{split}_metadata.json")
    if not os.path.exists(path):
        if split in ("testA", "testB", "test"):
            print(f"  [warn] {path} does not exist.")
            print(f"  [warn] AV-Deepfake1M test-set labels are typically NOT "
                  f"public (held-out benchmark).")
            print(f"  [warn] Cannot stratify {split} by real/fake — skipping.")
            return []
        raise FileNotFoundError(f"{path} not found. Check --data_root.")
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Stratified sampling
# ─────────────────────────────────────────────────────────────────────────────
def stratified_sample(metadata: list, target_size: int, real_ratio: float,
                      seed: int = 42) -> tuple:
    """
    Returns (sampled_entries, stats_dict)
    """
    random.seed(seed)

    real_entries = [e for e in metadata if is_real(e)]
    fake_entries = [e for e in metadata if not is_real(e)]

    n_real_target = int(round(target_size * real_ratio))
    n_fake_target = target_size - n_real_target

    n_real_avail = len(real_entries)
    n_fake_avail = len(fake_entries)

    n_real = min(n_real_target, n_real_avail)
    n_fake = min(n_fake_target, n_fake_avail)

    sampled_real = random.sample(real_entries, n_real)
    sampled_fake = random.sample(fake_entries, n_fake)

    sampled = sampled_real + sampled_fake
    random.shuffle(sampled)

    stats = {
        "total_available":   len(metadata),
        "real_available":    n_real_avail,
        "fake_available":    n_fake_avail,
        "real_target":       n_real_target,
        "fake_target":       n_fake_target,
        "real_sampled":      n_real,
        "fake_sampled":      n_fake,
        "total_sampled":     len(sampled),
        "actual_real_ratio": round(n_real / len(sampled), 3) if sampled else 0.0,
    }
    return sampled, stats


def print_stats(split: str, stats: dict):
    print(f"\n── {split} ──")
    print(f"  Available : {stats['total_available']:>7,}  "
          f"(real: {stats['real_available']:,}  /  fake: {stats['fake_available']:,})")
    print(f"  Target    : real={stats['real_target']:,}  fake={stats['fake_target']:,}")
    print(f"  Sampled   : real={stats['real_sampled']:,}  fake={stats['fake_sampled']:,}  "
          f"(total={stats['total_sampled']:,}, real_ratio={stats['actual_real_ratio']:.2%})")
    if stats['real_sampled'] < stats['real_target'] or stats['fake_sampled'] < stats['fake_target']:
        print(f"  [warn] Not enough samples in one class to hit the exact target ratio.")


# ─────────────────────────────────────────────────────────────────────────────
# Download from HuggingFace
# ─────────────────────────────────────────────────────────────────────────────
def download_sampled_videos(sampled: list, split: str, data_root: str,
                             hf_token: str):
    try:
        from huggingface_hub import hf_hub_download, login
    except ImportError:
        print("Install huggingface_hub first:  pip install huggingface_hub")
        return

    login(token=hf_token)

    out_dir = os.path.join(data_root, split)
    os.makedirs(out_dir, exist_ok=True)

    n_ok, n_fail = 0, 0
    for i, entry in enumerate(sampled):
        rel_path = entry["file"]  # e.g. "real/id00012/00001/0001.mp4"
        # HF repo path convention: <split>/<rel_path>
        repo_path = f"{split}/{rel_path}"

        local_target = os.path.join(out_dir, rel_path)
        if os.path.exists(local_target):
            n_ok += 1
            continue

        try:
            hf_hub_download(
                repo_id=REPO_ID, filename=repo_path,
                repo_type="dataset", token=hf_token,
                local_dir=data_root,
            )
            n_ok += 1
        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"  ✗ {repo_path}: {e}")

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(sampled)}] processed "
                  f"(ok={n_ok}, fail={n_fail})")

    print(f"  Done — {split}: {n_ok} ok, {n_fail} failed out of {len(sampled)}")


# ─────────────────────────────────────────────────────────────────────────────
# Write filtered metadata
# ─────────────────────────────────────────────────────────────────────────────
def write_filtered_metadata(sampled: list, data_root: str, split: str):
    full_path     = os.path.join(data_root, f"{split}_metadata.json")
    backup_path   = os.path.join(data_root, f"{split}_metadata_full.json")
    filtered_path = os.path.join(data_root, f"{split}_metadata.json")

    if not os.path.exists(backup_path):
        shutil.copy(full_path, backup_path)
        print(f"  [backup] {full_path} → {backup_path}")
    else:
        print(f"  [backup] {backup_path} already exists, not overwriting.")

    with open(filtered_path, "w") as f:
        json.dump(sampled, f, indent=2)
    print(f"  [write]  {filtered_path}  ({len(sampled)} entries)")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)

    for cmd in ("plan", "run"):
        sp = sub.add_parser(cmd)
        sp.add_argument("--data_root",   required=True,
                        help="Path to my_dataset_folder (contains *_metadata.json)")
        sp.add_argument("--splits",      nargs="+", default=["train", "val"],
                        help="Splits to process: train val testA")
        sp.add_argument("--target_size", type=int, default=2500,
                        help="Target #videos PER SPLIT (default: 2500)")
        sp.add_argument("--real_ratio",  type=float, default=0.75,
                        help="Fraction of REAL videos (default: 0.75)")
        sp.add_argument("--seed",        type=int, default=42)
        if cmd == "run":
            sp.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"),
                            help="HuggingFace token (or set $HF_TOKEN)")
            sp.add_argument("--skip_download", action="store_true",
                            help="Only write filtered metadata, skip HF download "
                                 "(useful if videos already on disk)")

    args = p.parse_args()

    for split in args.splits:
        metadata = load_metadata(args.data_root, split)
        if not metadata:
            continue

        sampled, stats = stratified_sample(
            metadata, args.target_size, args.real_ratio, args.seed)
        print_stats(split, stats)

        if args.command == "plan":
            print(f"  (dry run — nothing downloaded, nothing written)")
            continue

        # command == "run"
        if not args.skip_download:
            if not args.hf_token:
                print("  [error] No HF token provided. Set --hf_token or $HF_TOKEN.")
                continue
            download_sampled_videos(sampled, split, args.data_root, args.hf_token)

        write_filtered_metadata(sampled, args.data_root, split)

    print("\nDone.")
    print("\nNOTE on testA: AV-Deepfake1M's official test set labels (fake_segments)")
    print("are generally not released publicly, so stratified sampling on testA")
    print("may not be possible. Since your training scripts don't call")
    print("trainer.test(), an empty testA_files.txt remains the simplest fix.")


if __name__ == "__main__":
    main()
