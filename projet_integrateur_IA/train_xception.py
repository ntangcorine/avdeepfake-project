"""
Standalone Xception training script for AV-Deepfake1M++ using a resampled subset.

This version expects that you already created:
    my_dataset_folder/train_metadata.json   # 4000 entries
    my_dataset_folder/val_metadata.json     # 1000 entries

It loads the filtered metadata JSON files directly, instead of scanning all files
or requiring per-video sidecar JSON files.

Example:
    python train_xception_resampled.py \
        --data_root my_dataset_folder \
        --n_train 4000 \
        --n_val 1000 \
        --batch_size 16 \
        --max_epochs 10
"""

import argparse
import os
import sys
from typing import List, Optional

import torch
from torch.utils.data import DataLoader
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint

# Resolve repo root so imports work regardless of working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XCEPTION_EXAMPLE_DIR = os.path.join(
    SCRIPT_DIR, "AV-Deepfake1M-master", "examples", "xception"
)
sys.path.insert(0, XCEPTION_EXAMPLE_DIR)

from avdeepfake1m.loader import AVDeepfake1mPlusPlusImages, Metadata
from avdeepfake1m.utils import read_json
from xception import Xception
from utils import LrLogger, EarlyStoppingLR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Xception on a resampled AV-Deepfake1M++ subset"
    )

    p.add_argument(
        "--data_root",
        default="./my_dataset_folder",
        help="Root folder containing train/, val/, train_metadata.json and val_metadata.json",
    )
    p.add_argument(
        "--ckpt_dir",
        default="./ckpt/xception_resampled",
        help="Directory where checkpoints are saved",
    )
    p.add_argument(
        "--n_train",
        type=int,
        default=4000,
        help="Max number of training videos to use. Use 0 or negative for all.",
    )
    p.add_argument(
        "--n_val",
        type=int,
        default=1000,
        help="Max number of validation videos to use. Use 0 or negative for all.",
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_epochs", type=int, default=10)
    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader worker processes. Set to 0 if SLURM/DataLoader causes issues.",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate. Default: 1e-4 * batch_size / 4",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Number of GPUs to use",
    )
    p.add_argument(
        "--resume",
        default=None,
        help="Path to a .ckpt file to resume training from",
    )

    return p.parse_args()


def is_real_entry(entry: dict) -> bool:
    """A video is real iff it has no fake segments of any kind."""
    return (
        not entry.get("fake_segments", [])
        and not entry.get("visual_fake_segments", [])
        and not entry.get("audio_fake_segments", [])
    )


def metadata_to_dict(metadata_obj: Metadata) -> dict:
    """Best-effort conversion of Metadata object to dict for stats."""
    if hasattr(metadata_obj, "__dict__"):
        return dict(metadata_obj.__dict__)
    return {}


def load_split_metadata(data_root: str, split: str, max_n: Optional[int]) -> List[Metadata]:
    """
    Load Metadata objects directly from filtered train_metadata.json / val_metadata.json.
    """
    metadata_path = os.path.join(data_root, f"{split}_metadata.json")

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    entries = read_json(metadata_path)

    if not isinstance(entries, list):
        raise ValueError(f"{metadata_path} should contain a JSON list.")

    if max_n is not None and max_n > 0:
        entries = entries[:max_n]

    metadata = []
    missing_files = 0

    for entry in entries:
        if "file" not in entry:
            print(f"  [warn] skipping metadata entry without 'file': {entry}")
            continue

        video_path = os.path.join(data_root, split, entry["file"])

        if not os.path.exists(video_path):
            missing_files += 1
            continue

        try:
            metadata.append(Metadata(**entry, fps=25))
        except Exception as e:
            print(f"  [warn] skipping entry {entry.get('file')}: {e}")

    if missing_files:
        print(
            f"  [warn] {split}: {missing_files} metadata entries skipped because "
            f"the video file was not found under {os.path.join(data_root, split)}"
        )

    return metadata


def print_json_split_stats(data_root: str, split: str, max_n: Optional[int]) -> None:
    """
    Print expected distribution directly from the JSON file before Metadata conversion.
    """
    metadata_path = os.path.join(data_root, f"{split}_metadata.json")
    entries = read_json(metadata_path)

    if max_n is not None and max_n > 0:
        entries = entries[:max_n]

    real = sum(1 for e in entries if is_real_entry(e))
    fake = len(entries) - real
    total = len(entries)

    real_ratio = real / total if total else 0.0
    fake_ratio = fake / total if total else 0.0

    print(
        f"{split} JSON target: total={total}, real={real} ({real_ratio:.2%}), "
        f"fake={fake} ({fake_ratio:.2%})"
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, workers=True)

    print(f"Data root   : {args.data_root}")
    print(f"Checkpoint  : {args.ckpt_dir}")
    print(f"CUDA avail  : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}     : {torch.cuda.get_device_name(i)}")

    print("\nChecking filtered metadata distribution...")
    print_json_split_stats(args.data_root, "train", args.n_train)
    print_json_split_stats(args.data_root, "val", args.n_val)

    print("\nLoading filtered metadata and checking video files...")
    train_meta = load_split_metadata(args.data_root, "train", args.n_train)
    val_meta = load_split_metadata(args.data_root, "val", args.n_val)

    print(f"Loaded Metadata objects — train: {len(train_meta)}, val: {len(val_meta)}")

    if not train_meta:
        raise RuntimeError("No training metadata loaded. Check --data_root and video paths.")

    if not val_meta:
        print("[warn] No validation metadata loaded. Training will run without validation.")

    train_ds = AVDeepfake1mPlusPlusImages(
        subset="train",
        data_root=args.data_root,
        metadata=train_meta,
        use_video_label=True,
    )

    val_ds = (
        AVDeepfake1mPlusPlusImages(
            subset="val",
            data_root=args.data_root,
            metadata=val_meta,
            use_video_label=True,
        )
        if val_meta
        else None
    )

    lr = args.lr if args.lr is not None else 1e-4 * args.batch_size / 4
    print(f"Learning rate: {lr}")

    model = Xception(lr)

    os.makedirs(args.ckpt_dir, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=args.ckpt_dir,
            save_last=True,
            filename="xception-{epoch:02d}-{val_loss:.3f}" if val_ds else "xception-{epoch:02d}",
            monitor="val_loss" if val_ds else None,
            mode="min",
        ),
        LrLogger(),
        EarlyStoppingLR(lr_threshold=1e-7),
    ]

    trainer = Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices=args.devices,
        strategy="ddp" if args.devices > 1 else "auto",
        log_every_n_steps=10,
        callbacks=callbacks,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        if val_ds
        else None
    )

    trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume)

    print(f"\nTraining complete. Checkpoints saved in: {args.ckpt_dir}/")


if __name__ == "__main__":
    main()
