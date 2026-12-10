from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import toml
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR / "AV-Deepfake1M-master"
BATFD_DIR = REPO_DIR / "examples" / "batfd"
PYTHON_DIR = REPO_DIR / "python"

for path in (BATFD_DIR,):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from avdeepfake1m.evaluation import ap_ar_1d
from avdeepfake1m.loader import AVDeepfake1mDataModule, Metadata
from avdeepfake1m.utils import read_json
from batfd.inference import inference_model
from batfd.model import Batfd, BatfdPlus
from batfd.post_process import post_process


AP_IOU_THRESHOLDS = [0.5, 0.75, 0.9, 0.95]
AR_N_PROPOSALS = [50, 30, 20, 10, 5]
AR_IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a BATFD/BATFD+ checkpoint")
    parser.add_argument("--config", required=True, help="Path to BATFD TOML config")
    parser.add_argument("--data_root", required=True, help="Dataset root")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--subset", choices=["val", "test", "testA", "testB"], default="val")
    parser.add_argument("--batch_size", type=int, default=1, help="Ignored. BATFD inference runs with batch_size=1")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--take", type=int, default=None, help="Optional cap on evaluated samples")
    parser.add_argument("--num_val", type=int, default=None, help="Compatibility alias for --take on val subset")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for clip diagnostics")
    return parser.parse_args()


def load_model(model_type: str, checkpoint_path: str):
    if model_type == "batfd":
        return Batfd.load_from_checkpoint(checkpoint_path)
    if model_type == "batfd_plus":
        return BatfdPlus.load_from_checkpoint(checkpoint_path)
    raise ValueError(f"Unsupported model type: {model_type}")


def resolve_metadata_path(data_root: Path, subset: str, is_plusplus: bool) -> Path:
    if subset == "val":
        return data_root / "val_metadata.json"
    if not is_plusplus and subset == "test":
        return data_root / "test_metadata.json"
    return data_root / f"{subset}_metadata.json"


def build_datamodule(
    data_root: str,
    config: dict[str, Any],
    model: Any,
    subset: str,
    num_workers: int,
    take: int | None,
) -> AVDeepfake1mDataModule:
    is_plusplus = config["dataset"] == "avdeepfake1m++"
    kwargs: dict[str, Any] = {
        "root": data_root,
        "temporal_size": config["num_frames"],
        "max_duration": config["max_duration"],
        "require_match_scores": False,
        "batch_size": 1,
        "num_workers": num_workers,
        "get_meta_attr": model.get_meta_attr,
        "return_file_name": True,
        "is_plusplus": is_plusplus,
    }

    if subset == "val":
        kwargs["take_val"] = take
    else:
        kwargs["take_test"] = take
        kwargs["test_subset"] = subset

    dm = AVDeepfake1mDataModule(**kwargs)
    dm.setup("fit" if subset == "val" else "test")
    return dm


def load_metadata(data_root: Path, subset: str, is_plusplus: bool, take: int | None) -> list[Metadata]:
    metadata_path = resolve_metadata_path(data_root, subset, is_plusplus)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    metadata_json = read_json(str(metadata_path))
    if take is not None:
        metadata_json = metadata_json[:take]
    return [Metadata(**item, fps=25) for item in metadata_json]


def run_official_eval(proposals_path: Path, metadata_path: Path) -> dict[str, Any]:
    results = ap_ar_1d(
        proposals_path=str(proposals_path),
        labels_path=str(metadata_path),
        file_key="file",
        value_key="fake_segments",
        fps=1.0,
        ap_iou_thresholds=AP_IOU_THRESHOLDS,
        ar_n_proposals=AR_N_PROPOSALS,
        ar_iou_thresholds=AR_IOU_THRESHOLDS,
    )

    ap_mean = float(sum(results["ap"].values()) / len(results["ap"]))
    ar_mean = float(sum(results["ar"].values()) / len(results["ar"]))
    official_score = 0.5 * ap_mean + 0.5 * ar_mean

    return {
        "ap": {str(k): float(v) for k, v in results["ap"].items()},
        "ar": {str(k): float(v) for k, v in results["ar"].items()},
        "ap_mean": ap_mean,
        "ar_mean": ar_mean,
        "official_score": float(official_score),
    }


def safe_binary_metric(fn, y_true: np.ndarray, y_score_or_pred: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(fn(y_true, y_score_or_pred))


def build_clip_diagnostics(
    proposals: dict[str, list[list[float]]],
    metadata: list[Metadata],
    threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for meta in metadata:
        proposal_list = proposals.get(meta.file, [])
        max_score = max((float(item[0]) for item in proposal_list), default=0.0)
        rows.append(
            {
                "file": meta.file,
                "label": int(len(meta.fake_periods) > 0),
                "score_fake": max_score,
                "pred": int(max_score >= threshold),
                "n_proposals": len(proposal_list),
            }
        )

    df = pd.DataFrame(rows)
    y_true = df["label"].to_numpy(dtype=int)
    y_score = df["score_fake"].to_numpy(dtype=float)
    y_pred = df["pred"].to_numpy(dtype=int)

    clip_metrics = {
        "threshold": float(threshold),
        "n_samples": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": safe_binary_metric(roc_auc_score, y_true, y_score),
        "average_precision": safe_binary_metric(average_precision_score, y_true, y_score),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "score_definition": "max proposal score per clip",
        "warning": "Diagnostic only. Official BATFD evaluation is proposal AP/AR, not clip classification.",
    }
    return clip_metrics, df


def main() -> None:
    args = parse_args()
    effective_take = args.take if args.take is not None else args.num_val

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = toml.load(args.config)
    model = load_model(config["model_type"], args.ckpt)
    model.eval()

    data_root = Path(args.data_root)
    is_plusplus = config["dataset"] == "avdeepfake1m++"
    metadata_path = resolve_metadata_path(data_root, args.subset, is_plusplus)
    metadata = load_metadata(data_root, args.subset, is_plusplus, effective_take)

    dm = build_datamodule(
        data_root=args.data_root,
        config=config,
        model=model,
        subset=args.subset,
        num_workers=args.num_workers,
        take=effective_take,
    )
    dataloader = dm.val_dataloader() if args.subset == "val" else dm.test_dataloader()

    temp_dir = out_dir / "tmp"
    proposals_path = out_dir / f"{config['name']}_{args.subset}_proposals.json"

    print("=== BATFD evaluation ===")
    print(f"Config        : {args.config}")
    print(f"Data root     : {args.data_root}")
    print(f"Checkpoint    : {args.ckpt}")
    print(f"Subset        : {args.subset}")
    print(f"Output dir    : {out_dir}")
    print(f"Workers       : {args.num_workers}")
    print("Batch size    : 1 (forced by BATFD inference path)")

    inference_model(
        model_name=config["name"],
        model=model,
        dataloader=dataloader,
        metadata=metadata,
        max_duration=config["max_duration"],
        model_type=config["model_type"],
        gpus=args.gpus,
        temp_dir=str(temp_dir),
    )

    post_process(
        model_name=config["name"],
        save_path=str(proposals_path),
        metadata=metadata,
        fps=25,
        alpha=config["soft_nms"]["alpha"],
        t1=config["soft_nms"]["t1"],
        t2=config["soft_nms"]["t2"],
        dataset_name=config["dataset"],
        output_dir=str(temp_dir),
    )

    official_metrics = run_official_eval(proposals_path, metadata_path)

    with proposals_path.open("r", encoding="utf-8") as handle:
        proposals = json.load(handle)

    clip_metrics = None
    predictions_path = None
    if args.subset == "val":
        clip_metrics, predictions_df = build_clip_diagnostics(proposals, metadata, args.threshold)
        predictions_path = out_dir / "predictions.csv"
        predictions_df.to_csv(predictions_path, index=False)

    summary = {
        "model_name": config["name"],
        "model_type": config["model_type"],
        "dataset": config["dataset"],
        "subset": args.subset,
        "checkpoint": args.ckpt,
        "metadata_path": str(metadata_path),
        "proposals_path": str(proposals_path),
        "official_batfd_metrics": official_metrics,
        "clip_level_diagnostics": clip_metrics,
    }

    summary_path = out_dir / "metrics_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved metrics      : {summary_path}")
    print(f"Saved proposals    : {proposals_path}")
    if predictions_path is not None:
        print(f"Saved predictions  : {predictions_path}")


if __name__ == "__main__":
    main()
