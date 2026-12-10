"""
evaluate_batfd_metrics.py

Evaluate a trained BATFD checkpoint on the validation subset.

Outputs:
    results/batfd_subset5000/
        metrics_summary.json
        predictions.csv
        roc_curve.png
        pr_curve.png
        confusion_matrix.png

Usage:
    PYTHONPATH="$PWD/AV-Deepfake1M-master/examples/batfd:$PYTHONPATH" \
    python evaluate_batfd_metrics.py \
        --config AV-Deepfake1M-master/examples/batfd/batfd_subset5000.toml \
        --data_root my_dataset_folder \
        --ckpt "ckpt/batfd_subset5000/batfd_subset5000-epoch=19-val_loss=0.120.ckpt" \
        --out_dir results/batfd_subset5000
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import toml
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BATFD_DIR = os.path.join(SCRIPT_DIR, "AV-Deepfake1M-master", "examples", "batfd")
if BATFD_DIR not in sys.path:
    sys.path.insert(0, BATFD_DIR)

from avdeepfake1m.loader import AVDeepfake1mDataModule
from batfd.model import Batfd, BatfdPlus


def to_device(x: Any, device: torch.device) -> Any:
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_device(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(to_device(v, device) for v in x)
    return x


def extract_label(batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        for key in ["label", "labels", "target", "targets", "y", "video_label"]:
            if key in batch and torch.is_tensor(batch[key]):
                return batch[key].detach().cpu().view(-1).long()

    if isinstance(batch, (list, tuple)):
        for item in reversed(batch):
            if torch.is_tensor(item):
                flat = item.detach().cpu().view(-1)
                if flat.numel() == 0:
                    continue
                vals = set(flat.numpy().astype(int).tolist())
                if vals.issubset({0, 1}):
                    return flat.long()

    raise RuntimeError("Could not extract labels from batch. Run with --debug_batch.")


def extract_video_audio(batch: Any) -> tuple:
    if isinstance(batch, dict):
        video = None
        audio = None

        for key in ["video", "videos", "frames", "visual", "v"]:
            if key in batch and torch.is_tensor(batch[key]):
                video = batch[key]
                break

        for key in ["audio", "audios", "waveform", "sound", "a"]:
            if key in batch and torch.is_tensor(batch[key]):
                audio = batch[key]
                break

        if video is None or audio is None:
            raise RuntimeError(f"Could not find video/audio in batch dict. Keys: {list(batch.keys())}")

        return video, audio

    if isinstance(batch, (list, tuple)):
        tensors = [x for x in batch if torch.is_tensor(x)]
        if len(tensors) < 2:
            raise RuntimeError(f"Expected at least two tensors in batch, got {len(tensors)}.")
        return tensors[0], tensors[1]

    raise RuntimeError(f"Unsupported batch type: {type(batch)}")


def extract_score(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        for key in [
            "logits", "pred", "prediction", "score", "scores",
            "video_logits", "fusion_logits", "out", "output",
        ]:
            if key in output and torch.is_tensor(output[key]):
                output = output[key]
                break
        else:
            tensors = [v for v in output.values() if torch.is_tensor(v)]
            if not tensors:
                raise RuntimeError(f"No tensor found in output dict keys={list(output.keys())}")
            output = tensors[0]

    if isinstance(output, (list, tuple)):
        tensors = [x for x in output if torch.is_tensor(x)]
        if not tensors:
            raise RuntimeError("No tensor found in model output tuple/list.")
        output = tensors[0]

    if not torch.is_tensor(output):
        raise RuntimeError(f"Unsupported model output type: {type(output)}")

    out = output.detach().float()

    if out.ndim == 1 or (out.ndim == 2 and out.shape[1] == 1):
        return torch.sigmoid(out.view(-1)).cpu()

    if out.ndim == 2 and out.shape[1] == 2:
        return torch.softmax(out, dim=1)[:, 1].cpu()

    out = torch.sigmoid(out.view(out.shape[0], -1))
    return out.max(dim=1).values.cpu()


def build_model_from_config(config: dict, ckpt: str, batch_size: int, gpus: int):
    learning_rate = config["optimizer"]["learning_rate"] * (batch_size * gpus) / 4

    v_encoder_type = config["model"]["video_encoder"]["type"]
    a_encoder_type = config["model"]["audio_encoder"]["type"]

    if config["model_type"] == "batfd_plus":
        model = BatfdPlus.load_from_checkpoint(
            ckpt,
            v_encoder=v_encoder_type,
            a_encoder=a_encoder_type,
            frame_classifier=config["model"]["frame_classifier"]["type"],
            ve_features=config["model"]["video_encoder"]["hidden_dims"],
            ae_features=config["model"]["audio_encoder"]["hidden_dims"],
            v_cla_feature_in=config["model"]["video_encoder"]["cla_feature_in"],
            a_cla_feature_in=config["model"]["audio_encoder"]["cla_feature_in"],
            boundary_features=config["model"]["boundary_module"]["hidden_dims"],
            boundary_samples=config["model"]["boundary_module"]["samples"],
            temporal_dim=config["num_frames"],
            max_duration=config["max_duration"],
            weight_frame_loss=config["optimizer"]["frame_loss_weight"],
            weight_modal_bm_loss=config["optimizer"]["modal_bm_loss_weight"],
            weight_contrastive_loss=config["optimizer"]["contrastive_loss_weight"],
            contrast_loss_margin=config["optimizer"]["contrastive_loss_margin"],
            cbg_feature_weight=config["optimizer"]["cbg_feature_weight"],
            prb_weight_forward=config["optimizer"]["prb_weight_forward"],
            weight_decay=config["optimizer"]["weight_decay"],
            learning_rate=learning_rate,
            distributed=gpus > 1,
        )
        require_match_scores = True
        get_meta_attr = BatfdPlus.get_meta_attr

    elif config["model_type"] == "batfd":
        model = Batfd.load_from_checkpoint(
            ckpt,
            v_encoder=v_encoder_type,
            a_encoder=a_encoder_type,
            frame_classifier=config["model"]["frame_classifier"]["type"],
            ve_features=config["model"]["video_encoder"]["hidden_dims"],
            ae_features=config["model"]["audio_encoder"]["hidden_dims"],
            v_cla_feature_in=config["model"]["video_encoder"]["cla_feature_in"],
            a_cla_feature_in=config["model"]["audio_encoder"]["cla_feature_in"],
            boundary_features=config["model"]["boundary_module"]["hidden_dims"],
            boundary_samples=config["model"]["boundary_module"]["samples"],
            temporal_dim=config["num_frames"],
            max_duration=config["max_duration"],
            weight_frame_loss=config["optimizer"]["frame_loss_weight"],
            weight_modal_bm_loss=config["optimizer"]["modal_bm_loss_weight"],
            weight_contrastive_loss=config["optimizer"]["contrastive_loss_weight"],
            contrast_loss_margin=config["optimizer"]["contrastive_loss_margin"],
            weight_decay=config["optimizer"]["weight_decay"],
            learning_rate=learning_rate,
            distributed=gpus > 1,
        )
        require_match_scores = False
        get_meta_attr = Batfd.get_meta_attr

    else:
        raise ValueError(f"Invalid model_type: {config['model_type']}")

    return model, require_match_scores, get_meta_attr


def save_plots(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray, out_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = roc_auc_score(y_true, y_score)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc_value:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("BATFD ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve.png", dpi=200)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap_value = average_precision_score(y_true, y_score)

    plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap_value:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("BATFD precision-recall curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve.png", dpi=200)
    plt.close()

    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title("BATFD confusion matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks([0, 1], ["real", "fake"])
    plt.yticks([0, 1], ["real", "fake"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=200)
    plt.close()


def debug_batch_structure(batch: Any) -> None:
    print("Batch type:", type(batch))
    if isinstance(batch, dict):
        print("Batch dict keys:", list(batch.keys()))
        for k, v in batch.items():
            print(k, type(v), getattr(v, "shape", None))
    elif isinstance(batch, (list, tuple)):
        print("Batch length:", len(batch))
        for i, item in enumerate(batch):
            print(i, type(item), getattr(item, "shape", None))
    else:
        print("Batch:", batch)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out_dir", default="results/batfd_subset5000")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_val", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--debug_batch", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== BATFD evaluation ===")
    print(f"Config    : {args.config}")
    print(f"Data root : {args.data_root}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Out dir   : {out_dir}")

    config = toml.load(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device    : {device}")

    model, require_match_scores, get_meta_attr = build_model_from_config(
        config=config,
        ckpt=args.ckpt,
        batch_size=args.batch_size,
        gpus=args.gpus,
    )

    model.to(device)
    model.eval()

    dataset_name = config["dataset"]
    is_plusplus = dataset_name == "avdeepfake1m++"

    dm = AVDeepfake1mDataModule(
        root=args.data_root,
        temporal_size=config["num_frames"],
        max_duration=config["max_duration"],
        require_match_scores=require_match_scores,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        take_train=1,
        take_val=args.num_val,
        get_meta_attr=get_meta_attr,
        is_plusplus=is_plusplus,
    )

    dm.setup("fit")
    val_loader = dm.val_dataloader()

    y_true_all = []
    y_score_all = []

    print("Starting inference...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader, start=1):
            if args.debug_batch:
                debug_batch_structure(batch)
                return

            labels = extract_label(batch)

            batch = to_device(batch, device)
            video, audio = extract_video_audio(batch)

            output = model(video, audio)
            scores = extract_score(output)

            n = min(len(labels), len(scores))
            labels = labels[:n]
            scores = scores[:n]

            y_true_all.extend(labels.numpy().tolist())
            y_score_all.extend(scores.numpy().tolist())

            if batch_idx % 10 == 0:
                print(f"Processed {batch_idx} batches, samples={len(y_true_all)}")

    if not y_true_all:
        raise RuntimeError("No predictions collected.")

    y_true = np.asarray(y_true_all).astype(int)
    y_score = np.asarray(y_score_all).astype(float)
    y_pred = (y_score >= args.threshold).astype(int)

    metrics = {
        "n_samples": int(len(y_true)),
        "threshold": float(args.threshold),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    predictions_path = out_dir / "predictions.csv"
    metrics_path = out_dir / "metrics_summary.json"

    pd.DataFrame(
        {
            "label": y_true,
            "score_fake": y_score,
            "pred": y_pred,
        }
    ).to_csv(predictions_path, index=False)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    save_plots(y_true, y_score, y_pred, out_dir)

    print("=== Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved metrics    : {metrics_path}")
    print(f"Saved plots      : {out_dir}")


if __name__ == "__main__":
    main()
