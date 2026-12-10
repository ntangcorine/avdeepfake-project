"""
evaluate_xception_metrics.py

Evaluate a trained Xception checkpoint on the validation subset.

Outputs:
    results/xception_subset5000/
        metrics_summary.json
        predictions.csv
        roc_curve.png
        pr_curve.png
        confusion_matrix.png
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XCEPTION_DIR = os.path.join(SCRIPT_DIR, "AV-Deepfake1M-master", "examples", "xception")
if XCEPTION_DIR not in sys.path:
    sys.path.insert(0, XCEPTION_DIR)

from avdeepfake1m.loader import AVDeepfake1mPlusPlusImages, Metadata
from avdeepfake1m.utils import read_json
from xception import Xception


def load_split_metadata(data_root: str, split: str, max_n: Optional[int]) -> List[Metadata]:
    metadata_path = Path(data_root) / f"{split}_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    entries = read_json(str(metadata_path))
    if not isinstance(entries, list):
        raise ValueError(f"{metadata_path} should contain a JSON list.")

    if max_n is not None and max_n > 0:
        entries = entries[:max_n]

    metadata = []
    missing_files = 0

    for entry in entries:
        if "file" not in entry:
            continue

        video_path = Path(data_root) / split / entry["file"]
        if not video_path.exists():
            missing_files += 1
            continue

        metadata.append(Metadata(**entry, fps=25))

    if missing_files:
        print(f"[warn] {split}: skipped {missing_files} entries because videos were missing")

    return metadata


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


def extract_input(batch: Any) -> Any:
    if isinstance(batch, dict):
        for key in ["image", "images", "frame", "frames", "video", "x"]:
            if key in batch and torch.is_tensor(batch[key]):
                return batch[key]
        raise RuntimeError(f"Could not find image tensor in batch dict. Keys: {list(batch.keys())}")

    if isinstance(batch, (list, tuple)):
        for item in batch:
            if torch.is_tensor(item) and item.ndim >= 4:
                return item

        tensors = [x for x in batch if torch.is_tensor(x)]
        if tensors:
            return tensors[0]

    if torch.is_tensor(batch):
        return batch

    raise RuntimeError(f"Unsupported batch type: {type(batch)}")


def extract_score(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        for key in ["logits", "pred", "prediction", "score", "scores", "out", "output", "y_hat"]:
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
            raise RuntimeError("No tensor found in model output tuple/list")
        output = tensors[0]

    if not torch.is_tensor(output):
        raise RuntimeError(f"Unsupported output type: {type(output)}")

    out = output.detach().float()

    if out.ndim == 1 or (out.ndim == 2 and out.shape[1] == 1):
        return torch.sigmoid(out.view(-1)).cpu()

    if out.ndim == 2 and out.shape[1] == 2:
        return torch.softmax(out, dim=1)[:, 1].cpu()

    out = out.view(out.shape[0], -1).mean(dim=1)
    return torch.sigmoid(out).cpu()


def debug_batch_structure(batch: Any) -> None:
    print("Batch type:", type(batch))
    if isinstance(batch, dict):
        print("Keys:", list(batch.keys()))
        for k, v in batch.items():
            print(k, type(v), getattr(v, "shape", None))
    elif isinstance(batch, (list, tuple)):
        print("Length:", len(batch))
        for i, item in enumerate(batch):
            print(i, type(item), getattr(item, "shape", None))
    else:
        print(batch)


def save_plots(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray, out_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = roc_auc_score(y_true, y_score)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc_value:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Xception ROC curve")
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
    plt.title("Xception precision-recall curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve.png", dpi=200)
    plt.close()

    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title("Xception confusion matrix")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out_dir", default="results/xception_subset5000")
    parser.add_argument("--split", default="val")
    parser.add_argument("--n_val", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--debug_batch", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Xception evaluation ===")
    print(f"Data root : {args.data_root}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Split     : {args.split}")
    print(f"Out dir   : {out_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device    : {device}")

    metadata = load_split_metadata(args.data_root, args.split, args.n_val)
    print(f"Loaded metadata entries: {len(metadata)}")

    if not metadata:
        raise RuntimeError("No metadata loaded. Check dataset paths.")

    ds = AVDeepfake1mPlusPlusImages(
        subset=args.split,
        data_root=args.data_root,
        metadata=metadata,
        use_video_label=True,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = Xception.load_from_checkpoint(args.ckpt, lr=1e-4)
    model.to(device)
    model.eval()

    y_true_all = []
    y_score_all = []

    print("Starting inference...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            if args.debug_batch:
                debug_batch_structure(batch)
                return

            labels = extract_label(batch)

            batch = to_device(batch, device)
            x = extract_input(batch)
            output = model(x)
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
