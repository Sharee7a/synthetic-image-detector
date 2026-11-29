from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

from data import LabeledImageDataset, make_transform, validate_split_layout
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "advanced"
DEFAULT_OUTPUT = ROOT / "results"
CORRUPTIONS = ("clean", "jpeg_q70", "jpeg_q40", "resize_96", "blur")


def expected_calibration_error(probabilities, labels, bins=10):
    confidence = np.maximum(probabilities, 1 - probabilities)
    predicted = (probabilities >= 0.5).astype(int)
    errors = []
    for lower in np.linspace(0, 1, bins, endpoint=False):
        upper = lower + 1 / bins
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            accuracy = (predicted[mask] == labels[mask]).mean()
            errors.append(mask.mean() * abs(accuracy - confidence[mask].mean()))
    return float(sum(errors))


def score_model(model, loader, device, temperature):
    model.eval()
    all_logits, labels, groups, paths = [], [], [], []
    with torch.no_grad():
        for images, targets, batch_groups, batch_paths in loader:
            logits = model(images.to(device, non_blocking=True)).cpu() / temperature
            all_logits.append(logits)
            labels.extend(targets.numpy().tolist())
            groups.extend(batch_groups)
            paths.extend(batch_paths)
    logits = torch.cat(all_logits)
    probabilities = torch.softmax(logits, dim=1)[:, 1].numpy()
    labels = np.asarray(labels)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "images": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "expected_calibration_error": expected_calibration_error(probabilities, labels),
        "groups": groups,
        "labels": labels,
        "predictions": predictions,
    }


def main(args):
    data_root = Path(args.data)
    splits = validate_split_layout(data_root)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = build_model(checkpoint["architecture"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    temperature = float(checkpoint["temperature"])
    report = {
        "architecture": checkpoint["architecture"],
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "temperature_fitted_on": "validation",
        "held_out_generators": sorted({r.group for r in splits["test"] if r.label == 1}),
        "results": {},
    }

    for corruption in CORRUPTIONS:
        dataset = LabeledImageDataset(
            splits["test"],
            make_transform(False, corruption=corruption, image_size=checkpoint["image_size"]),
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )
        metrics = score_model(model, loader, device, temperature)
        report["results"][corruption] = {
            key: value for key, value in metrics.items()
            if key not in {"groups", "labels", "predictions"}
        }

        labels = metrics["labels"]
        predictions = metrics["predictions"]
        per_group = {}
        for group in sorted(set(metrics["groups"])):
            mask = np.asarray(metrics["groups"]) == group
            per_group[group] = {
                "images": int(mask.sum()),
                "accuracy": float(accuracy_score(labels[mask], predictions[mask])),
            }
        report["results"][corruption]["accuracy_by_source_or_generator"] = per_group
        print(
            f"{corruption:10s} accuracy={metrics['accuracy']:.3f} "
            f"AUC={metrics['roc_auc']:.3f} Brier={metrics['brier_score']:.3f} "
            f"ECE={metrics['expected_calibration_error']:.3f}"
        )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{checkpoint['architecture']}_robustness.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate unseen-source and image-edit robustness.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
