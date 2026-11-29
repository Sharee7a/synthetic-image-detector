from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector import FEATURE_NAMES, extract_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACT = ROOT / "artifacts" / "detector.joblib"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_dataset(data_dir: Path):
    """Read labeled images and keep their source folder names for grouped splits."""
    features = []
    labels = []
    groups = []
    sources = []

    for label, class_name in enumerate(("real", "synthetic")):
        class_dir = data_dir / class_name
        image_paths = sorted(
            path for path in class_dir.rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for path in image_paths:
            try:
                with Image.open(path) as image:
                    features.append(extract_features(image))
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                print(f"Skipping {path}: {exc}")
                continue

            relative_parent = path.parent.relative_to(class_dir)
            group = relative_parent.parts[0] if relative_parent.parts else path.stem
            labels.append(label)
            groups.append(group)
            sources.append(str(path.relative_to(data_dir)))

    if not features:
        raise SystemExit(
            f"No readable images found under {data_dir / 'real'} or {data_dir / 'synthetic'}."
        )

    return (
        np.stack(features),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups),
        sources,
    )


def make_split(X, y, groups, seed: int, group_split: bool):
    """Return train and holdout arrays, keeping source folders together if requested."""
    if not group_split:
        return train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=seed
        )

    train_indices = []
    test_indices = []
    for label in (0, 1):
        class_indices = np.flatnonzero(y == label)
        if len(np.unique(groups[class_indices])) < 2:
            raise SystemExit(
                "Grouped split needs at least two source subfolders in each class."
            )

        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=seed
        )
        train_part, test_part = next(
            splitter.split(X[class_indices], y[class_indices], groups[class_indices])
        )
        train_indices.extend(class_indices[train_part])
        test_indices.extend(class_indices[test_part])

    train_indices = np.asarray(train_indices)
    test_indices = np.asarray(test_indices)
    return (
        X[train_indices], X[test_indices],
        y[train_indices], y[test_indices],
        train_indices, test_indices,
    )


def train(
    data_dir: Path = DATA,
    output: Path = ARTIFACT,
    seed: int = 42,
    group_split: bool = False,
):
    X, y, groups, sources = load_dataset(data_dir)
    counts = np.bincount(y, minlength=2)
    if min(counts) < 8:
        raise SystemExit(
            f"Need at least 8 images per class; found real={counts[0]}, "
            f"synthetic={counts[1]}."
        )

    split = make_split(X, y, groups, seed, group_split)
    X_train, X_test, y_train, y_test = split[:4]
    train_indices, test_indices = split[4:] if group_split else (None, None)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= 0.5).astype(int)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "classes": ["real", "synthetic"],
            "seed": seed,
            "split": "group" if group_split else "random",
            "train_sources": [sources[i] for i in train_indices] if group_split else [],
            "test_sources": [sources[i] for i in test_indices] if group_split else [],
        },
        output,
    )

    print(f"Saved model to {output}")
    print(
        f"Images: {counts[0]} real, {counts[1]} synthetic "
        f"({len(y_train)} train, {len(y_test)} holdout)"
    )
    print(f"Holdout accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"Holdout ROC AUC: {roc_auc_score(y_test, scores):.3f}")
    print("Confusion matrix (true rows; real, synthetic):")
    print(confusion_matrix(y_test, predictions))
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["real", "synthetic"],
            zero_division=0,
        )
    )
    if not group_split:
        print("A random split may overstate performance when images share a source.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the synthetic-image baseline on labeled image folders."
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-split",
        action="store_true",
        help="Keep each immediate source folder entirely in train or holdout.",
    )
    args = parser.parse_args()
    train(args.data, args.output, args.seed, args.group_split)
