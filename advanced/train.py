from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from data import LabeledImageDataset, make_transform, validate_split_layout
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "advanced"
DEFAULT_OUTPUT = ROOT / "artifacts"


def collect_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for images, targets, _, _ in loader:
            logits.append(model(images.to(device, non_blocking=True)).cpu())
            labels.append(targets)
    return torch.cat(logits), torch.cat(labels)


def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler):
    model.train()
    total_loss = 0.0
    for images, labels, _, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = loss_fn(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


def fit_temperature(logits, labels):
    """Fit a temperature on validation data without inspecting the test set."""
    candidates = torch.logspace(-1, 1, steps=101)
    losses = [nn.functional.cross_entropy(logits / value, labels).item() for value in candidates]
    return float(candidates[int(np.argmin(losses))])


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    splits = validate_split_layout(Path(args.data))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")
    train_data = LabeledImageDataset(splits["train"], make_transform(True, image_size=args.image_size))
    val_data = LabeledImageDataset(splits["validation"], make_transform(False, image_size=args.image_size))
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_auc, best_state, stale_epochs = -1.0, None, 0

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        logits, labels = collect_logits(model, val_loader, device)
        scores = torch.softmax(logits, dim=1)[:, 1].numpy()
        accuracy = accuracy_score(labels.numpy(), scores >= 0.5)
        auc = roc_auc_score(labels.numpy(), scores)
        print(f"Epoch {epoch:02d}: loss={loss:.4f}  val_accuracy={accuracy:.3f}  val_auc={auc:.3f}")
        if auc > best_auc:
            best_auc = auc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Stopping after validation AUC stopped improving.")
                break

    model.load_state_dict(best_state)
    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"advanced_{args.arch}.pt"
    torch.save({
        "architecture": args.arch,
        "state_dict": best_state,
        "temperature": temperature,
        "image_size": args.image_size,
        "seed": args.seed,
        "best_validation_auc": best_auc,
        "train_sources": sorted({record.group for record in splits["train"]}),
        "validation_sources": sorted({record.group for record in splits["validation"]}),
        "test_sources": sorted({record.group for record in splits["test"]}),
    }, checkpoint)
    print(f"Saved {checkpoint} (validation-fitted temperature {temperature:.2f})")
    print("The test split was not used for training or calibration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an image-origin research model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--arch", choices=("vit", "frequency"), required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Use CPU even when CUDA is available.")
    main(parser.parse_args())
