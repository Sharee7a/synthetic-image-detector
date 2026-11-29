from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int
    group: str


class ImageCorruption:
    """Apply a named image change before the evaluation transform."""
    def __init__(self, name: str | None):
        self.name = name

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.name is None or self.name == "clean":
            return image
        if self.name.startswith("jpeg_q"):
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=int(self.name.removeprefix("jpeg_q")))
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                return compressed.convert("RGB")
        if self.name == "resize_96":
            small = image.resize((96, 96), Image.Resampling.BICUBIC)
            return small.resize((256, 256), Image.Resampling.BICUBIC)
        if self.name == "blur":
            return image.filter(ImageFilter.GaussianBlur(radius=1.5))
        raise ValueError(f"Unknown image corruption: {self.name}")


def records_for_split(split_dir: Path) -> list[ImageRecord]:
    """Read images from real/<source>/ and synthetic/<generator>/ folders."""
    records = []
    for label, class_name in enumerate(("real", "synthetic")):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise ValueError(f"Missing class directory: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative = path.relative_to(class_dir)
            if len(relative.parts) < 2:
                raise ValueError(f"Put images in source subfolders under {class_dir}.")
            records.append(ImageRecord(path, label, f"{class_name}/{relative.parts[0]}"))
    if {record.label for record in records} != {0, 1}:
        raise ValueError(f"Both classes need images under {split_dir}.")
    return records


def validate_split_layout(data_root: Path) -> dict[str, list[ImageRecord]]:
    """Prevent real sources and synthetic generators from crossing data splits."""
    splits = {name: records_for_split(data_root / name)
              for name in ("train", "validation", "test")}
    sources = {
        split: {label: {record.group for record in records if record.label == label}
                for label in (0, 1)}
        for split, records in splits.items()
    }
    for label, name in ((0, "real"), (1, "synthetic")):
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap = sources[first][label] & sources[second][label]
            if overlap:
                raise ValueError(f"{name} sources overlap between {first} and {second}: {sorted(overlap)}")
    if len(sources["train"][1]) < 2:
        raise ValueError("Training needs at least two synthetic-generator folders.")
    if not sources["validation"][1] or not sources["test"][1]:
        raise ValueError("Validation and test each need a held-out generator.")
    return splits


def make_transform(training: bool, corruption: str | None = None, image_size: int = 224):
    if training:
        image_ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        ]
    else:
        image_ops = [transforms.Resize(256), transforms.CenterCrop(image_size)]
    return transforms.Compose([
        ImageCorruption(corruption), *image_ops, transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class LabeledImageDataset(Dataset):
    def __init__(self, records: list[ImageRecord], transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, record.label, record.group, str(record.path)
