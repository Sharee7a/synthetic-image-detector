from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
API_URL = (
    "https://huggingface.co/api/datasets/batgre/CIFAKE/tree/main/"
    "CIFAKE/test/{label}?recursive=false&expand=false&limit={limit}"
)
IMAGE_URL = "https://huggingface.co/datasets/batgre/CIFAKE/resolve/main/{path}?download=true"
USER_AGENT = "SyntheticImageLab/1.0"


def get_json(url: str):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def download_image(source_path: str, destination: Path) -> int:
    url = IMAGE_URL.format(path=quote(source_path, safe="/"))
    request = Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                image_bytes = response.read()
            if len(image_bytes) < 100:
                raise RuntimeError(f"Downloaded file was unexpectedly small: {source_path}")
            destination.write_bytes(image_bytes)
            return len(image_bytes)
        except (HTTPError, URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)

    raise RuntimeError(f"Could not download {source_path}")


def download_sample(count: int = 100, output_dir: Path = ROOT / "data"):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "sample_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "dataset": "CIFAKE",
            "source": "https://huggingface.co/datasets/batgre/CIFAKE",
            "upstream": "https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images",
            "split": "test",
            "requested_per_class": count,
            "license": "MIT (as stated by the dataset authors)",
            "files": [],
        }

    for source_label, folder in (("REAL", "real"), ("FAKE", "synthetic")):
        destination_dir = output_dir / folder
        destination_dir.mkdir(parents=True, exist_ok=True)
        listing_url = API_URL.format(label=source_label, limit=count * 3)
        images = [
            entry for entry in get_json(listing_url)
            if entry.get("type") == "file"
            and entry.get("path", "").lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if len(images) < count:
            raise RuntimeError(
                f"The dataset listed {len(images)} {source_label} images; "
                f"{count} were requested."
            )

        for index, image in enumerate(images[:count]):
            source_path = image["path"]
            suffix = Path(source_path).suffix.lower()
            filename = f"cifake_{folder}_{index:04d}{suffix}"
            destination = destination_dir / filename

            if destination.exists():
                size = destination.stat().st_size
            else:
                size = download_image(source_path, destination)

            relative_path = str(destination.relative_to(output_dir)).replace("\\", "/")
            record = {
                "file": relative_path,
                "source_path": source_path,
                "bytes": size,
            }
            manifest["files"] = [
                item for item in manifest["files"] if item.get("file") != relative_path
            ]
            manifest["files"].append(record)

        print(f"{folder}: ready ({count} images)")

    manifest["requested_per_class"] = count
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Source manifest: {manifest_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download a small starter sample from the CIFAKE dataset."
    )
    parser.add_argument(
        "--count", type=int, default=100, help="Number of images to download per class."
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if args.count < 8:
        raise SystemExit("Use at least 8 images per class so the trainer can make a holdout.")
    download_sample(args.count, args.out)
