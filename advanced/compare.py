from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(args):
    paths = [Path(args.vit), Path(args.frequency)]
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    print(f"{'Model':14} {'Split':12} {'Acc':>8} {'Bal.Acc':>8} {'AUC':>8} {'Brier':>8} {'ECE':>8}")
    for report in reports:
        for split, metrics in report["results"].items():
            print(
                f"{report['architecture']:14} {split:12} "
                f"{metrics['accuracy']:8.3f} {metrics['balanced_accuracy']:8.3f} "
                f"{metrics['roc_auc']:8.3f} {metrics['brier_score']:8.3f} "
                f"{metrics['expected_calibration_error']:8.3f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare ViT and frequency-model robustness reports.")
    parser.add_argument("--vit", required=True, help="Path to vit_robustness.json")
    parser.add_argument("--frequency", required=True, help="Path to frequency_robustness.json")
    main(parser.parse_args())
