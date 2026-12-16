"""Offline trainer for the legacy v1 AgroVision models.

Usage (from the project root)::

    .venv-phase1\\Scripts\\python.exe scripts\\train.py

Writes the five joblib model artifacts, ``models/model_card.json``, and the
judges' ``reports/legacy_metrics.json``.  The Streamlit app then loads these
files instead of refitting at boot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.artifacts import save_legacy_artifacts  # noqa: E402
from src.models.train_legacy import train_legacy_models  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse optional path overrides (defaults are project-relative)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "Crop_recommendation.csv",
        help="Path to the legacy Kaggle CSV.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Directory for joblib model artifacts.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=PROJECT_ROOT / "reports" / "legacy_metrics.json",
        help="Path for the judges' metrics JSON.",
    )
    parser.add_argument(
        "--model-card",
        type=Path,
        default=PROJECT_ROOT / "models" / "model_card.json",
        help="Path for the model card JSON.",
    )
    return parser.parse_args()


def main() -> int:
    """Train, persist, and print a short summary."""
    args = parse_args()
    data_path = args.data.resolve()
    models_dir = args.models_dir.resolve()
    metrics_path = args.metrics.resolve()
    model_card_path = args.model_card.resolve()

    print(f"Training legacy v1 models from {data_path} ...")
    bundle = train_legacy_models(data_path)

    print("\nHeld-out test accuracy:")
    for row in bundle["model_scores"].to_dict(orient="records"):
        print(f"  {row['Model']:<15} {row['Test accuracy (%)']:.2f}%")
    print(f"Best KNN K: {bundle['best_k']}")
    print(f"Split: {bundle['training_rows']} train / {bundle['testing_rows']} test")

    model_card = save_legacy_artifacts(
        bundle=bundle,
        data_path=data_path,
        models_dir=models_dir,
        metrics_path=metrics_path,
        model_card_path=model_card_path,
    )

    print(f"\nSaved model artifacts: {models_dir}")
    print(f"Saved judges' metrics: {metrics_path}")
    print(f"Saved model card: {model_card_path}")
    print(f"Model card generated at: {model_card['generated_at_utc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
