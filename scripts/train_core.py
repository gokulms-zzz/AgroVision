"""Phase 4 entrypoint: tune, evaluate, explain and save core-suitability models.

Usage:
    .venv-phase1\\Scripts\\python.exe scripts\\train_core.py
    .venv-phase1\\Scripts\\python.exe scripts\\train_core.py --fresh
    .venv-phase1\\Scripts\\python.exe scripts\\train_core.py --config configs\\tuning.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_core import run_training  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "tuning.yaml"),
        help="YAML tuning configuration",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete/recreate each Optuna study instead of resuming it",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only show warnings and errors",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = run_training(args.config, fresh=args.fresh)
    metrics = result["metrics"]
    selected = result["best_overall"]
    print("\nPhase 4 core suitability complete")
    print(f"Selected overall: {selected}")
    print(metrics[["candidate", "test_top1", "test_top3", "test_macro_f1", "test_log_loss", "test_ece"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
