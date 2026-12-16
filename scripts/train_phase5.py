"""Phase 5 entrypoint: Stage 2 context prior + Stage 3 relative economics.

Usage:
    python scripts/train_phase5.py
    python scripts/train_phase5.py --config configs/phase5.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_context import run_context_training  # noqa: E402
from src.models.train_econ import run_econ_training  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "phase5.yaml"),
        help="Phase 5 YAML configuration",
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

    context_result = run_context_training(args.config)
    econ_result = run_econ_training(args.config)

    print("\nPhase 5 context prior and relative economics complete")
    print(f"Selected context model: {context_result['selected_model']}")
    metrics = context_result["metrics"]
    print(
        metrics[
            [
                "protocol",
                "candidate",
                "top1",
                "top3",
                "macro_f1",
                "log_loss",
                "top1_delta_vs_baseline",
                "log_loss_delta_vs_baseline",
            ]
        ].to_string(index=False)
    )
    summary = econ_result["summary"]
    yield_result = econ_result["yield_model"]
    print(
        f"\nEconomics table: {summary['rows']} rows, "
        f"{summary['crops']} crops, {summary['states']} states, "
        f"{summary['all_india_rows']} all-India fallback rows"
    )
    print(
        f"Yield model: {yield_result['status']} "
        f"(R2={yield_result['metrics'].get('r2', float('nan')):.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
