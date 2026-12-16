"""Phase 6 entrypoint: tune, evaluate and document the fusion recommender.

Usage:
    python scripts/evaluate_fusion.py
    python scripts/evaluate_fusion.py --no-cache

Tuning uses D's 2009-2010 temporal validation slice with a context prior
trained through 2008.  The ablation uses the 2011-2015 test slice with a
context prior trained through 2010.  No random row split is used.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.evaluate import run_evaluation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only show warnings and errors",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Refit temporal context priors instead of reusing cached ones",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    summary = run_evaluation(use_cache=not args.no_cache)
    selected = summary["selected"]
    weights = selected["weights"]

    print("\nPhase 6 fusion tuning/evaluation complete")
    print(
        f"Selected weights: core={weights['core']:.3f} "
        f"context={weights['context']:.3f} econ={weights['econ']:.3f} "
        f"lambda_risk={selected['lambda_risk']:.2f}"
    )
    print(f"Grid size: {summary['grid_size']} combinations")
    print(f"Candidates: {summary['candidate_count']}")

    print("\nAblation (D temporal test 2011-2015)")
    print(
        f"{'configuration':<32} {'top1':>7} {'top3':>7} {'mrr':>7} "
        f"{'filtered':>9} {'rows':>7}"
    )
    for name, row in summary["ablation"].items():

        def _fmt(key: str) -> str:
            value = row.get(key)
            return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"

        print(
            f"{name:<32} {_fmt('top1'):>7} {_fmt('top3'):>7} "
            f"{_fmt('mrr'):>7} {row.get('true_filtered', 0):>9} "
            f"{row.get('rows', 0):>7}"
        )

    sanity = summary["sanity_summary"]
    print(
        f"\nSanity cases: {sanity['top3_pass']}/{sanity['count']} top-3 pass, "
        f"{sanity['top1_pass']}/{sanity['count']} top-1 pass"
    )
    print(f"Partial-input cases: {summary['partial_cases']}")
    print("\nReports: reports/system_eval.md, reports/fusion_metrics.json")
    print("Config: configs/fusion.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
