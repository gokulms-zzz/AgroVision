"""Phase 1 baseline snapshot and Streamlit smoke tests.

The snapshot locks the *current* behaviour of the four v1 models before the
multi-dataset architecture is introduced.  It is intentionally a regression
guard, not a target metric: re-running it should reproduce the same held-out
accuracies and Random Forest top-3 rankings.

Regenerate the committed snapshot deliberately with::

    .venv-phase1\\Scripts\\python.exe tests\\test_baseline.py --update
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
SNAPSHOT_PATH = Path(__file__).with_name("baseline_snapshot.json")

# ``import app`` executes the Streamlit page in bare mode; those context
# warnings are expected and would otherwise drown the pytest output.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
logging.getLogger("streamlit").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", message=r".*st\.components\.v1\.html.*")

# Five fixed, in-range rows taken from the shipped Kaggle CSV (one per crop).
# They exercise different soil/climate regimes; values are rounded to 6 dp.
SAMPLES: list[dict[str, Any]] = [
    {
        "name": "rice_typical",
        "values": {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "temperature": 20.879744,
            "humidity": 82.002744,
            "ph": 6.502985,
            "rainfall": 202.935536,
        },
    },
    {
        "name": "maize_typical",
        "values": {
            "N": 71.0,
            "P": 54.0,
            "K": 16.0,
            "temperature": 22.6136,
            "humidity": 63.690706,
            "ph": 5.749914,
            "rainfall": 87.759539,
        },
    },
    {
        "name": "chickpea_typical",
        "values": {
            "N": 40.0,
            "P": 72.0,
            "K": 77.0,
            "temperature": 17.024985,
            "humidity": 16.988612,
            "ph": 7.485996,
            "rainfall": 88.551231,
        },
    },
    {
        "name": "coffee_typical",
        "values": {
            "N": 91.0,
            "P": 21.0,
            "K": 26.0,
            "temperature": 26.33378,
            "humidity": 57.3647,
            "ph": 7.261314,
            "rainfall": 191.654941,
        },
    },
    {
        "name": "apple_typical",
        "values": {
            "N": 24.0,
            "P": 128.0,
            "K": 196.0,
            "temperature": 22.750888,
            "humidity": 90.694892,
            "ph": 5.521467,
            "rainfall": 110.431786,
        },
    },
]

MODEL_ACCURACY_KEYS: dict[str, str] = {
    "Decision Tree": "dt_accuracy",
    "KNN": "knn_accuracy",
    "SVM": "svm_accuracy",
    "Random Forest": "rf_accuracy",
}


def _import_app_module():
    """Import ``app.py`` once; module import loads the saved v1 models."""
    import app as app_module

    return app_module


def build_snapshot(app_module) -> dict[str, Any]:
    """Build a JSON-serialisable snapshot from the live app bundle."""
    bundle = app_module.bundle
    features = list(app_module.FEATURES)
    random_forest = bundle["random_forest"]
    classes = random_forest.classes_

    accuracies = {
        model_name: round(float(bundle[bundle_key]), 8)
        for model_name, bundle_key in MODEL_ACCURACY_KEYS.items()
    }

    samples: list[dict[str, Any]] = []
    for sample in SAMPLES:
        input_frame = pd.DataFrame([sample["values"]], columns=features)
        probabilities = random_forest.predict_proba(input_frame)[0]
        top_indices = np.argsort(probabilities)[::-1][:3]
        samples.append(
            {
                "name": sample["name"],
                "input": sample["values"],
                "top3": [
                    {
                        "crop": str(classes[index]),
                        "probability": round(float(probabilities[index]), 8),
                    }
                    for index in top_indices
                ],
            }
        )

    return {
        "source": "app.py + Crop_recommendation.csv",
        "random_state": 42,
        "test_size": 0.2,
        "best_k": int(bundle["best_k"]),
        "training_rows": int(bundle["training_rows"]),
        "testing_rows": int(bundle["testing_rows"]),
        "test_accuracies": accuracies,
        "samples": samples,
    }


@pytest.fixture(scope="module")
def app_module():
    """Load the app once for all snapshot assertions in this module."""
    return _import_app_module()


def test_app_module_imports(app_module) -> None:
    """The legacy app must still import and expose its trained bundle."""
    assert app_module.FEATURES == [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    ]
    assert isinstance(app_module.bundle, dict)
    assert app_module.bundle["training_rows"] > 0
    assert app_module.bundle["testing_rows"] > 0


def test_model_accuracies_match_snapshot(app_module) -> None:
    """The four v1 test accuracies must not drift from the Phase 1 baseline."""
    baseline = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    current = build_snapshot(app_module)

    assert current["best_k"] == baseline["best_k"]
    assert current["training_rows"] == baseline["training_rows"]
    assert current["testing_rows"] == baseline["testing_rows"]

    for model_name in MODEL_ACCURACY_KEYS:
        assert current["test_accuracies"][model_name] == pytest.approx(
            baseline["test_accuracies"][model_name], abs=1e-6
        )


def test_top3_predictions_match_snapshot(app_module) -> None:
    """Random Forest top-3 crops and probabilities must stay stable."""
    baseline = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    current = build_snapshot(app_module)

    assert len(current["samples"]) == len(baseline["samples"]) == 5
    for current_sample, baseline_sample in zip(
        current["samples"], baseline["samples"], strict=True
    ):
        assert current_sample["name"] == baseline_sample["name"]
        assert current_sample["input"] == baseline_sample["input"]
        assert len(current_sample["top3"]) == 3

        for current_item, baseline_item in zip(
            current_sample["top3"], baseline_sample["top3"], strict=True
        ):
            assert current_item["crop"] == baseline_item["crop"]
            assert current_item["probability"] == pytest.approx(
                baseline_item["probability"], abs=1e-6
            )


def test_apptest_main_page_loads_without_exceptions() -> None:
    """Streamlit's AppTest must render the full main page (all three tabs)."""
    app_test = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app_test.run()

    assert not app_test.exception, [error.value for error in app_test.exception]
    assert len(app_test.tabs) == 3
    assert len(app_test.slider) == 7
    assert len(app_test.number_input) == 7


if __name__ == "__main__":
    if "--update" not in sys.argv:
        raise SystemExit(
            "Refusing to overwrite the baseline. Re-run with --update when the "
            "model or dataset change is intentional."
        )

    module = _import_app_module()
    SNAPSHOT_PATH.write_text(
        json.dumps(build_snapshot(module), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote baseline snapshot: {SNAPSHOT_PATH}")
