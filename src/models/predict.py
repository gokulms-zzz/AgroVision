"""Inference helpers for the legacy v1 model bundle.

All top-3 logic that used to live in ``app.py`` is centralised here so the UI
only needs to call one function and store its result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def predict_crops(bundle: dict, input_row: pd.DataFrame) -> dict:
    """Run all four v1 models and rank the Random Forest probabilities.

    Returns the same values the original UI stored in session state:
    ``top_indices``, ``probabilities``, ``crop_names``, and one predicted crop
    from each model.  The caller supplies ``input_values`` and ``result_id``.
    """
    random_forest = bundle["random_forest"]
    scaler = bundle["scaler"]

    probabilities = random_forest.predict_proba(input_row)[0]
    crop_names = random_forest.classes_
    top_indices = np.argsort(probabilities)[::-1][:3]

    scaled_input = scaler.transform(input_row)

    return {
        "top_indices": top_indices,
        "probabilities": probabilities,
        "crop_names": crop_names,
        "dt_crop": str(bundle["decision_tree"].predict(input_row)[0]),
        "knn_crop": str(bundle["knn"].predict(scaled_input)[0]),
        "svm_crop": str(bundle["svm"].predict(scaled_input)[0]),
        "rf_crop": str(random_forest.predict(input_row)[0]),
    }
