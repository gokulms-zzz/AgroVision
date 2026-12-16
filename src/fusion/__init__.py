"""Phase 6 crop-recommendation fusion layer.

The package is deliberately independent of the Streamlit UI.  ``recommend``
combines the Phase 4 core-suitability model, the Phase 5 district-context
prior and the Stage 3 relative-economics table behind one API, and keeps every
absolute-currency value out of the response.
"""

from src.fusion.recommend import (  # noqa: F401
    DEFAULT_CONFIG,
    build_crop_ranges,
    build_season_map,
    fertilizer_advice,
    load_fusion_config,
    lookup_fusion_economics,
    parameter_fit_reasons,
    recommend,
)
