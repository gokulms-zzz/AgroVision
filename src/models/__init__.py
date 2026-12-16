"""Model-layer package for AgroVision.

Heavy training code lives in ``train_legacy``, ``train_core``,
``train_context`` and ``train_econ`` and is imported lazily, so loading an
existing model bundle does not pull in extra training machinery before it is
needed.  Phase 4 adds the core-suitability layer; Phase 5 adds the Stage 2
district-context prior and Stage 3 relative-economics table.  The Streamlit app
still uses the legacy Phase 2 bundle.
"""
