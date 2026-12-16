# Phase 5 Stage 2 context-prior metrics

Generated: 2026-12-14T14:14:56+00:00

## Setup

- Dataset: `data/processed/context.parquet`, 34,903 district-year-season rows, 652 districts, 1997-2015.
- Target: canonical `dominant_crop` from raw D. `context.parquet` intentionally has no crop outcome; the label is joined only for supervision.
- Features: latitude, longitude, elevation, all 0-5 cm and 0-30 cm soil columns, seasonal and annual climate, and season (one-hot). No district/state identifier, year, area, share or yield is an input.
- Rare labels: crops with fewer than 30 rows are grouped into `Other` (23 crops, 229 rows). Final label space: 39 classes.
- Split (a): 5-fold GroupKFold by `district_key`. Every test row belongs to a district absent from its training fold.
- Split (b): train 1997-2010 (27,730 rows), test 2011-2015 (7,173 rows). No random row split is used anywhere.
- Baseline: most common training crop for the same district+season; unseen districts fall back to that season's mode, then the global mode.
- Selection: grouped out-of-fold log-loss only. The temporal test years were not used to select the model.

## Metrics

### Unseen districts - GroupKFold

| candidate | top-1 | top-3 | macro-F1 | log-loss | ECE | Δ top-1 vs baseline | Δ log-loss vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| District+season mode baseline | 0.5005 | 0.6855 | 0.0486 | 1.9770 | 0.0964 | +0.0000 | +0.0000 |
| LightGBM | 0.7115 | 0.8855 | 0.4357 | 1.6997 | 0.1986 | +0.2110 | -0.2773 |
| Random Forest | 0.7137 | 0.9045 | 0.4337 | 1.0714 | 0.0738 | +0.2132 | -0.9055 |
| Logistic Regression | 0.6352 | 0.8490 | 0.3278 | 1.2483 | 0.0136 | +0.1347 | -0.7286 |
| **Soft-voting ensemble** | 0.7177 | 0.8969 | 0.4430 | 0.9634 | 0.0283 | +0.2173 | -1.0135 |

Rows in this table are out-of-fold predictions over all 34,903 rows. The baseline has no learned physical features; it is a district+season frequency prior.

### Temporal holdout - 2011-2015

| candidate | top-1 | top-3 | macro-F1 | log-loss | ECE | Δ top-1 vs baseline | Δ log-loss vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| District+season mode baseline | 0.7486 | 0.9070 | 0.5000 | 1.0431 | 0.1466 | +0.0000 | +0.0000 |
| LightGBM | 0.7506 | 0.9092 | 0.4947 | 1.6956 | 0.1915 | +0.0020 | +0.6525 |
| Random Forest | 0.7569 | 0.9217 | 0.4980 | 1.4247 | 0.0492 | +0.0082 | +0.3816 |
| Logistic Regression | 0.6540 | 0.8510 | 0.3394 | 1.2455 | 0.0165 | -0.0947 | +0.2024 |
| **Soft-voting ensemble** | 0.7521 | 0.9113 | 0.4927 | 0.9035 | 0.0389 | +0.0035 | -0.1396 |

The temporal table is a one-shot stress test: each model was trained only on 1997-2010. The saved artifact is refit on all labelled rows and is not the temporal model.

## Baseline comparison

- Grouped CV: selected **Soft-voting ensemble** top-1 0.7177 vs baseline 0.5005 (+0.2173); log-loss 0.9634 vs 1.9770 (-1.0135).
- Temporal: selected **Soft-voting ensemble** top-1 0.7521 vs baseline 0.7486 (+0.0035); log-loss 0.9035 vs 1.0431 (-0.1396).

## Artifact

- `models/context_model.joblib` (256.2 MB), trained on all 34,903 labelled rows.
- Model card section: `context_prior`.

## Honesty note

This is a district-panel model of the recorded dominant crop, not a field trial and not evidence of the best crop to plant. D's dominant_crop is an aggregate of district area shares; Phase 3 deliberately removed it from context.parquet, and Phase 5 joins it only as the supervised label. The model receives physical context (coordinates, elevation, all 0-5/0-30 cm soil columns, seasonal and annual climate, season) and never receives the district key, year, state/district names, dominant share, yield or area. Unseen-district scores come from GroupKFold and the temporal scores come from training on 1997-2010 and testing once on 2011-2015; no random row split was used. The temporal test years do not participate in selection. Crops with fewer than 30 rows are grouped into Other to keep a stable label space. The baseline is the most common training crop for the same district+season, falling back to that season's mode for unseen districts and then to the global mode. These metrics measure agreement with recorded district cropping patterns and can be confounded by reporting practice, irrigation and market access. Stage 3 economics is synthetic and relative only; no absolute currency value is exported.
