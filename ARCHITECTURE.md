# AgroVision Architecture - Phase 7 Fusion Dashboard

Status: **v1 UI + Phase 2 legacy model + Phase 3 harmonised data + Phase 4
core-suitability layer + Phase 5 Stage 2/3 offline layers + Phase 6 fusion
recommender + Phase 7 fusion dashboard.** The Streamlit page now serves the
Phase 6 fusion API end to end: podium, explanations, district autofill,
assumed-input badges, history, five-language UI, voice guide with district and
season questions, and the judges' Model Insights tab reading saved metrics.

The target three-stage architecture remains:

1. **Suitability** - which crops fit the soil and climate?
2. **District prior** - what does the selected district/season normally look
   like, and how much should that adjust the suitability result?
3. **Relative economics** - among suitable crops, which look better or worse
   per hectare, with explicit risk and comparability caveats?

Phase 4 implements and evaluates Stage 1. Phase 5 implements Stage 2 and Stage 3
as separate offline models/tables. Phase 6 composes all three into one
recommendation API with explanations, fertilizer guidance and a temporal
ablation. Phase 7 rewires the Streamlit page to that API.

## Runtime entrypoint

```bash
python -m streamlit run app.py
```

`app.py` renders the page and delegates model work to `app_fusion_data.py` and
`src/`. It serves the Phase 6 fusion API over cached assets from `models/` and
`data/processed/`; the legacy Phase 2 bundle is loaded only for the baseline
snapshot tests.

## Repository map

| Path | Role |
| --- | --- |
| `app.py` | Page setup, UI, tabs, charts, voice flow; serves the Phase 6 fusion API through `app_fusion_data` |
| `app_fusion_data.py` | Phase 7 cached fusion asset loaders, district averages, history model and autofill fields |
| `ui/fusion_panels.py` | Phase 7 HTML panels for stage scores, rule fit, SHAP, fertilizer advice and assumed inputs |
| `i18n_phase7.py` | Phase 7 translation strings and 65 additional crop names |
| `src/models/schema.py` | Legacy feature order, target, seed and KNN constants |
| `src/models/data.py` | K loading, validation and cleaning |
| `src/models/evaluate.py` | Accuracy, confusion matrices, KNN tuning, importance |
| `src/models/train_legacy.py` | Fits the four legacy models |
| `src/models/artifacts.py` | Joblib/JSON persistence and missing-artifact fallback |
| `src/models/predict.py` | Legacy four-model inference and Random Forest top-3 |
| `src/models/core_schema.py` | Phase 4 feature sets, aliases, artifact names and leakage guard |
| `src/models/core_pipeline.py` | Preprocessing, nine estimators, Optuna spaces, calibration and ensembles |
| `src/models/core_metrics.py` | Top-k, macro-F1, log-loss, ECE, timing and artifact size |
| `src/models/train_core.py` | Split, search, calibration, selection, test-once evaluation and reports |
| `src/models/predict_core.py` | Lazy `predict_proba` / `predict_top_k` API for saved core artifacts |
| `scripts/train_core.py` | Phase 4 training CLI (`--fresh`, `--config`, `--quiet`) |
| `src/models/context_schema.py` | Stage 2 feature contract, forbidden identifiers/outcomes and aliases |
| `src/models/context_pipeline.py` | Stage 2 pipelines, district+season baseline and aligned metrics |
| `src/models/train_context.py` | GroupKFold + temporal evaluation, selection, artifact and reports |
| `src/models/predict_context.py` | Lazy Stage 2 `predict_proba` / `predict_top_k` API |
| `src/models/econ_schema.py` | Stage 3 relative-only columns, bands and currency-output guard |
| `src/models/econ_table.py` | Crop x state x season table, all-India fallback and lookup/ranking |
| `src/models/train_econ.py` | Stage 3 build, optional yield-regressor gate and reports |
| `scripts/train_phase5.py` | Phase 5 Stage 2 + Stage 3 training CLI |
| `configs/phase5.yaml` | Stage 2 splits/models, Stage 3 bands/fallbacks and yield gate |
| `src/fusion/recommend.py` | Phase 6 input filling, weighted fusion, season filter, reasons, fertilizer advice and per-algorithm top-3 |
| `src/fusion/evaluate.py` | Phase 6 temporal tuning, ablation, partial-input and sanity evaluation |
| `scripts/evaluate_fusion.py` | Phase 6 tuning/evaluation CLI |
| `configs/fusion.yaml` | Selected fusion weights, lambda, tuning protocol and test ablation |
| `tests/test_fusion.py` | Phase 6 fusion, explanation, fertilizer, economics and report contracts |
| `src/data/schema.py` | Phase 3 canonical features, leakage rules and column contracts |
| `src/data/aliases.py` | Alias-table loading, validation and crop canonicalisation |
| `src/data/audit.py` | Generated K/B/C/D and cross-dataset Markdown audits |
| `src/data/build.py` | Builds core, context, econ and district-profile tables |
| `scripts/prepare_data.py` | Phase 3 audit + processed-data entrypoint |
| `configs/crop_aliases.csv` | One canonical row per source crop name |
| `configs/schema_map.yaml` | Human-readable units, compatibility, leakage and grain contract |
| `configs/tuning.yaml` | Phase 4 split, trial budgets, feature sets, calibration and figures |
| `data/processed/core.parquet` | K+B suitability rows, canonical labels and explicit flags |
| `data/processed/context.parquet` | D district/climate/soil context without leakage |
| `data/processed/econ.parquet` | C crop/state/season relative economics and ranks |
| `data/processed/district_profile.parquet` | D district/season profile plus labelled N/P/K priors |
| `data/processed/econ_rows.parquet` | Row-level C trace for the economics aggregate |
| `models/core_best_single.joblib` | Best tuned single pipeline, refit on train+validation |
| `models/core_best_ensemble.joblib` | Best soft-voting or stacking pipeline, refit on train+validation |
| `models/context_model.joblib` | Stage 2 model selected by grouped CV, refit on all labelled rows |
| `models/econ_table.parquet` | Stage 3 relative profit/risk percentiles, counts and bands |
| `models/model_card.json` | Legacy card plus `core_suitability`, `context_prior` and `relative_economics` |
| `reports/core_metrics.csv` | Per-model validation/test metrics, timing and artifact size |
| `reports/core_metrics.md` | Human-readable Phase 4 report and honesty note |
| `reports/core_robustness.csv` | Feature-removal and input-noise degradation |
| `reports/core_kaggle_subset.json` | K-only 22-crop comparison with the old app |
| `reports/core_*.png` | Confusions, per-crop F1, calibration, learning curves, importance, SHAP |
| `reports/context_metrics.csv` | Stage 2 baseline/model metrics for grouped CV and temporal holdout |
| `reports/context_metrics.md` | Human-readable Stage 2 baseline comparison and honesty note |
| `reports/econ_metrics.json` | Stage 3 table summary, yield gate and output policy |
| `reports/econ_metrics.md` | Human-readable Stage 3 report and honesty note |
| `reports/system_eval.md` | Phase 6 ablation, partial-input behaviour, ten sanity cases and explanation example |
| `reports/fusion_metrics.json` | Phase 6 machine-readable tuning, ablation and sanity results |
| `reports/audit_*.md` | Reproducible data-quality and merge-decision reports |
| `reports/data_manifest.json` | Output shapes, sizes, hashes and Phase 3 decisions |
| `tests/test_data_pipeline.py` | Phase 3 data-contract and leakage regression tests |
| `tests/test_core_model.py` | Phase 4 artifacts, inference, metrics and honesty contracts |
| `tests/test_context_model.py` | Phase 5 Stage 2 splits, baseline, artifact and report contracts |
| `tests/test_econ_model.py` | Phase 5 Stage 3 table, fallbacks, currency guard and yield gate |
| `tests/test_fusion.py` | Phase 6 fusion, explanation, fertilizer, economics and report contracts |
| `tests/test_phase7.py` | Phase 7 AppTest suite: fusion podium, autofill badges, languages, insights, voice and history |

## Source roles and compatibility decisions

| Source | Rows | Role | Decision |
| --- | ---: | --- | --- |
| K (`Crop_recommendation.csv`) | 2,200 | Kaggle baseline, 22 crops | Included in `core`; rainfall available |
| B (`Crop recommendation dataset.csv`) | 57,000 | Broad suitability table, 57 crops | Included in `core`; no rainfall column |
| C (`indian_agriculture_realistic_dataset.csv`) | 15,000 | Economics/yield panel, 27 crops | **Excluded from `core`**; fully used for `econ` |
| D (`india_district_crop_dataset_1997_2015.csv`) | 34,903 | District soil/climate context | Used for `context` and `district_profile`; leakage columns removed |

### Why C is not in `core`

C labels N/P/K as kg/ha, but the values are nearly constant across crops,
states and soil types (N around 240, P around 22, K around 211). K/B nutrients
vary by crop and soil. This is a different generating basis, not a unit
conversion. No calibration is invented. C is kept for relative economics, where
its pH, temperature, humidity, rainfall, yield and cost data are useful.

### B rainfall

B has **no rainfall column**. `WATERREQUIRED` is crop water demand in mm, not
rainfall, and is never mapped to the rainfall feature. B core rows keep
`rainfall = null`, `rainfall_available = False` and
`rainfall_basis = "not_reported"`; `water_requirement_mm` is retained as
explicit metadata. The Phase 4 pipeline imputes rainfall with the training
median inside the model, so no fabricated B rainfall enters the processed data.

### D leakage

The following D columns are crop-composition or yield outcomes and are dropped
from `context` and `district_profile`:

`dominant_crop`, `dominant_share`, `dominant_yield`, `top3_crops`,
`crops_share_ge_10pct`, `n_crops`, `total_area_ha`.

D still supplies district identifiers, coordinates, 0-30 cm soil properties and
seasonal/annual climate normals. None of those leakage columns is a Phase 4 or
Phase 5 feature. `context.parquet` keeps no crop outcome. Phase 5 Stage 2 joins
`dominant_crop` from raw D only as the supervised label; it is never passed into
the feature frame, and the district key/year are grouping/splitting fields only.

## Processed outputs

### `core.parquet`

- Grain: one source row.
- Rows: **59,200** (K 2,200 + B 57,000).
- Canonical crops: **68**.
- Numeric features: `N, P, K, ph, temperature, humidity, rainfall`.
- Optional categorical features: `soil_type, season, water_source`.
- Labels: `crop`, `crop_raw`, `crop_type`; `crop` is mandatory and canonical.
- Provenance: `source`, `source_row_id`.
- Metadata: season, water requirement, rainfall availability/basis, nutrient
  basis, harmonisation note, soil type, water source, crop duration.
- No all-null columns. C rows are absent by design.
- `rainfall` is populated for K and null for B; this is explicit, not imputed
  in the processed table.

### `context.parquet`

- Grain: D `district_key x crop_year x season`; key is unique.
- Rows: **34,903**; districts: **652**; years: **1997-2015**.
- Keeps `district_key`, `state`, `district`, `crop_year`, `season` for grouping.
- Keeps soil, climate, coordinates and elevation.
- Contains no leakage columns and no crop-composition outcome fields.

### `econ.parquet`

- Grain: `crop x state x season`; **95** groups across 27 C crops.
- Yield conversion:
  - `tonnes/ha`: unchanged, canonical `t/ha`;
  - `kg/ha`: divided by 1,000;
  - `nuts/ha`: kept raw but `yield_t_ha = null` and flagged non-comparable.
- Median yield, profit per ha, revenue per ha, total cost per ha, margin, risk
  score and risk level per group.
- Percentile ranks overall, within crop, and within state/season.
- Quality flags: `yield_comparable`, `n_noncomparable_yield`,
  `small_sample`, `yield_unit_mixed`, `profit_identity_consistent`,
  `n_profit_identity_inconsistent`, `max_profit_identity_error_farm_rs`,
  `max_profit_identity_error_per_ha_rs`, `economics_quality`,
  `profit_interpretation`, `profit_comparable_across_crops`.
- C economics are synthetic: the median margin is about 99.6%, and 591 of
  15,000 rows have `Profit_Rs` inconsistent with
  `Revenue_Rs - Total_Cost_Rs` by more than INR 1. The discrepancy is retained
  in `econ_rows.parquet` as `profit_identity_error_farm_rs`,
  `profit_identity_error_per_ha_rs`, `profit_identity_ok` and
  `profit_identity_status`. The maximum farm-level error is about INR 623,000;
  per hectare it is about INR 303,000. Values are **relative-only**, never
  presented as bankable returns.
- `econ_rows.parquet` is the 15,000-row trace with `source = C`.

### `district_profile.parquet`

- Grain: `district_key x season`; **2,572** rows, 652 districts.
- D supplies coordinates, soil averages and seasonal climate medians.
- `ph` comes from `soil_ph_h2o_0_30cm`.
- D has no compatible P/K and only total (not plant-available) N. Auto-fill
  `N_prior/P_prior/K_prior` values are **K+B pooled medians**, explicitly
  labelled as priors:
  - `N_prior_source`: K+B pooled median; D has only total N;
  - `P_prior_source`: K+B pooled median; D has no P measurement;
  - `K_prior_source`: K+B pooled median; D has no K measurement.
- `autofill_caveat` states the priors are not district soil tests.

## Crop aliases

`configs/crop_aliases.csv` has one row per `(source_dataset, source_name)`.
Required columns are `canonical_name, source_dataset, source_name, crop_type`;
`review_needed` and `notes` preserve unresolved decisions.

Coverage: **182 source-name pairs**, **97 canonical crops**, including tokens
inside D's pipe-separated `top3_crops` and `crops_share_ge_10pct` fields.
Missing names are a hard build error; the pipeline never silently drops or
invents a label.

The cross-dataset report lists **17 review-needed aliases**, including Tamil
millet names, `vegetable cowpea`, `small onion`, arecanut's unit, and D
aggregate categories such as `Small millets`, `Jute & mesta`, `Cond-spcs other`
and `Pome Fruit`.

## Build and audit

```bash
.venv-phase1\Scripts\python.exe scripts\prepare_data.py
```

This regenerates:

- `reports/audit_K.md`, `audit_B.md`, `audit_C.md`, `audit_D.md`;
- `reports/audit_cross_dataset.md`;
- the four processed tables plus `econ_rows.parquet`;
- `reports/data_manifest.json`.

Each dataset audit covers shape, dtypes, missingness, duplicates, numeric
min/p05/median/mean/p95/max/std, IQR outliers, categorical values, class counts
and balance. The cross-dataset audit compares N/P/K/pH/temperature/humidity/
rainfall, documents scales and conversions, lists alias review items and
economics coverage gaps, and records the leakage exclusion.

## Economics coverage gap

C contains seven canonical crops that are absent from the K+B suitability core:
`arecanut`, `black pepper`, `cumin`, `mustard`, `potato`, `rubber`, `tea`.
Their C economics are retained and discoverable in `econ.parquet`, but the
current suitability model cannot recommend a crop it has never seen. This is a
documented coverage gap, not a merge: no C row is copied into core and no crop
name is renamed to force an overlap.

## Phase 4: core-suitability model

### Scope

Phase 4 trains Stage 1 on `data/processed/core.parquet` only. It does not use C
economics or D district context as model features. The saved artifacts are
benchmark artifacts and are not yet wired into `app.py`; the legacy UI and its
five-language/voice behaviour remain the runtime path.

### Split

- 70/15/15 stratified split, seed `42`, on the 68 crop labels:
  - training: **41,440** rows;
  - validation: **8,880** rows;
  - test: **8,880** rows.
- The split is created once before tuning. Validation is used for calibration
  comparison, ensemble construction and final single/ensemble selection.
- The test split is evaluated **once**, in a single block after every model,
  calibration method, feature set and ensemble has been selected.
- Hyperparameter search uses a **20,000-row stratified subsample of the
  training split** for compute reasons. The selected pipelines are refit on all
  training rows, and the two saved artifacts are refit on train+validation
  (50,320 rows). The report states this explicitly.

### Feature contract

`src/models/core_schema.py` defines two feature sets:

- `numeric`: `N, P, K, ph, temperature, humidity, rainfall`;
- `numeric_optional`: the seven numeric fields plus `soil_type`, `season`,
  `water_source`.

Every model is a full `sklearn.pipeline.Pipeline`. Preprocessing is a
`ColumnTransformer`:

- numeric branch: median imputation, optional missing-value indicator, and
  `StandardScaler` for KNN, SVM, logistic regression and MLP;
- categorical branch: most-frequent imputation and one-hot encoding with
  `handle_unknown="ignore"` and a minimum category frequency;
- `OptionalColumnTransformer` adds absent optional columns as missing values
  before the `ColumnTransformer`, so inference still works when a caller only
  supplies the seven numeric fields.

D leakage columns and the target are rejected by `validate_feature_set` and
never appear in a saved bundle's `feature_columns`.

### Models

Each is an sklearn `Pipeline` with `predict_proba`:

- Decision Tree;
- Random Forest;
- KNN;
- SVM (RBF kernel, `probability=True` for the standalone candidate);
- Logistic Regression;
- Gaussian Naive Bayes;
- LightGBM;
- XGBoost (wrapped in `LabelEncodedClassifier` because XGBoost 3.4 requires
  integer labels);
- small MLP.

`SVC(probability=True)` is kept for the standalone candidate. Calibrated SVM
variants use `SVC(probability=False)` inside `CalibratedClassifierCV`, because
the calibrator fits its own cross-validated probability model.

### Optuna search

- Objective: mean 5-fold stratified cross-validated log-loss on the 20,000-row
  training subsample.
- Sampler: TPE with seed `42`.
- Default budget: 40 trials. Expensive families have explicit caps in
  `configs/tuning.yaml`: SVM 6, MLP 8, XGBoost 12, logistic regression 16,
  LightGBM 16; cheaper families use 40. Timeouts also cap wall-clock cost.
- Each trial samples a feature set (`numeric` or `numeric_optional`) and the
  model's hyperparameters.
- Study state is stored in `reports/optuna_core.db`. `--fresh` deletes and
  recreates each study; a normal rerun resumes it.

### Calibration, ensembles and selection

- `CalibratedClassifierCV` with sigmoid and isotonic methods is fitted for SVM
  and Random Forest and compared with their uncalibrated versions.
- Soft-voting ensemble: equal weights over the best 4 single families by
  validation log-loss.
- Stacking ensemble: logistic-regression meta-learner over the best 3 single
  families by validation log-loss, 3-fold internal cross-validation.
- Selection metric: validation log-loss (top-1 as a tie-breaker). The test set
  is not involved.
- Best single and best ensemble are refit on train+validation and saved
  compressed with joblib. The model card records both, plus `best_overall`.

### Inference API

```python
from src.models.predict_core import predict_top_k, predict_proba

result = predict_top_k(
    {
        "N": 90,
        "P": 42,
        "K": 43,
        "pH": 6.5,          # pH/PH aliases are accepted
        "temperature": 20.9,
        "humidity": 82.0,
        "rainfall": 202.9,
        # optional: "soil_type", "season", "water_source"
    },
    k=3,
    model="best",           # "best", "single" or "ensemble"
)
```

`predict_top_k` lazily loads only the requested compressed bundle and returns
ranked crops with probabilities. Missing optional fields and missing numeric
values are handled by the saved pipeline. `predict_proba` returns the full
68-crop mapping. Both are cached per artifact path.

### Metrics, figures and robustness

`reports/core_metrics.csv` records, per candidate: top-1, top-3, macro-F1,
log-loss, ECE, CV log-loss, training time, compressed artifact size and
inference milliseconds per row, on both validation and test. Figures cover top
confusions, a row-normalised confusion matrix, per-crop F1, top-label
calibration, learning curves, permutation importance and LightGBM SHAP global
importance plus a summary plot.

Robustness re-evaluates the selected overall model after removing the top 1, 2
and 3 features via the imputation path, and after adding Gaussian input noise
at 1%, 5%, 10% and 20% of each numeric feature's standard deviation. Results
are in `reports/core_robustness.csv`.

The old-app comparison trains the selected single family on K alone (22 crops,
80/20 split) and records both that model and the 68-class model's performance
on the K rows of the main test split.

### Reproduce

```bash
.venv-phase1\Scripts\python.exe scripts\prepare_data.py
.venv-phase1\Scripts\python.exe scripts\train_core.py --fresh
.venv-phase1\Scripts\python.exe -m pytest tests -q
```

See `reports/core_metrics.md` for the full tables, per-crop figures and the
honesty note. In short: the numbers are a reproducible benchmark on a mostly
synthetic, balanced B dataset; the optional soil/season/water columns are
nearly crop-specific in B and can inflate accuracy; rainfall is absent for B
and is median-imputed from K; the old 22-crop K-only ~99.5% figures are a
different, easier task and are not directly comparable. These metrics are not
field accuracy, causal evidence or planting advice.

## Phase 5: Stage 2 context prior

### Scope and target

Stage 2 predicts the recorded dominant crop for a district-year-season from
physical context. The feature source is `context.parquet`; the canonical
`dominant_crop` label is joined from raw D on
`(district_key, crop_year, season)` only for supervision. The label is absent
from `context.parquet` by Phase 3 contract and is never a feature.

Features (34 total):

- coordinates and elevation: `centroid_lat`, `centroid_lon`, `elevation_m`;
- all 10 soil columns at 0-5 cm and all 10 at 0-30 cm;
- `temp_mean_c`, `temp_max_c`, `temp_min_c`, `humidity_pct`, `rainfall_mm`,
  `solar_mj_m2_day`, `wind_m_s`;
- annual climate: `annual_rainfall_mm`, `annual_temp_mean_c`,
  `annual_humidity_pct`;
- `season` one-hot encoded.

The district key, state/district names, year, area, dominant share/yield and
`top3_crops` are excluded by `FORBIDDEN_CONTEXT_FEATURES`.

### Label policy

Crops with fewer than 30 rows in the full 34,903-row label panel are grouped
into `Other` (23 crops, 229 rows). The final label space has 39 classes,
including `Other`. The policy is fixed before splitting so grouped CV and the
temporal holdout share the same labels.

### Splits and baseline

No random row split is used.

1. **Unseen districts:** 5-fold `GroupKFold` by `district_key` over all 34,903
   rows. Every out-of-fold prediction comes from a model that saw none of that
   district's rows.
2. **Temporal:** train `crop_year <= 2010` (27,730 rows), test
   `crop_year >= 2011` (7,173 rows), evaluated once.

The baseline is the most common training crop for the same district+season.
For an unseen district it falls back to that season's mode and then the global
mode. Tiny groups use weak global-prior smoothing only for finite log-loss; the
top-1 label remains the observed mode.

Models: LightGBM, Random Forest, Logistic Regression and an equal-weight
soft-voting ensemble of those three. Selection uses grouped out-of-fold
log-loss only. The temporal years do not participate in selection. The saved
artifact is refit on all labelled rows.

### Reports and API

- `reports/context_metrics.csv`: both protocols, baseline and all four models,
  with top-1, top-3, macro-F1, log-loss, ECE and deltas versus baseline.
- `reports/context_metrics.md`: baseline comparison and honesty note.
- `models/context_model.joblib`: selected estimator, label space, features,
  both protocol results, selection metadata and report note. The selected
  soft-voting bundle is about 256 MB, so it is regenerated locally and is not
  versioned; `scripts/train_phase5.py` recreates it.

```python
from src.models.predict_context import predict_top_k
predict_top_k({"lat": 30.9, "lon": 75.8, "season": "Kharif"})
```

Missing physical fields are median-imputed by the saved pipeline; coordinates
and season are sufficient for an API call. The output is a 39-class
distribution, not a planting recommendation.

## Phase 5: Stage 3 relative economics

`models/econ_table.parquet` has 122 rows: 95 state+season rows and 27 all-India
fallback rows, covering 27 canonical C crops, 16 states and four seasons.
Columns are relative percentiles, counts and flags only:

- `profit_percentile`, `risk_percentile` (0-100, within state+season);
- `profit_band`, `risk_band` (`Low`/`Medium`/`High`);
- `sample_count`, `comparison_size`, `single_crop_group`, `small_sample`;
- `relative_only` and `source`.

Fallback order at lookup: state+season -> all-India crop+season -> neutral 0.5
explicitly flagged `no_data`. The neutral value is a placeholder, not an
estimate. Single-crop state+season groups are flagged because there is no
within-group comparison.

C's absolute profit is synthetic and not bankable. No absolute rupee, revenue,
cost or margin value is stored in the table, returned by the API or written to
the reports. The user-facing field is **Indicative profit: High/Medium/Low**;
risk is Low/Medium/High.

The optional LightGBM yield regressor predicts yield z-scored within crop,
using GroupKFold by district. It is kept only if out-of-fold R2 clears 0.05;
the report records MAE, R2 and the decision, and a weak model is not saved.

```python
from src.models.econ_table import load_econ_table, lookup_economics
table = load_econ_table("models/econ_table.parquet")
lookup_economics(table, "rice", "Punjab", "Kharif")
```

### Reproduce Phase 5

```bash
.venv-phase1\Scripts\python.exe scripts\train_phase5.py
.venv-phase1\Scripts\python.exe -m pytest tests -q
```

See `reports/context_metrics.md` and `reports/econ_metrics.md` for the baseline
comparison, grouped/temporal metrics, yield-model decision and honesty notes.

## Phase 6: fusion recommender, explanations and fertilizer advice

### Scope

`src/fusion/recommend.py` composes the three stages behind one API.  It accepts
any subset of `N`, `P`, `K`, `pH`, `temperature`, `humidity`, `rainfall`,
`soil_type`, `season`, `water_source`, `state` and `district`.  Missing numeric
inputs are filled from the district profile for the district+season, then state
medians, then national medians.  `soil_type` is derived from profile texture and
`water_source` from a documented rainfall rule; both derivations are listed as
assumptions.  Every filled value appears in `assumed_inputs` with its source and
a caveat.

The candidate universe is the union of the 68 core crops, the 38 context crops
(excluding `Other`) and the 27 economics crops: **84 crops**.  `Other` is never
recommended.  The season filter removes crops with no evidence for the requested
season; crops with no season evidence at all are kept but flagged as
`limited_data: ["season"]`.

### Score

```text
econ_utility = (profit_percentile/100 - lambda*risk_percentile/100 + lambda) / (1+lambda)
score        = w_core*P_core + w_context*P_context + w_econ*econ_utility
```

The score is clipped to `[0, 1]`.  Absent stages receive a neutral value:
`1/68` for core, `1/38` for context and `0.5` for missing economics; the crop is
flagged in `limited_data`.  Selected weights are **core 0.40, context 0.50,
economics 0.10, lambda 0.50**, stored in `configs/fusion.yaml`.

### Tuning and ablation

`scripts/evaluate_fusion.py` tunes the weights on D's **2009-2010 temporal
validation slice**, using a context prior trained only through 2008.  The
ablation uses the **2011-2015 test slice**, using a context prior trained only
through 2010.  No random row split is used, and the test slice never
participates in selection.  The grid requires `w_core >= 0.40` and at least
`0.10` for the context and economics stages, so the final model is a genuine
three-stage fusion rather than a context-only ranker.

| Test configuration (2011-2015) | top-1 | top-3 | MRR |
| --- | ---: | ---: | ---: |
| core only | 0.2217 | 0.3643 | 0.3443 |
| context only | 0.7600 | 0.9177 | 0.8410 |
| core + context | 0.6871 | 0.8671 | 0.7853 |
| core + context + economics | 0.6851 | 0.8651 | 0.7838 |

The context prior is strongest on its own because it directly models D's
district-season label panel.  The fusion keeps a fixed 0.40 core contribution
and a 0.10 economics contribution; the small test difference versus
context-only is reported rather than hidden.  `core_only` is weak because the
core model was trained on B/K and its rainfall scale differs from D's seasonal
totals.

### Explanations and fertilizer advice

Each recommendation contains two explanation layers:

1. **Rule fit:** each of the seven numeric inputs is compared with the crop's
   P10-P90 training range, with status `in-range`, `borderline` or
   `out-of-range`, the ideal range and a plain-language message.  Missing
   ranges are reported as `unknown`.
2. **SHAP:** the top three absolute SHAP features for the requested crop from
   the core tree model, with direction (`supports` / `argues_against`).  Crops
   absent from the core model receive an explicit unavailable message.

Fertilizer advice compares N/P/K/pH with the same crop ranges and gives general
guidance only.  It contains no product dose and always ends with:
"Confirm with a local soil testing lab / agriculture officer".

### API and Model Insights

```python
from src.fusion.recommend import recommend

result = recommend(
    {"state": "Punjab", "district": "Ludhiana", "season": "Rabi"},
    top_k=5,
)
result["recommendations"][0]["crop"]
```

The response includes per-stage scores, confidence (score margin plus
stage/algorithm agreement), indicative profit/risk bands, percentiles, suitable
seasons, both reason layers, fertilizer advice and
`individual_algorithms`: core single, core ensemble, the three context members,
context soft voting and the relative-economics ranking, each with its top-3.
Economics is relative-only; no absolute rupee value is stored or returned.
Whole-Year requests are matched to the crop's Year-round or Perennial economics
row when one exists, because the district panel and the Stage 3 table use
different spellings for the same season.

### Reproduce Phase 6

```bash
.venv-phase1\Scripts\python.exe scripts\evaluate_fusion.py
.venv-phase1\Scripts\python.exe -m pytest tests\test_fusion.py -q
```

Outputs: `configs/fusion.yaml`, `reports/system_eval.md`,
`reports/fusion_metrics.json`, plus a `fusion_engine` section appended to
`models/model_card.json`.  The temporal context priors are cached locally as
`models/_fusion_context_temporal_*.joblib` and are ignored by git.

## Phase 7: fusion dashboard

### Scope

Phase 7 rewires the Streamlit page to the Phase 6 API. `app.py` builds a
payload from the form and calls `app_fusion_data.cached_recommend`, which loads
the district profile, economics table and fusion assets once per process and
passes the same in-memory objects into `src.fusion.recommend.recommend` on
every prediction. The legacy K-only path remains available only through the
baseline snapshot tests; the live page serves the 84-crop fusion candidate set.

New modules keep the page navigable:

| Path | Role |
| --- | --- |
| `app_fusion_data.py` | Cached loaders, `district_average`, `cached_recommend`, history model, `AUTOFILL_FIELDS` |
| `ui/fusion_panels.py` | Stage-score, rule-fit, SHAP, fertilizer and assumed-input panels |
| `i18n_phase7.py` | Phase 7 strings and 65 extra crop names, merged into `i18n.py` |

### Result presentation

The result is a three-card podium (`render_podium`) with rank, fusion score,
badges (tier, limited-data, season), suitable seasons and why-chips, followed
by detail panels: stage scores, the selected crop's rule-fit ranges, top-3
SHAP features, fertilizer advice with the local-lab confirmation, assumed
inputs with provenance, and a "Compare models" table covering every
`individual_algorithms` entry (core single, core ensemble, three context
members, context soft voting, relative economics). The response never displays
an absolute rupee value; economics stays relative (percentiles and bands).

### District autofill and assumed badges

The advanced expander offers state, district, season, soil type and water
source. "Use district averages" fills all seven numeric inputs from
`district_profile.parquet` for the district+season and marks every field as
assumed. Each input label renders an `av-assumed-badge`; editing or speaking a
value removes that field's badge. The badges and the filled values are stored
with the history item, so a rerun reproduces them exactly.

### History

The sidebar keeps the last 20 runs (`HISTORY_MAX`) with rerun, delete,
clear-all and CSV/JSON export. Rerunning restores the recorded inputs,
selections and assumed fields before any widget renders, then re-enters the
normal submit path.

### Voice

The voice guide gained `choice` features: district (all >600 district names)
and season (Kharif, Rabi, Summer, Autumn, Winter, Whole Year), localized per
language. `voice.py: sanitize_voice_choices` accepts only exact or
case-insensitive matches against the known option values, and
`voice_component/app.js` formats, validates and speech-matches choices
alongside the seven numeric features.

### Model Insights tab

The judges' tab reads saved reports only (no training at startup): a 17-row
algorithm comparison grouped as Old 4 / New 9 / Ensembles / Deployed, a
4-row fusion ablation, a 10-row context table, plus an optional legacy toggle
that appends the Phase 4/5 saved tables and figures. Model names are
localized through `_MODEL_KEYS` in `i18n.py`.

### Performance

Two hot paths were indexed rather than recomputed per prediction:

- `src/models/econ_table.py` builds a cached `(crop, state, season)` row index
  once (`table.attrs`) instead of normalising three columns for all ~84 crops
  on every lookup;
- `src/fusion/recommend.py: individual_algorithms` reuses the core/context
  mappings `recommend` already computed, and derives soft-voting probabilities
  by averaging the three named members instead of a second `predict_proba`
  pass.

### Reproduce Phase 7

```bash
.venv-phase1\Scripts\python.exe -m pytest tests\test_phase7.py -q
.venv-phase1\Scripts\python.exe -m pytest tests -q
```

`tests/test_phase7.py` drives the real page through Streamlit's `AppTest`:
three-crop podium, district autofill with badge counts, all five languages
with distinct tab labels, the three insight tables plus legacy toggle, voice
advanced district/season questions (localized), and history rerun/delete.

## UI, i18n and voice

- Five languages: English, Telugu, Tamil, Hindi, Kannada; Phase 7 adds 65 crop
  names and all dashboard strings via `i18n_phase7.py`.
- Three tabs: Crop recommendation, Model insights, About the project.
- The judges' Model Insights tab reads saved metrics and does not retrain at
  startup.
- Voice input and browser speech synthesis use the existing component bridge,
  extended with district and season choice questions.
- Phases 4-6 did not alter the theme, layout, translation keys or tab
  structure; Phase 7 rewires the page to the fusion API and extends the theme
  with result, history, badge and insight styles.

## Data flow (current and target)

```text
Current app (Phase 7)
  form / voice / district autofill
        -> app_fusion_data.cached_recommend()
        -> Phase 6 fusion (core + context + economics)
        -> podium + detail panels + history

Phase 3 data foundation
  K + B -> core.parquet (suitability rows)
  D     -> context.parquet + district_profile.parquet
  C     -> econ.parquet + econ_rows.parquet
  configs/crop_aliases.csv + schema_map.yaml -> contract for all outputs

Phase 4 Stage 1
  core.parquet -> 70/15/15 split -> Optuna per family
        -> calibration + soft voting/stacking
        -> validation-only selection
        -> test-once evaluation + robustness + K-only comparison
        -> models/core_best_*.joblib + reports/core_*
        -> predict_core.predict_top_k()

Phase 5 Stage 2 + Stage 3
  context.parquet + raw-D label -> temporal/grouped context prior
  C -> relative economics table (percentiles, bands, fallbacks)
        -> context_model.joblib + econ_table.parquet
        -> predict_context.predict_top_k() / lookup_economics()

Phase 6 fusion
  farmer inputs + district profile -> resolve/fill assumptions
        -> core + context + relative economics
        -> season filter -> bounded score -> confidence
        -> rule-fit + SHAP reasons + fertilizer advice
        -> configs/fusion.yaml + reports/system_eval.md
        -> src.fusion.recommend.recommend()

Phase 7 dashboard
  app.py form + voice + autofill -> app_fusion_data.cached_recommend()
        -> recommend() with cached profile/econ assets
        -> podium + detail panels + compare-models table
        -> sidebar history (rerun/delete/export) + assumed badges
        -> AppTest suite tests/test_phase7.py

Target combined product
  farmer inputs + district prior -> suitability models
        -> suitable crop shortlist
        -> district/season adjustment
        -> relative economics and risk for the shortlist
        -> UI explanation with provenance and caveats
```

## Tests and verification

```bash
.venv-phase1\Scripts\python.exe -m pytest tests -q
```

Phase 3 tests prove:

- every raw crop name, including D pipe-separated tokens, has an alias;
- every output crop exists in the alias table;
- core is K+B only, has no C rows, and has no NaN labels;
- B rainfall is null and flagged, never replaced by `WATERREQUIRED`;
- no leakage column enters a feature list, context or district profile;
- C yields convert correctly and `nuts/ha` is flagged non-comparable;
- profit identity inconsistencies remain visible and are not silently fixed;
- percentile ranks are bounded and null only where the metric is null;
- district N/P/K priors are labelled K+B medians, not district measurements;
- reports, schema map and manifest match the committed parquet files;
- the in-memory build reproduces the committed output shapes and key values.

Phase 4 tests additionally prove:

- both compressed artifacts exist, are below 100 MB and have the expected
  bundle contract;
- `predict_top_k` works with only the seven numeric inputs, with optional
  fields and with `pH`/`PH` aliases;
- the full `predict_proba` distribution sums to one over 68 crops;
- the metrics table contains all nine families, both calibration methods, both
  ensembles and the two final refits;
- feature-removal and Gaussian-noise robustness rows exist;
- the K-only comparison is the 22-crop, 1,760/440 task;
- the model card preserves every legacy field and appends core selection,
  split, artifact, figure and honesty metadata;
- no leakage column is listed as a feature;
- the required figures, including SHAP, exist.

Phase 5 tests additionally prove:

- context features exclude district/year identifiers and crop outcomes;
- the grouped and temporal protocols use no random row split;
- the district+season baseline is evaluated on both protocols;
- the context bundle has 39 aligned classes and the selected soft-voting
  members;
- the economics table has relative percentiles/bands only, with state+season,
  all-India and neutral fallbacks and a currency-output guard.

Phase 6 tests additionally prove:

- the config has positive three-stage weights, `w_core >= 0.40` and a temporal
  protocol;
- the candidate union is 84 crops and excludes `Other`;
- district, state and national filling all work and every assumption is
  reported;
- fused scores are bounded, sorted and season-compatible;
- each recommendation has both explanation layers, confidence, profit/risk
  bands and fertilizer advice with the local-lab confirmation;
- no absolute-currency key or symbol appears in the response;
- every algorithm returns its top-3 and the report/metrics/model card agree
  on weights and ablation.

Phase 7 tests additionally prove, through Streamlit's `AppTest` harness:

- the default submit returns exactly three fusion recommendations in one
  podium and records one history entry, with no absolute-currency symbol
  anywhere on the page;
- district autofill fills all seven numeric inputs, marks every `AUTOFILL_FIELD`
  with an assumed badge, and editing one field clears only its badge;
- all five languages render with distinct tab labels, and `crop_display_name`
  resolves both legacy and new crops in each;
- the Model Insights tab shows the 17-row comparison, 4-row ablation and
  10-row context tables, and the legacy toggle adds the saved tables without
  leaking currency symbols;
- the advanced voice guide asks district (>600 options) and the six seasons,
  localized when the language changes;
- history rerun restores the original inputs and history delete removes the
  entry.

The Phase 1/2 baseline snapshot and AppTest smoke test remain green, so the
legacy model behaviour is unchanged behind the new dashboard.

## Known limitations and next phase

- B is 57,000 of 59,200 rows and is balanced at roughly 1,000 rows per crop,
  which strongly suggests a synthetic or benchmark generator.
- The optional `soil_type`, `season` and `water_source` fields are nearly
  crop-specific in B. They are legitimate pre-sowing inputs but can recover
  crop identity from categorical bookkeeping, which inflates benchmark
  accuracy relative to the numeric-only path.
- Rainfall is absent for B and is median-imputed from K inside the pipeline.
  The model cannot claim site rainfall for B.
- C's N/P/K incompatibility and synthetic economics are documented, not fixed.
- Seven C-only crops have economics but no suitability rows; in Phase 6 these
  are kept as candidates with a `limited_data` core flag.
- `soil_filled_from_nearest` in D contains one district-name string rather than
  a boolean; the district profile treats it as a provenance note.
- Unresolved aliases and scale mismatches are listed in
  `reports/audit_cross_dataset.md`.
- The Stage 3 table covers four seasons and 16 states. Summer, Winter, Autumn
  and Whole-Year requests often fall back to all-India or neutral `no_data`.
- The Phase 6 sanity cases are hand-written qualitative checks written after
  training; they are not a field benchmark.
- No independent field trial validates the saved model. Stage 2 (district
  prior), Stage 3 (relative economics) and agronomic review remain future
  work. Phase 7 wires the fusion API into the dashboard; the legacy K-only
  bundle is still trained and guarded by the baseline snapshot tests but is no
  longer what the page serves.
