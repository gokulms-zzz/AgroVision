AGROVISION DASHBOARD - SETUP GUIDE
==================================

FILES
-----
app.py                              Main Streamlit dashboard
app_fusion_data.py                  Cached fusion loaders, district averages, history (Phase 7)
i18n.py                             In-built language translations
i18n_phase7.py                      Phase 7 dashboard strings and crop names
voice.py                            Voice component bridge and input validation
voice_component/                    Browser microphone and speech playback UI
ui/fusion_panels.py                 Fusion result detail panels (Phase 7)
tests/test_phase7.py                Phase 7 dashboard test suite
Crop_recommendation.csv             Your crop dataset
requirements.txt                    Python packages needed
assets/agrovision_farm_background.jpg  Sunset farmland background photo
assets/styles.css                   Active editorial dashboard theme (loaded by app.py)
archive/agrovision_theme.css        Archived unused dark-green theme (Phase 1)

IMPORTANT
---------
Keep app.py, i18n.py, voice.py, the voice_component folder,
Crop_recommendation.csv and requirements.txt together in the same folder.
Keep the assets folder beside them. Do not move the background photo out of
assets.

INSTALL / RUN ON WINDOWS WITH VS CODE
-------------------------------------
1. Open the AgroVision_Dashboard folder in VS Code.
2. Open Terminal > New Terminal.
3. Activate your existing virtual environment:

   .venv\Scripts\Activate.ps1

   If your terminal already shows (.venv), do not activate it again.

4. Install the project libraries:

   python -m pip install -r requirements.txt

5. Start the dashboard:

   python -m streamlit run app.py

6. Your browser should open at http://localhost:8501.

7. To stop the dashboard, return to the terminal and press Ctrl + C.

LANGUAGE SUPPORT
----------------
The dashboard has an in-built page translator; no internet or translation API
is required. Use the globe button at the top of the guide sidebar to switch
the whole dashboard between:

- English
- Telugu (తెలుగు)
- Tamil (தமிழ்)
- Hindi (हिन्दी)
- Kannada (ಕನ್ನಡ)

Choose English again at any time to switch back. The translations live in
i18n.py, so new wording or another language can be added there.

VOICE ASSISTANT
---------------
The farmer-facing tab includes a "Speak instead of typing" panel. It asks seven
short questions by voice, fills the form automatically, and then reads the
top-three recommendation aloud. Every result also has a play/replay button in
the "Listen to your recommendation" panel.

The green guide panel on the left now contains the full how-to guide. It has a
"Read this guide aloud" button, so the same instructions can be heard in the
currently selected language (English, Telugu, Tamil, Hindi or Kannada). This is
useful for farmers who prefer listening over reading.

How to use it:
1. Open the Crop recommendation tab.
2. Tap the large gold microphone.
3. Allow microphone access if the browser asks.
4. Say one number for each question. The guide shows and speaks the allowed
   range for that value and rejects numbers outside the dataset boundaries.
5. After the seventh answer, the form is filled and recommendations are shown.
6. Use the play button to hear the recommendation again, or stop it at any time.
   Tap any value chip on the completion card to re-record just that value.

Browser requirements:
- Use Google Chrome or Microsoft Edge. They provide the Web Speech API used
  here. Firefox and some private/embedded browsers do not support voice input.
- Voice input needs microphone permission and either https:// or localhost.
  The normal local Streamlit address (http://localhost:8501) works.
- Speech recognition in Chrome/Edge may use the browser's online speech
  service. The dashboard receives only the final text transcript. Spoken
  output uses the voices installed on the device.
- If voice input is unavailable, the regular typing form is always available
  beside the voice panel (below it on smaller screens).

No Python speech package or API key is required; voice is handled by the
browser, so requirements.txt is unchanged. The Telugu, Tamil, Hindi, Kannada
and English page languages also set the matching speech-recognition locale
(te-IN, ta-IN, hi-IN, kn-IN, en-IN).

OFFLINE MODEL TRAINING
---------------------
The four models are trained offline and saved so the app can start quickly:

   python scripts/train.py

This writes the model files and model_card.json into models/, plus the judges'
metrics into reports/legacy_metrics.json. app.py loads these files at startup
and automatically retrains only if the saved files are missing (for example on
a fresh clone). Re-run scripts/train.py after an intentional data or model
change.

PHASE 4 CORE-SUITABILITY MODEL
------------------------------
Phase 4 adds an offline 68-crop Stage 1 model layer without changing the
dashboard. It trains on data/processed/core.parquet (K+B), compares nine model
families, calibration and ensembles, evaluates the test split once, and writes:

   python scripts/train_core.py --fresh

- models/core_best_single.joblib
- models/core_best_ensemble.joblib
- models/model_card.json (legacy fields preserved; core_suitability appended)
- reports/core_metrics.csv and reports/core_metrics.md
- reports/core_robustness.csv, reports/core_kaggle_subset.json and figures

The report includes an honesty note: the B source appears synthetic, its
soil/season/water fields are nearly crop-specific, and rainfall is absent for
B. These are benchmark numbers, not field accuracy or planting advice. At
Phase 4 time the dashboard still used the Phase 2 K-only bundle; Phase 7 later
wired the composed stages into the UI (see below).

Use the saved core artifacts from Python with:

   from src.models.predict_core import predict_top_k
   predict_top_k({"N": 90, "P": 42, "K": 43, "pH": 6.5,
                  "temperature": 20.9, "humidity": 82.0, "rainfall": 202.9})

PHASE 5 CONTEXT PRIOR AND RELATIVE ECONOMICS
--------------------------------------------
Phase 5 adds Stage 2 (district context) and Stage 3 (relative economics)
offline, without changing the dashboard. Run:

   python scripts/train_phase5.py

Stage 2 uses data/processed/context.parquet features and joins the canonical
dominant_crop label from raw D only for supervision; Phase 3 keeps the label
out of context.parquet so it cannot leak into features. It never uses a random
row split. It reports:

- GroupKFold by district_key (unseen districts, 5 folds);
- a temporal split: train 1997-2010, test 2011-2015;
- a baseline: most common crop for the same district+season, with season/global
  fallbacks for unseen districts;
- LightGBM, Random Forest, Logistic Regression and a soft-voting ensemble.

Stage 3 writes models/econ_table.parquet with canonical crop x state x season
relative profit/risk percentiles, sample counts and High/Medium/Low bands. It
falls back to all-India, then a neutral 0.5 flagged "no data". It never exports
absolute rupee values; the API returns "Indicative profit: High/Medium/Low".
An optional LightGBM yield regressor is evaluated with GroupKFold and is dropped
when its R2 does not clear the pre-registered gate.

Outputs:

- models/context_model.joblib
- models/econ_table.parquet
- reports/context_metrics.csv, context_metrics.json, context_metrics.md
- reports/econ_metrics.json, econ_metrics.md
- models/model_card.json (legacy, core_suitability, context_prior and
  relative_economics sections)

The selected Stage 2 soft-voting bundle is about 256 MB, so it is regenerated
locally by the script and stays out of git. The small Stage 3 table, metrics and
model card are committed.

Use the saved Stage 2/3 artifacts from Python with:

   from src.models.predict_context import predict_top_k as context_top_k
   from src.models.econ_table import load_econ_table, lookup_economics

   context_top_k({"lat": 30.9, "lon": 75.8, "season": "Kharif"})
   table = load_econ_table("models/econ_table.parquet")
   lookup_economics(table, "rice", "Punjab", "Kharif")
   # -> indicative_profit is High/Medium/Low; no rupee value is returned

At Phase 5 time the Streamlit app still served the Phase 2 K-only bundle; the
Stage 2/3 outputs were offline-only. Phase 7 now combines all three stages in
the UI (see below). See reports/context_metrics.md and reports/econ_metrics.md
for the baseline comparison and honesty notes.

PHASE 6 FUSION, EXPLANATIONS AND FERTILIZER ADVICE
--------------------------------------------------
Phase 6 combines the Phase 4 core-suitability model, the Phase 5 district
context prior and the Stage 3 relative-economics table behind one offline API.
Run:

   python scripts/evaluate_fusion.py

It tunes the three stage weights and lambda_risk on D's 2009-2010 temporal
validation slice, using a context prior trained only through 2008. The ablation
uses the 2011-2015 test slice with a context prior trained only through 2010.
No random row split is used. The grid requires w_core >= 0.40 and at least 0.10
for the context and economics stages, so all three stages stay active.

Selected weights: core 0.40, context 0.50, economics 0.10, lambda_risk 0.50.

Outputs:

- configs/fusion.yaml (weights, lambda, tuning protocol and test ablation)
- reports/system_eval.md (ablation, partial-input behaviour, 10 sanity cases)
- reports/fusion_metrics.json (machine-readable metrics and cases)
- models/model_card.json (fusion_engine appended; legacy, core, context and
  relative_economics fields preserved)

Use the fusion API from Python:

   from src.fusion.recommend import recommend

   result = recommend({"state": "Punjab", "district": "Ludhiana",
                       "season": "Rabi"}, top_k=3)
   result["recommendations"][0]["crop"]
   result["individual_algorithms"]   # each algorithm's top-3

Inputs may be any subset of N, P, K, pH, temperature, humidity, rainfall,
soil_type, season, water_source, state and district. Missing values are filled
from district_profile.parquet (district+season, then state, then national
medians); soil_type and water_source are derived from profile texture and
rainfall. Every filled or derived value is listed in assumed_inputs.

Each recommendation returns a bounded [0,1] fusion score, per-stage scores,
confidence (score margin + stage/algorithm agreement), indicative profit/risk
bands, relative percentiles, suitable seasons and two explanation layers:

1. P10-P90 rule fit for each numeric input (in-range / borderline /
   out-of-range, with the ideal range);
2. top-3 SHAP features from the core tree model (or an explicit unavailable
   message for crops outside that model).

Fertilizer advice compares N/P/K/pH with the crop's ideal ranges in plain
language, gives no exact product dose, and always ends with:
"Confirm with a local soil testing lab / agriculture officer".

Economics is relative only: percentiles and High/Medium/Low bands, never an
absolute rupee value. Whole-Year requests are matched to the crop's Year-round
or Perennial economics row when one exists.

PHASE 7 FUSION DASHBOARD
------------------------
Phase 7 rewires the Streamlit page to the Phase 6 API. The app now serves the
84-crop fusion candidate set instead of the Phase 2 legacy bundle:

- Result: three-crop podium with score, badges, suitable seasons and why
  chips, then detail panels for stage scores, P10-P90 rule fit, top-3 SHAP,
  fertilizer advice, assumed inputs with provenance and a compare-models table
  covering every underlying algorithm. No absolute rupee value is shown.
- District autofill: state/district/season selectors plus "Use district
  averages" fill all seven numeric inputs from district_profile.parquet and
  mark each one with an "Assumed" badge; editing or speaking a value clears
  that badge.
- History: the sidebar keeps the last 20 runs with rerun, delete, clear-all
  and CSV/JSON export. Rerun restores inputs, selections and assumed fields.
- Voice: the guide now also asks district (>600 options) and season (Kharif,
  Rabi, Summer, Autumn, Winter, Whole Year). Choice answers are accepted only
  on exact or case-insensitive matches against known options.
- Model insights: judges' tab reads saved reports only - a 17-row algorithm
  comparison (Old 4 / New 9 / Ensembles / Deployed), a 4-row fusion ablation,
  a 10-row context table and an optional legacy toggle for the Phase 4/5
  tables.
- Languages: all five languages cover the new dashboard, including 65 extra
  crop names (i18n_phase7.py).

New files: app_fusion_data.py (cached loaders, district averages, history),
ui/fusion_panels.py (result panels), i18n_phase7.py (strings and crop names),
tests/test_phase7.py (AppTest suite).

Run the tests:

   .venv-phase1\Scripts\python.exe -m pytest tests -q

Performance notes: economics lookups use a cached (crop, state, season) row
index, and individual_algorithms reuses the mappings already computed during
recommend() instead of running predict_proba twice.

MODEL DETAILS
-------------
This dashboard follows the uploaded ai_crop_recommendation_system.py and adds
an SVM comparison model:
- Decision Tree: trained on the original (unscaled) input columns.
- KNN: StandardScaler; K is selected from 1 through 20 using 5-fold
  cross-validation on training data; then evaluated on the test data.
- SVM: StandardScaler; RBF kernel with C=1.0 and gamma='scale'; trained and
  evaluated on the scaled inputs.
- Random Forest: 100 estimators, random_state=42, trained on original inputs.
- The dataset is split 80/20 using random_state=42 and stratify=y.
- Top-three crop probability scores are produced by Random Forest, as in
  the recommend_crop() function in the uploaded notebook.
- All four models are cross-checked in the Model insights tab, which also
  lets you view each model's confusion matrix.

INPUTS
------
N, P, K, temperature, humidity, ph and rainfall.
The form's minimum, maximum and default values are calculated from the CSV.
These are dataset boundaries, not universal agricultural recommendations.

NOTES
-----
The displayed Random Forest percentages are model class-probability scores.
They are not guaranteed probabilities of crop success, yield or profit.
The first launch trains the models and may take a little time. Streamlit
caches the trained models for later reruns during the same app session.
