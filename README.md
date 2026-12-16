# AgroVision Dashboard

Premium cinematic crop-recommendation dashboard built with Streamlit. Seven soil
and climate inputs, plus optional district and season context, produce three
crop options from an 84-crop candidate set. The deployed engine fuses a core
suitability model, a district-season context prior and a relative profit/risk
score — every prediction is loaded from saved artifacts without retraining.

Supports English, Telugu, Tamil, Hindi and Kannada, with a farmer-facing voice
guide (Chrome/Edge Web Speech API) and a "Replay intro" cinematic curtain.

---

## What it does

| Capability | Detail |
|------------|--------|
| Crop recommendation | Top-3 podium with score, badges, suitable seasons and "why" chips |
| District autofill | State/district/season fill the seven numeric inputs from district profiles |
| Assumed-input badges | Every district-averaged value is marked "Assumed"; editing clears the badge |
| Explanations | P10-P90 rule fit per input, top-3 SHAP features, fertilizer guidance |
| History | Last 20 runs in the sidebar with rerun, delete, clear-all and CSV/JSON export |
| Model insights | Judges' tab: algorithm comparison, fusion ablation, context table |
| Voice assistant | Seven spoken questions fill the form; play/replay reads recommendations aloud |
| Install shell | PWA manifest + "Add to Home Screen" card (Android Chrome / iOS Safari) |

---

## Architecture

```mermaid
flowchart TD
    A[User inputs N/P/K/pH/temp/humidity/rainfall] --> B[Optional: district + season]
    B --> C[District-profile autofill & assumed inputs]
    C --> D[Fusion recommender]
    E[Stage 1: Core suitability<br/>Random Forest isotonic, 40%] --> D
    F[Stage 2: District context prior<br/>Soft-voting ensemble, 50%] --> D
    G[Stage 3: Relative economics<br/>percentiles High/Med/Low, 10%] --> D
    D --> H[Top-3 crop podium + score]
    H --> I[P10-P90 rule fit per input]
    H --> J[Top-3 SHAP features]
    H --> K[Fertilizer advice + disclaimer]
    L[Voice guide<br/>Web Speech API] --> A
    M[History sidebar<br/>20 runs, CSV/JSON export] --> A
```

Three stages compose into one recommendation API (`src/fusion/recommend.py`):
1. **Suitability** — which crops fit the soil and climate?
2. **District prior** — what does the selected district/season normally look like?
3. **Relative economics** — among suitable crops, which look better/worse per hectare?

---

## Datasets and roles

| Dataset | Role |
|---------|------|
| `Crop_recommendation.csv` | Legacy Kaggle 22-crop bundle (N/P/K/temp/humidity/ph/rainfall → crop) |
| `data/processed/core.parquet` | Phase 4: 68-crop core-suitability training (K+B) |
| `data/processed/context.parquet` | Phase 5: 34,903 district-year-season rows, 652 districts, 1997-2015 |
| `models/econ_table.parquet` | Phase 5 Stage 3: crop × state × season relative profit/risk percentiles |
| `models/model_card.json` | Legacy, core, context, fusion and relative-economics sections |

Datasets are deterministic processed tables committed under version control;
ad-hoc exports live in `data/processed/*` (gitignored except parquet).

---

## Results

### Phase 4 — Core suitability (68 crops)

| Metric | Value |
|--------|-------|
| Selected single model | Random Forest (isotonic) |
| Test top-1 / top-3 | 0.9849 / 0.9997 |
| Test macro-F1 / log-loss / ECE | 0.9862 / 0.0440 / 0.0036 |
| Original Kaggle 22-crop top-1 / top-3 | 0.9932 / 1.0000 |

Full breakdown: `reports/core_metrics.md`

### Phase 5 Stage 2 — District context prior (39 classes, unseen districts)

| Metric | Value |
|--------|-------|
| Selected model | Soft-voting ensemble |
| GroupKFold top-1 vs baseline | 0.7177 vs 0.5005 (+0.2173) |
| GroupKFold log-loss vs baseline | 0.9634 vs 1.9770 (-1.0135) |
| Temporal holdout (2011-2015) top-1 | 0.7521 |

Full breakdown: `reports/context_metrics.md` (artifact: `models/context_model.joblib`, 256 MB — regenerated on first boot, not committed)

### Phase 5 Stage 3 — Relative economics

| Metric | Value |
|--------|-------|
| Table rows | 122 (27 crops × 16 states × 4 seasons) |
| Profit bands Low / Medium / High | 27 / 28 / 67 |
| Optional yield model | Dropped (out-of-fold R² 0.045 < 0.05 gate) |
| User-facing output | Indicative profit: High / Medium / Low (never rupees) |

Full breakdown: `reports/econ_metrics.md`

### Phase 6 — Fusion engine

| Weight | Stage |
|--------|-------|
| w_core = 0.40 | Core suitability |
| w_context = 0.50 | District context prior |
| w_econ = 0.10 | Relative economics |
| lambda_risk = 0.50 | Risk penalty |

Validation top-1 / top-3 / MRR: 0.6863 / 0.8592 / 0.7795. Sanity cases: 10/10 top-1 and top-3 pass.

Full breakdown: `reports/system_eval.md`

---

## Honest limitations

- These are **benchmark metrics**, not field accuracy or planting advice. Do not use them as a recommendation to plant a specific crop.
- The B dataset contributes most rows and appears synthetic/benchmark-generated; its `soil_type`/`season`/`water_source` fields are nearly crop-specific, which inflates 68-class accuracy when those fields are provided. The numeric-only path is the more conservative signal.
- Stage 3 economics is synthetic and relative only — no absolute rupee values, prices or bankable returns are stored or returned.
- Rainfall is absent for every B row and is median-imputed from K inside the pipeline.
- Economics covers Kharif/Rabi/Year-round/Perennial and 16 C states; other combinations fall back to all-India or a neutral `no_data` percentile.
- The sanity cases were written after training and are illustrative, not a substitute for field validation.
- Voice input requires Chrome/Edge (Web Speech API), microphone permission, and `https://` or `localhost`. Firefox and some embedded browsers do not support it.

---

## Quick setup (<10 commands)

```powershell
# 1. Clone
git clone https://github.com/<your-username>/agrovision-dashboard.git
cd agrovision-dashboard

# 2. Create venv and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Train models (one time; app also retrains missing artifacts on first boot)
python scripts/train.py
python scripts/train_core.py --fresh
python scripts/train_phase5.py

# 4. Run
python -m streamlit run app.py
# -> http://localhost:8501

# 5. Test
python -m pytest tests/ -q
```

Or with `make` (Git Bash / WSL on Windows):

```bash
make setup
make train
make train-core
make train-phase5
make run
make test
```

---

## Deploy

### Streamlit Cloud (recommended, free)

1. Push this repo to GitHub (do not initialize with README/.gitignore/license).
2. Sign in to https://share.streamlit.io with GitHub.
3. **New app** → Repository: `<your-username>/agrovision-dashboard`, Branch: `main`,
   Main file path: `app.py`, Python version: **3.13**.
4. Click **Deploy**. First launch retrains the context model (one-time spinner).
5. Open the app URL.

Click-by-click details: `DEPLOY.md` (includes Docker fallback for Hugging Face Spaces
and Render).

---

## Parity

The app is checked for visual/runtime parity between a Windows host and a Linux
deployment using Playwright: `scripts/parity_check.py`. It captures full-page
screenshots at 1440×900, 768×1024 and 390×844 in all five languages and flags JS
console errors, failed requests (missing video/font/image), horizontal overflow
and pixel differences.

Baseline screenshots are committed under `reports/parity/local/` (e.g.
`en_1_crop_recommendation.png`, `hi_2_model_insights.png`).

Run locally:
```powershell
python -m pip install playwright
python -m playwright install chromium
python scripts/parity_check.py --base-url http://127.0.0.1:8501 --label local
```

---

## Repository hygiene

- No secrets, API keys or tokens committed (`.streamlit/secrets.toml` is gitignored).
- `static/` total ≈ 10 MB (within the 25 MB budget); every `.jpg/.png/.webp` is
  listed in `static/CREDITS.md`.
- Large models (`context_model.joblib` 256 MB, fusion context ~200 MB) are not
  committed; they are regenerated on first boot with a progress message.
- `.gitignore` excludes only venvs, `__pycache__`, pytest/ruff caches, secrets,
  scratch reports and OS noise — nothing the app needs at runtime.
- CI (`.github/workflows/ci.yml`) installs `requirements.txt`, runs `ruff check`
  and `pytest tests/` on every push to `main`/`pull_request`.

---

## License & contact

Internal project dashboard. See `ARCHITECTURE.md` for the full Phase 1–7 design
and `MEDIA_TODO.md` for the production media backlog (hero video, posters, ffmpeg
commands and licence rules).
