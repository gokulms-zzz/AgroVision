# Deploying AgroVision

Two supported routes:

1. **Streamlit Cloud** (recommended) — free, no Docker, deploys straight from GitHub.
2. **Docker** — Hugging Face Spaces, Render, or any host that runs containers.

Pick one. You do not need both.

---

## Route 1 — Streamlit Cloud (recommended)

These are click-by-click steps. Expect ~5 minutes plus a one-time first-boot model
training (~2–4 minutes) the first time the app starts.

### 1. Create a GitHub repository

1. Go to https://github.com and sign in (create an account if you don't have one).
2. Click the **+** icon (top right) → **New repository**.
3. Repository name: `agrovision-dashboard` (or any name you like).
4. Set it to **Public** (required for the free Streamlit Cloud tier).
5. **Do not** initialize with a README, .gitignore, or license — this repo already has them.
6. Click **Create repository**.

### 2. Push the local project to GitHub

Open a terminal in `C:\Users\gokul\Downloads\AgroVision_Dashboard` and run:

```powershell
git init
git add .
git commit -m "Initial AgroVision release"
git branch -M main
git remote add origin https://github.com/<your-username>/agrovision-dashboard.git
git push -u origin main
```

Replace `<your-username>` with your GitHub username. If you already have a remote, just `git push`.

### 3. Sign in to Streamlit Cloud

1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Authorise Streamlit to access your repositories when prompted.

### 4. Create the app

1. Click **New app** (or the **+** button).
2. Fill in the deploy form:

   | Field | Value |
   |-------|-------|
   | Repository | `<your-username>/agrovision-dashboard` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL / subdomain | `agrovision-dashboard` (or your preferred name) |

3. Under **Advanced settings** → **Python version**, choose **3.13** (the repo pins Python 3.13; do not use 3.11 because `numpy`, `xgboost` and `shap` require >=3.12).
4. Click **Deploy**.

### 5. Wait for the build

Streamlit Cloud will:

1. Clone your repo.
2. Install the exact pins from `requirements.txt`.
3. Detect `.streamlit/config.toml` (static serving + theme).
4. Start the app.

The **first launch** retrains the ~256 MB context-prior model because that file is too large to commit to GitHub. You'll see a "Training context model on first boot (one time)…" spinner. Subsequent launches load the saved model instantly.

### 6. Open the app

Click the app URL Streamlit gives you (e.g. `https://agrovision-dashboard-<random>.streamlit.app`).

---

## Route 2 — Docker fallback (Hugging Face Spaces / Render / any host)

Use this if you prefer a container or want to self-host.

### Build locally

```powershell
docker build -t agrovision:latest .
docker run -p 8501:8501 agrovision:latest
```

Open `http://localhost:8501`. The first start retrains the context model with a spinner.

### Hugging Face Spaces

1. Create a new Space at https://huggingface.co/spaces.
2. Choose **Docker** as the SDK.
3. Connect your GitHub repo (`<your-username>/agrovision-dashboard`).
4. HF Spaces will build the `Dockerfile` and expose the app on port 8501.
5. Set the Space to **Public**. First boot retrains the context model.

**Memory trade-off:** training the context model needs roughly 1–2 GB RAM during the
first boot. Pick a Space/plan with at least 2 GB; after training the running app
uses far less.

### Render

1. Create a **Web Service** on https://render.com.
2. Connect your GitHub repo.
3. Set:
   - Runtime: **Docker**
   - Build command: `docker build -t agrovision:latest .`
   - Start command: `docker run -p 8501:8501 agrovision:latest`
   - Port: `8501`
4. Render builds and deploys. First boot retrains the context model.

### Notes common to all Docker hosts

- The `Dockerfile` uses `python:3.13-slim`.
- Large model files (`models/*.joblib`) are excluded from the image via
  `.dockerignore` and regenerated on first boot.
- `static/` media (posters, icons, manifest) is committed and served through
  Streamlit's static-serving (`enableStaticServing = true`).

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Build fails on `numpy`/`xgboost`/`shap` | Python version must be 3.13 (not 3.11). |
| App shows "Context-prior artifact not found" | First-boot training is running; wait for the spinner, then refresh. |
| Missing video/font/image | Static files must be committed to GitHub; check `git status`. |
| Logs | Streamlit Cloud: click the app → **Manage app** → **Logs**. |

---

## Verify it's live

The app is healthy when `https://<your-subdomain>.streamlit.app` returns the crop
recommendation form with no error banners and the hero banner loads.
