# PocketPilot

Explainable Machine-Learning System for Smartphone Battery Survival, Mobile-Data Budget, and Screen-Time Overrun Prediction.

## Overview
PocketPilot is a Streamlit-based explainable machine-learning application designed to:
- Predict daily battery drain (mAh) and daily mobile-data usage (MB) from phone usage behavior.
- Estimate total screen time.
- Cluster users into neutral digital usage profiles (K-Means / GMM).
- Estimate budget-overrun risk using threshold rules and probabilistic models (quantile regression, conformal prediction, or bootstrap).
- Run a personalized what-if planner that simulates behavior changes and finds the smallest adjustment meeting user budgets.
- Explain individual and global model predictions using SHAP (SHapley Additive exPlanations).

## Dataset
- **Primary dataset**: *Mobile Device Usage and User Behavior Dataset* (700 user records, 11 columns).
- **Extension dataset (optional)**: *Mobile Usage ScreenTime Dataset* (100+ user records with unlocks, notifications, and category splits).

## System Architecture & Prevention of Data Leakage
- **Forecast Mode**: Uses only information available at prediction time (e.g., current battery %, time elapsed, expected remaining usage). Never uses realized full-day battery drain or end-of-day data usage.
- **Profile-Analysis Mode**: Uses historical metrics for descriptive clustering and profile comparison. Never presented as a forecast.
- **Leakage Prevention**: All budget-overrun labels are derived strictly after the train/test split. Preprocessing pipelines (encoders/scalers) are fit strictly on training splits and applied identically during inference.

## Project Structure
```
PocketPilot/
├── README.md
├── requirements.txt
├── .gitignore
├── streamlit_app.py
├── .streamlit/
│   └── config.toml
├── app/
│   ├── pages/
│   │   ├── 1_Daily_Phone_Planner.py
│   │   ├── 2_Will_I_Make_It.py
│   │   ├── 3_Digital_Use_Profile.py
│   │   └── 4_Model_Evaluation.py
│   └── components/
│       ├── gauges.py
│       ├── input_forms.py
│       └── charts.py
├── scripts/
│   ├── run_eda.py
│   └── trace_input.py
└── src/
    └── pocketpilot/
        ├── __init__.py
        ├── config.py
        ├── data/
        │   ├── __init__.py
        │   ├── loader.py
        │   ├── cleaning.py
        │   └── splitting.py
        ├── features/
        │   ├── __init__.py
        │   ├── engineering.py
        │   ├── preprocessing.py
        │   └── input_modes.py
        ├── models/
        │   ├── __init__.py
        │   ├── battery_model.py
        │   ├── data_usage_model.py
        │   ├── screen_time_model.py
        │   ├── clustering.py
        │   └── model_zoo.py
        ├── risk/
        │   ├── __init__.py
        │   ├── threshold_risk.py
        │   └── probabilistic_risk.py
        ├── planner/
        │   ├── __init__.py
        │   ├── scenarios.py
        │   ├── action_cost.py
        │   └── optimizer.py
        ├── explain/
        │   ├── __init__.py
        │   └── shap_utils.py
        ├── evaluation/
        │   ├── __init__.py
        │   ├── regression_metrics.py
        │   ├── classification_metrics.py
        │   ├── clustering_metrics.py
        │   └── plots.py
        └── inference/
            ├── __init__.py
            └── predictor.py
```

## Setup & Running
```bash
# Clone and enter directory
cd PocketPilot

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the App
Run locally from the project root using Python 3.12 (tested on 3.12.10):
```bash
streamlit run streamlit_app.py
```

The application provides six interactive modules in Streamlit navigation:
- **Home**: Project overview, system status, dataset summaries, limitations, and prototype disclaimer.
- **Daily Phone Planner**: Forecast-driven resource management, battery survival estimation, 3 risk gauges, and minimal intervention plans.
- **Will I Make It**: Goal-based battery survival estimation with remedial what-if scenario recommendations.
- **Digital Use Profile**: Retrospective observed usage profiling (manual entry or multi-day CSV history) and centroid comparisons.
- **Personal Fit**: Retrospective history back-test, shrunk personal factors with bootstrap ranges, unusual-day flags and a budget report card. Personalised results remain separate from the standard model outputs.
- **Model Evaluation**: Read-only runtime metrics, residual analysis, SHAP stability, planner evaluation, test audits and seeded Lab evaluation evidence.

Planner results also include a live what-if simulator, model sensitivity, training-domain support checks, a public-scenario cost/success frontier, pipeline trace and deterministic briefing. The simulator does not run the planner search while sliders move. Scenario comparisons, monthly data pacing estimates and one-page PDF/JSON exports are available from the result panels.

### Development checks and design evidence

PowerShell commands from the repository root:

```powershell
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
npm install --no-save axe-core
python -m pytest -q --cov=app --cov-report=term
python e2e/screenshots.py
python scripts/make_sample_history.py
python scripts/evaluate_extensions.py
python e2e/planner_screenshots.py
python scripts/make_icons.py
```

For Chromium/axe checks, install Playwright's Chromium and the local `axe-core` test asset. The app itself does not load remote resources. Full setup and known design limits are in [docs/ui.md](docs/ui.md); current rebuild evidence is in [docs/ui-rebuild-report.md](docs/ui-rebuild-report.md).

### Deploying to Streamlit Community Cloud
Checklist for deploying the application to Streamlit Community Cloud:
- [ ] Push local commits to your remote GitHub repository
- [ ] Select Repository: `PocketPilot` (or your repository name)
- [ ] Branch: `main`
- [ ] Main file path: `streamlit_app.py`
- [ ] In Advanced settings: select Python version `3.12`

### Known Limitations
- simulated data
- usage columns highly correlated so SHAP attributions describe the model and not causes
- Wi-Fi shift and power saving are assumptions
- survival assumes drain spread over 16 waking hours
- the app is not an operating-system battery monitor


## Rebuilt Streamlit interface

The interface is routed from `streamlit_app.py`. Run with `streamlit run streamlit_app.py`. Run tests with `python -m pytest -q`; run the real boot/browser checks with `python -m pytest tests/ui -q` after installing `requirements-dev.txt` and a compatible Chromium browser. Regenerate local icons with `python scripts/make_icons.py`; capture page screenshots with `python e2e/screenshots.py`.

Forecast and goal pages use the shared inference predictor. Digital Use Profile and Personal Fit are retrospective; Personal Fit calibration is a post-processing estimate with shrinkage and bootstrap uncertainty. Evaluation reads `reports/metrics` and `reports/figures`, including `ext_*.csv`. Known limits: daily data are simulated aggregates, SHAP and sensitivity describe model response rather than cause, Wi-Fi and power-saving effects are assumptions, and drain is spread across assumed waking hours. See [docs/lab.md](docs/lab.md), [docs/lab-engine-notes.md](docs/lab-engine-notes.md) and [docs/demo-script-lab.md](docs/demo-script-lab.md).
