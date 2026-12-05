# PocketPilot UI rebuild report

## Status
The feature branch contains a working five-page Streamlit app tied to the real model bundle. Planner and Will I Make It are implemented against real engine functions with result staleness, risk budgets, timelines, opt-in SHAP, and action-plan details. Digital Use Profile now renders cached manual results, stale-input messages, neutral cluster labels, percentile/radar/centroid comparisons, parsed CSV history shares, per-day labels/downloads and a faceted daily trend. Model Evaluation now has data, regression, SHAP, clustering, risk, planner, and testing tabs that read all available report CSVs and figures, with a held-out MAE interpretation and source-aware missing-file messages. The lengthy original specification includes advanced UX requirements that remain unimplemented; see the outstanding list below.

## Git
Branch `feat/ui-rebuild`; safety tag `backup/ui-before-rebuild`. Commits: `027a15b chore(ui): remove previous Streamlit UI`; `883176f feat(ui): rebuild Streamlit product interface`; `122e73c feat(ui): add responsive product shell and verification`; later commit contains the latest page refinement and evidence work.

## Verified
- Baseline before UI deletion: 110 passed in 44.34 s.
- Latest full suite: **105 passed in 150.25 s**, `pytest --cov=app`: **88% overall**. Gauge and pure view-model helpers are 100%; render guard remains untested (0%).
- Real app boot test: Streamlit health `ok`, root HTTP 200, no traceback/deprecation output.
- Chromium test: five pages × two color schemes at 390 px; no horizontal scroll, JS page errors or external network requests. Local axe-core found zero serious/critical findings across those pages and schemes.
- Screenshot set: 20 PNGs at 390/1440, light/dark in `docs/screenshots/ui/`; Home screenshot was visually inspected after hiding Streamlit toolbar.
- Package script built an archive and passed its internal structure verification. Its audit calls out missing separate report, slides, pipeline PNG and hosted URL.
- Fresh clone on commit `bd4deed`: 105 passed in 101.79 s; inference smoke predicted 1524.90 mAh. Evidence is saved in reports/testing_evidence/fresh_clone_check.txt.
- Saved test outputs and inventory are in `reports/testing_evidence/`.

## Implemented
Streamlit routing, product shell, light/dark CSS, reduced-motion control, local icon files, cached real artifacts, input hashing and stale warnings on the two forecast/goal paths, real prediction and profile inference, budget gauges with accessible meter labels, runtime metadata and evaluation artifacts, CSV validation and download, local browser/axe tests, icon/screenshot scripts, demo guide and a pipeline SVG.

## Remaining gaps from original detailed request
No `POCKETPILOT_DEV=1` design review page; Planner and Will I Make It include an opt-in SHAP view, SVG survival timeline, user-budget forecast, engine-driven plan and best-effort/alternatives summaries; the profile history and manual percentile/radar/trend views are implemented; Model Evaluation covers the available artifact files, though some captions remain concise; universal render guard and designed reset/loading/error states are incomplete; motion signature animations and theme toggle are not complete; result-state screenshots, contrast-ratio computation and keyboard-only path are not covered. Axe was installed locally for accessibility scans and serious/critical contrast issues on the Planner result were corrected; axe is not an app dependency. The UI rebuild still requires this work before claiming it satisfies every design specification.

## Reproducible commands
- `.venv_check\\Scripts\\python.exe -m pytest -q --cov=app --cov-report=term`
- `.venv_check\\Scripts\\python.exe scripts/save_test_evidence.py`
- `.venv_check\\Scripts\\python.exe scripts/check_fresh_clone.py`
- `.venv_check\\Scripts\\python.exe scripts/package_submission.py`
- `.venv_check\\Scripts\\python.exe e2e/screenshots.py`
