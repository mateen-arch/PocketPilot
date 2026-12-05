# Path A compliance map

| Requirement | Location | Evidence/status |
|---|---|---|
| ML core tied to product | src/pocketpilot, app/pages | Real model inference called by planner and survival page |
| Algorithm justification | Home page | Short descriptions; metadata-selected regressors displayed |
| Dataset documentation | reports/metrics, Model Evaluation | Runtime CSV summary |
| Evaluation and interpretation | Model Evaluation | Runtime comparison metrics and test plots |
| Working Streamlit flow | streamlit_app.py, Planner | Streamlit navigation and engine call |
| Testing evidence | reports/testing_evidence | 117-test full suite and coverage; boot, browser and axe checks |
| Limitations | Home, forecasts, profile, docs/ui.md | Simulated aggregates, explicit assumptions, correlation and prototype disclaimer |
