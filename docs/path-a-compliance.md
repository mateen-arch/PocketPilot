# Path A compliance map

| Requirement | Location | Evidence/status |
|---|---|---|
| ML core tied to product | src/pocketpilot, app/pages | Real model inference called by planner and survival page |
| Algorithm justification | Home page | Short descriptions; metadata-selected regressors displayed |
| Dataset documentation | reports/metrics, Model Evaluation | Runtime CSV summary |
| Evaluation and interpretation | Model Evaluation | Runtime comparison metrics and test plots |
| Working Streamlit flow | streamlit_app.py, Planner | Streamlit navigation and engine call |
| Testing evidence | reports/testing_evidence | 130-test full suite; browser navigation and axe checks passed; coverage not remeasured |
| Limitations | Home, forecasts, profile, docs/ui.md | Simulated aggregates, explicit assumptions, correlation and prototype disclaimer |
| Forecast explainability | Planner and Will I Make It tabs | Fitted pipeline stages, metadata, residual risk, survival arithmetic and leakage exclusions |
| Interactive system behavior | Simulator and Sensitivity tabs | Public scenario evaluation and one-at-a-time real-model perturbation; no planner search during slider interaction |
| Evidence and uncertainty | Trust and Lab evaluation panels | Training range, nearby-row counts, held-out intervals/errors and seeded extension metrics |
| Retrospective personalization | Personal Fit page | Existing CSV validator, model back-test, shrunk factors, uncertainty range, unusual observations and budget counts |
| Reproducibility and communication | Scripts and docs/lab.md | Seeded sample history/evaluations, downloadable report and seven-minute viva plan |
