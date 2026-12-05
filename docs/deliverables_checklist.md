# PocketPilot Deliverables Checklist

Status of all academic and technical project deliverables for PocketPilot:

- [x] **Source Code**: Fully implemented, documented, and typed Python & Streamlit codebase (data pipeline, regression models, clustering, probabilistic risk calibration layer, what-if action planner, SHAP explainability utilities, UI components, and 4-page Streamlit application).
- [x] **Evaluation Evidence**: Saved empirical benchmark tables in `reports/metrics/` (model comparison, residual tables across device models and operating systems, clustering quality and centroid profiles, probabilistic calibration tables, planner solvability audits, exploratory data analysis summaries) and visualizations in `reports/figures/`.
- [x] **Test Evidence**: Automated pytest suite with 117 passing tests and 90% `app/` coverage on the latest run; saved run logs and inventory are in `reports/testing_evidence/`.
- [x] **Fresh-Clone Check**: Automated clean-environment verification in `scripts/check_fresh_clone.py` executing full pytest suite and model inference on a local git clone, logged in `reports/testing_evidence/fresh_clone_check.txt`.
- [x] **Packaging Script**: Automated packaging and verification script in `scripts/package_submission.py` enforcing clean directory hierarchy, deliverable audits, and exclusion guards.
- [ ] **Project Report**: Final comprehensive technical paper and viva defense report (`docs/report/`).
- [ ] **Presentation Slides**: Slide deck summarizing system architecture, benchmark findings, and methodology (`docs/slides/`).
- [x] **Pipeline Diagram**: Pipeline architecture SVG and PNG (`docs/diagrams/pipeline.svg`, `docs/diagrams/pipeline.png`).
- [ ] **Video-Free Live Demo Walkthrough**: Interactive viva presentation guide without recorded video dependencies.
- [x] **UI Screenshots**: 20 routed-page screenshots plus 8 Planner input/result captures in `docs/screenshots/ui/` (5 pages, 2 widths, 2 color schemes).
- [x] **Deliverable Zip Archive**: Archive built and verified by `scripts/package_submission.py`; audited missing separate course report/slides/live URL.
- [ ] **Live Streamlit Community Cloud URL**: Active deployment URL on Streamlit Community Cloud.
