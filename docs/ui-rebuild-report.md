# PocketPilot UI rebuild report

## Summary
The legacy Streamlit interface was replaced by a multi-page Streamlit entry point and a working first-pass UI on `feat/ui-rebuild`. The real inference bundle powers prediction and profiling flows; evaluation reads project report files. The baseline passed 110 tests; after rebuild the current suite passes 90 tests.

## Git
- Branch: feat/ui-rebuild
- Safety tag: backup/ui-before-rebuild
- Commit: 027a15b chore(ui): remove previous Streamlit UI
- Remaining implementation is uncommitted.

## Requirements and evidence
| Area | State | Evidence |
|---|---|---|
| Baseline | PASS | 110 passed in 44.34s |
| Phase 1 Streamlit shell/home | PARTIAL | `test_streamlit_app_smoke` passed; compileall passed |
| Planner | PARTIAL | real `will_i_make_it` call; no comprehensive engine/UI numeric contract |
| Will I Make It | PARTIAL | real engine call, limited controls and no stale record |
| Digital Use Profile | PARTIAL | real profile/profile_history calls; CSV upload path implemented |
| Model Evaluation | PARTIAL | report CSV and figure tabs with runtime metadata |
| Current tests | PASS | 90 passed in 42.66s |
| Import smoke | PASS | `pocketpilot import ok` with src path |
| Real server boot health | UNVERIFIED | server invocation rejected by command policy |
| Browser E2E, axe, screenshots | UNVERIFIED | not run |
| Fresh clone packaging | UNVERIFIED | not run |
| Coverage, lint, type checks | UNVERIFIED | not run |

## Files
Created `streamlit_app.py`, `app/` UI modules and pages, `tests/test_validation.py`, `docs/ui-engine-notes.md`, `docs/ui.md`, and `docs/path-a-compliance.md`. Legacy `app/` and page tests were removed in the UI deletion commit.

## Important deviations and remaining work
The implementation does not yet meet the full visual/accessibility acceptance list or complete all specified page features. Planner alone uses `ResultRecord` staleness; other pages need consistent stale-result handling. Old non-UI CSV parser tests should be restored from the deleted test module. The theme is a first pass, dynamic/static favicon assets, developer design page, boot test, browser suite, screenshots, sample data, and full detailed compliance inventory remain outstanding. Do not treat this branch as a final course submission until these checks are performed.

## Commands verified
- `.venv_check\Scripts\python.exe -m pytest -q` — 90 passed in 42.66s.
- `.venv_check\Scripts\python.exe -m compileall -q app streamlit_app.py` — completed without output.
- `.venv_check\Scripts\python.exe -c "import sys;sys.path.insert(0,'src');import pocketpilot;print('pocketpilot import ok')"` — pocketpilot import ok.
- Attempted PowerShell server health probe on port 8599; command blocked by environment policy before execution.
