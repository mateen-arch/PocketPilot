# PocketPilot Lab rebuild report

## Delivered

- Replaced the fixed light table output with an escaped, keyboard-focusable HTML table using the shared light/dark design tokens. Evaluation charts now inherit the canvas and text colors while retaining series colors.
- Replaced preset/device dropdowns with compact selectable controls where used, refined the sidebar and navigation, and added reduced-motion-aware transitions, card tilt, chart reveals and animated gauges.
- Added forecast exploration for a live what-if simulator, sensitivity chart using the real predictors, cost-versus-success frontier, training-domain support and out-of-range warnings, deterministic explanation, scenario comparison/import, PDF/JSON exports, pipeline tracing and monthly data pacing.
- Added the Personal Fit history back-test: bounded CSV input, shrunken calibration factors, bootstrap interval, unusual-day flags and retrospective budget report card. Added synthetic history and seeded extension-evaluation metrics.
- Added accessible labels and text/table alternatives for charts, new tests, browser routes, and user documentation.

## Verification

- `.venv_check\Scripts\python.exe -m pytest -q`: **130 passed** in 264.77 seconds.
- `tests/ui/test_browser_smoke.py`: **1 passed** in 178.58 seconds. This includes navigation, responsive widths, light/dark card colors, no remote requests, browser error checks and axe scans for pages and interactive result states.
- `scripts/evaluate_extensions.py` was run twice; seeded outputs were identical across the four generated `ext_*.csv` files. The test split had 60 calibration-recovery rows. Trust error ordering Low > High was unsupported because there were no Low rows. A +20% screen perturbation increased battery prediction on 60.7% of tested rows, so the UI makes no monotonicity claim.
- `scripts/package_submission.py`: archive verification passed (10.87 MB, 285 files). It reports that separate course report and presentation slides are not present.
- Targeted tests before the full suite: 27 passed. Screenshot automation was attempted but did not complete cleanly across all page/theme/viewport combinations; its partial captures are not treated as a complete screenshot gate. The existing browser smoke gate passed.

## Limits and assumptions

Personal Fit has no real individual history for validating personalized forecasts; the included sample is synthetic. The calibration factors post-process forecasts and do not retrain model weights. Monthly data pacing is a derived constant-daily-usage estimate. Trust levels are training-domain support labels rather than accuracy or confidence. Sensitivity results are model responses under one-at-a-time changes, not causal effects. Simulator Wi-Fi, power-saving and even-drain assumptions are labelled. The supplied feature list did not define F11, so no behavior was invented.

The implementation intentionally uses hover/focus motion rather than an always-moving 3D scene. The full `e2e/screenshots.py` capture matrix needs a clean rerun before relying on a complete set of refreshed screenshot evidence. The package audit still lists the academic report and slides as separate outstanding course deliverables.
