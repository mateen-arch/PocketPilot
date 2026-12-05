# PocketPilot Lab features

All forecast values remain supplied by `src/pocketpilot`. The Lab modules call the public predictor, risk, scenario, action-cost and pipeline-trace functions. The UI's orange/teal deltas include signs and arrows; chart points also have a table or text alternative. These tools do not use network calls or language models.

## F1 — Glass-box trace

**Purpose and inputs:** open Under the hood on a saved Planner or Will I Make It result. It traces the exact device, usage, screen mode and apps input sent to the saved battery, data and screen pipelines.

**Method:** `app/insights/trace_view.py` reuses `inference.trace.trace_pipeline`. It shows actual transformed pipeline stages, feature names/values, model metadata and raw predictions, residual risk bundles and 80/90 intervals, survival arithmetic, scenario-grid size, bounds counts, planner action-cost weights, chosen plan and excluded leakage columns. Streamlit 1.67 `st.popover` buttons expose the arithmetic behind result tiles and gauges. `st.tabs(..., on_change="rerun")` plus each tab's `open` property gates the heavy panel work; the simulator alone uses `st.fragment`.

**Limitations:** model metadata is artifact-wide, not a per-row refit. Pipeline stages explain computation, not causal effects. Errors opening a trace become a calm availability message.

**Evidence:** `tests/test_lab_insights.py::test_trace_and_trust_use_real_forecast`; `app/insights/trace_view.py`; `src/pocketpilot/inference/trace.py`.

**What this does NOT claim:** trace stages do not prove the model is correct or that a feature causes battery drain.

## F2 — Live what-if simulator

**Purpose and inputs:** app minutes to cut, extra screen hours to cut, Wi-Fi share and power-saving toggle, initialized at the saved forecast.

**Method:** `app/insights/simulator.py` calls public `evaluate_scenarios`, `forecast`, `assess_budget`, `survival` and `action_cost`. The post-prediction Wi-Fi and power-saving effects exactly follow the public planner evaluator. The planner search is not run per slider change. App and screen controls are clamped by observed training bounds. Cost is `W1_MINUTES × (app cut + 60 × screen cut) + W2_POWER_SAVING × power-saving + W3_WIFI_PER_PCT_POINT × (100 × Wi-Fi share)`; current weights are 1.0, 20.0 and 0.5. Wi-Fi, power-saving and even drain are labelled assumptions. Measured warm `simulate()` median was 105.6 ms and p95 107.6 ms over five repetitions on this machine, below the 300 ms target.

**Limitations:** the simulator inherits the planner's scenario model and assumptions. A model-estimated screen value is used as the what-if starting point.

**Evidence:** `tests/test_lab_insights.py::test_simulator_baseline_matches_engine_and_levers`; `docs/lab-engine-notes.md`.

**What this does NOT claim:** adjusted values are not a promise of real phone behavior or an OS reading.

## F3 — Sensitivity

**Purpose and inputs:** 10%, 20% or 30% one-at-a-time changes to app use, screen use and installed apps, plus all five supported devices. Estimated-screen mode skips the screen perturbation.

**Method:** every variant calls the real `forecast()` and `survival()` APIs. Numeric changes are clamped to validation ranges and observed training bounds; the output table flags clamps. The tornado chart can rank battery, data, screen or survival deltas. The chart caption explicitly says correlated model inputs make the result non-causal.

**Limitations:** effects are model response under one-input-at-a-time perturbations. Held-out testing found a +20% screen input raised battery predictions for 60.7% of rows, so PocketPilot makes no monotonicity promise.

**Evidence:** `tests/test_lab_insights.py::test_sensitivity_matches_direct_engine`, `::test_sensitivity_estimated_screen_skip_and_clamps`; `reports/metrics/ext_sensitivity_sanity.csv`.

**What this does NOT claim:** the largest bar is not the real-world cause of drain.

## F4 — Domain support

**Purpose and inputs:** a High/Medium/Low domain-support badge, ranges and percentiles for app, screen and installed-app inputs, similar-row counts on the same device and all devices, held-out interval coverage, and model MAE/RMSE/R² including MAE relative to this prediction.

**Method:** reference split min/max and percentiles define range status. Outer 5% is Near edge. Similar rows are within ±20% app and screen use; fewer than 10 rows caps support at Medium. Any outside-range input is Low. These constants are in `app/insights/trust.py` and documented in comments. The badge is a support category, never a probability. Outside-range input also creates a warning on the standard result.

**Limitations:** the held-out test split produced no Low rows, so error ordering for Low versus High could not be established. Medium had higher data MAE than High in the extension check. UI wording therefore treats levels as training-domain support only, not error ranking or confidence.

**Evidence:** `tests/test_lab_insights.py::test_trace_and_trust_use_real_forecast`; `reports/metrics/ext_trust_validity.csv`.

**What this does NOT claim:** High support does not guarantee low error; the level is not a probability.

## F5 — Deterministic briefing

**Purpose and inputs:** a short sentence set from forecasts, budget overrun risk, survival probability and available plan.

**Method:** `app/insights/briefing.py` is a deterministic template. It names the highest engine risk, daily predictions, survival under the even-drain assumption and plan state. Optional sensitivity and support inputs can contribute a model-response and support sentence.

**Limitations:** the briefing is concise and omits detail available in the trace and risk panels.

**Evidence:** `tests/test_lab_insights.py::test_briefing_uses_supplied_engine_numbers`.

**What this does NOT claim:** it is not generated reasoning or causal advice.

## F6 — Cost versus survival frontier

**Purpose and inputs:** the public 224-row planner grid and current survival inputs.

**Method:** `build_scenario_grid()` and `evaluate_scenarios()` produce model results; `action_cost()` supplies cost; `survival()` and the battery residual bundle supply P(make it). The Pareto rule retains non-dominated lower-cost/higher-probability points. Invalid training-bound rows remain visible as X markers, while the cost slider selects from in-bound rows. The optimizer's recommended row is ringed when present. The frontier flattening constant is `FLATTENING_GAIN_PER_COST=0.001` (less than 0.1 percentage point of P per cost unit).

**Limitations:** action-cost weights are design choices; Wi-Fi and power-saving effects remain assumptions. The frontier is a finite grid, not a continuous optimum.

**Evidence:** `tests/test_lab_insights.py::test_frontier_ties_and_cost`; implementation in `app/components/lab_panels.py` and `app/insights/frontier.py`.

**What this does NOT claim:** a lower action score is not a user-preference judgment.

## F7 — Scenario comparison

**Purpose and inputs:** save up to three named slider scenarios per browser session and compare recomputed engine outputs.

**Method:** `app/insights/scenarios_store.py` caps JSON input at 500,000 bytes and three scenarios, rejects unknown keys, validates device and numeric ranges, and requires a 1–80 character name. Imported predictions are ignored; each scenario is passed through the engine again. `app/components/themed_table.py` HTML-escapes dynamic values.

**Limitations:** session state is local to the current Streamlit session; names and scenarios are not accounts or permanent storage.

**Evidence:** `tests/test_lab_insights.py::test_scenario_json_strict_and_limited`.

**What this does NOT claim:** an imported result is trusted or executable code.

## F8 — Monthly data pacing

**Purpose and inputs:** package data remaining, days left and today's daily data forecast.

**Method:** allowance is `data left / days left`; coverage days are `data left / daily forecast`; run-out offset is a ceiling in days if today's pace exceeds the remainder. Days left accepts 1–366. The result is labelled derived estimate and exposes no monthly probability.

**Limitations:** every remaining day is assumed to match today's model forecast; risk intervals are daily, not monthly.

**Evidence:** `tests/test_lab_insights.py::test_monthly_boundaries`.

**What this does NOT claim:** monthly probability or a calendar guarantee.

## F9 — Personal Fit

**Purpose and inputs:** validated history CSV, device, apps installed, battery capacity context and three budget thresholds.

**Method:** `parse_history_csv` keeps the existing 366-row/1 MB limits and validation. Each day is forecast with actual battery/data excluded from its inputs. Ratios are `median(actual / model prediction)` and shrink toward 1 with `n/(n+K)`, K=5. The factor is clipped to 0.5–2.0; at least 5 days are required. A seeded 1,000-resample bootstrap returns the 90% range. Actual values outside per-day engine 90% intervals are marked unusual. Budget counts compare actual history values with entered thresholds. The sample CSV is synthetic, seeded, contains a known 15% common multiplicative bias and one injected unusual day; the K=5 shrinkage means the displayed factor is about 12%, not 15%.

**Limitations:** no real per-person dataset exists for validating personalized forecasts. Battery capacity is context only because the trained model predicts mAh/day. The synthetic sample is explicitly labelled and is not a real user.

**Evidence:** `tests/test_lab_insights.py::test_calibration_seeded_backtest_and_small_n`; `tests/test_lab_insights.py::test_personalized_view_is_separate_postprocessing`; `scripts/make_sample_history.py`; `docs/sample_history_biased.csv`.

**What this does NOT claim:** it does not retrain a phone-specific model or establish future accuracy.

## F10 — PDF and JSON exports

**Purpose and inputs:** current immutable ResultRecord and model metadata.

**Method:** `app/insights/export_pdf.py` uses pinned matplotlib `PdfPages` for a single A4 page and includes inputs, outputs, risks, survival, assumptions, support label and prototype disclaimer. Long device labels are truncated at 52 characters and other narrative fields have documented short limits in the renderer. JSON includes the saved inputs, outputs and metadata; non-finite numbers are rejected.

**Limitations:** the PDF reflects the standard forecast snapshot; optional personal post-processing remains a separately labelled panel.

**Evidence:** `tests/test_lab_insights.py::test_pdf_and_json_export_one_page`.

**What this does NOT claim:** export formatting changes model outputs.

## F11 — Not specified

The supplied feature plan defines no F11. No F11 behavior was invented.

## F12 — Extension evaluation

**Purpose and inputs:** held-out test rows plus seeded synthetic multiplicative biases.

**Method:** `scripts/evaluate_extensions.py` writes calibration recovery, trust-label error, sensitivity sign and standard-versus-personalized interval coverage CSVs under `reports/metrics/ext_*.csv`. `reports/metrics/ext_*.csv` are consumed at runtime by Model Evaluation's Lab evaluation tab. Seed is 20261205.

**Limitations:** synthetic bias recovery tests the estimator under chosen perturbations; it does not substitute for real user histories. The test shows screen-time battery response is positive only 60.7% of the rows, and trust error ordering is not supported for the available labels.

**Evidence:** generated CSVs in `reports/metrics/`; run `python scripts/evaluate_extensions.py` to regenerate.

**What this does NOT claim:** simulated results are evidence of user-level accuracy.
