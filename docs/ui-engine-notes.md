# PocketPilot UI engine notes

## Baseline and legacy inventory
- Baseline on branch `main`: `.venv_check\Scripts\python.exe -m pytest -q` — 110 passed in 44.34 s.
- Previous Home described project, artifacts and limitations. Planner forecast budgets and survival, with p1-prefixed controls. Goal page assessed battery survival (p2 controls); Profile classified manual/history records (p3 controls); Evaluation rendered report files at import time.
- Legacy UI keys retained where practical: p1_run_btn, p1_device_model, p1_app_usage_min, p1_apps_installed, p1_estimate_screen, p1_screen_on_hours, p1_battery_capacity_mah, p1_current_battery_pct, p1_min_battery_pct, p1_current_hour, p1_need_hours, p1_battery_budget, p1_data_budget, p1_screen_budget; p2_eval_btn, p2_target_min_pct, p2_target_duration_hours and common p2 inputs; p3_classify_btn, p3_obs_app, p3_obs_screen, p3_obs_bat, p3_obs_data, p3_file_upload.
- Removed old app and page tests in commit 027a15b; restored smoke/validation tests in `tests/test_validation.py`.

## Engine contracts confirmed from source
- `predictor.load_artifacts(models_dir=None,data_dir=None)` loads regression `pipelines`, clustering bundle, risk bundles, training bounds, reference frame, metadata and warnings.
- `forecast(artifacts,inputs,budgets,screen_known=True)` returns predictions, risk, screen source/used/estimate and budgets. Inputs are device, app minutes, app count and optional screen hours. Each risk estimate carries predicted, budget, level, overrun probability, and 80/90 intervals.
- `survival(artifacts,forecast_result,capacity,current_pct,current_hour,need_until_hour,min_pct=15)` returns usable capacity, rate, survival hours/ranges, needed hours, equivalent budget, probability, expected flag, status and assumptions. Status handling in source includes already-at/below threshold and normal survival; check branch details in predictor.py.
- `plan(artifacts,inputs,budgets,safety_margin=0,allow_assumptions=True)` delegates to planner optimizer. Statuses include already_within_budget, plan_found and not_achievable; alternatives are engine DataFrames.
- `will_i_make_it(artifacts,inputs,survival_inputs,extra_budgets=None,allow_assumptions=True)` returns survival, forecast, optional plan, verdict and used budgets.
- `profile(artifacts,observed)` returns cluster id, neutral label, original-unit centroids and percentile DataFrame. `profile_history(artifacts,history_df)` returns row labels, cluster ids, mean profile, label shares and history predictions.
- `validate_inputs` checks device, app minutes [1,1440], screen [0.1,24], apps [0,500], and strictly positive budgets. `parse_history_csv(file_or_bytes,max_rows=366,max_bytes=1_000_000)` lowercases column names, requires app_usage_min, screen_on_hours, battery_mah, data_mb; date is optional; all required metrics must be strictly positive.
- Formatting helpers `format_clock`, `format_hours`, `format_probability`; SHAP `explain_one` returns contribution tuples plus prediction/base value; risk uses `assess_budget` with predicted, budget, level, p_overrun and intervals.
- Config: WATCH_FRACTION=.8; waking-hours assumption=16; planner top N=5; action weights 1.0,20.0,.5; battery capacity [1000,10000].

## Evidence inputs
Metadata: models/metadata.json. Metrics CSVs and headers are inventoried in `reports/metrics/*.csv`; figures are in `reports/figures/`. The implementation reads these runtime artifacts in Model Evaluation.
