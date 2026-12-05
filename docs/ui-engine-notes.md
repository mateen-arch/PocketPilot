# Algorithm and engine notes

## Runtime facts and code contracts
- `predictor.load_artifacts(models_dir=None,data_dir=None)` loads three sklearn pipelines, clustering bundle, risk bundles, training bounds, processed training reference, metadata, and version warnings.
- `forecast(artifacts,inputs,budgets,screen_known=True)` returns resource predictions, risk dictionaries, screen source/used/model estimate, and budgets. Risk values expose predicted, budget, level, overrun probability and 80/90 intervals.
- `survival(artifacts,forecast_result,capacity,current_pct,current_hour,need_until_hour,min_pct=15)` returns usable mAh, hourly drain, expected/range survival hours, hours needed, equivalent daily battery budget, P(make it), expected flag, status and assumptions. Observed statuses are `ok` and `already_at_or_below_threshold`.
- `plan(artifacts,inputs,budgets,safety_margin=0,allow_assumptions=True)` delegates search to the optimizer. Statuses: `already_within_budget`, `plan_found`, `not_achievable`; outputs include a recommended plan when found, alternatives DataFrame, assumptions and learned-effects note, and best-effort when infeasible.
- `will_i_make_it(artifacts,inputs,survival_inputs,extra_budgets=None,allow_assumptions=True)` combines forecast/survival/planning and returns verdict and used budgets.
- `profile(artifacts,observed)` returns cluster id, neutral label, centroid table and percentile report. `profile_history(artifacts,history_df)` returns row labels, cluster ids, average profile, label shares and history predictions.
- `validate_inputs` checks known device, 1..1440 app minutes, .1..24 screen hours, 0..500 apps, and positive resource budgets. `parse_history_csv(file_or_bytes,max_rows=366,max_bytes=1_000_000)` lowercases names; requires `app_usage_min`, `screen_on_hours`, `battery_mah`, `data_mb`; accepts optional date/timestamp/datetime/day; required measures must be strictly positive.
- Formatters are `format_clock`, `format_hours`, `format_probability`. `explain_one` returns a list of `(feature,value,shap_value)` contributions, prediction and base value. `assess_budget` returns predicted, budget, level, p_overrun and interval fields.
- `WATCH_FRACTION=.8`, `WAKING_HOURS=16` (assumption), planner alternatives top N=5, weights 1.0/20.0/0.5, capacity domain 1000..10000 mAh.

The project's metric CSV names and schemas remain in `reports/metrics`; figures remain in `reports/figures`. Forecast pages must remain independent of retrospective profile classification.
