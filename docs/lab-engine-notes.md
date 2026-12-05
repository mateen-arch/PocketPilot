# Lab engine audit

Audit completed on 2026-12-05 against the checked-in engine and artifacts.

## Artifact shapes observed

- `artifacts["training_bounds"]` has exactly `app_usage_min`, `screen_on_hours`, `app_min`, and `screen_min`; current values are 30.0 and 1.0 for the corresponding minima. The planner supplies lower bounds only.
- `artifacts["reference_df"]` includes `device_model`, `app_usage_min`, `screen_on_hours`, `apps_installed`, `battery_mah`, `data_mb`, plus user_id, OS, age, gender and behavior_class. Personal Fit does not use realised battery or data as forecast inputs.
- `build_scenario_grid()` returns 224 rows and columns `app_cut_min`, `screen_cut_hours`, `wifi_share`, `power_saving`, `n_levers`, `is_assumption_based`. `evaluate_scenarios(base, grid, pipelines, bounds)` publicly returns scenario lever values, `new_app`, `new_screen`, predictions and `within_bounds`. Per-scenario survival is provided by the public `predictor.survival`; budget risk by `risk.probabilistic_risk.assess_budget`.
- `trace_pipeline(pipeline, X_raw)` returns an ordered list of dictionaries with `step_name`, `class_name`, `output_type`, `output_shape`, `feature_names`, and `output_row`. Each target's final record contains its actual prediction and the trace verifies equality with `pipeline.predict`.
- Each risk bundle contains `task`, `variant`, `rho`, a 560-element `residuals` ndarray, `n_residuals`, `floor_value`, and `seed`. `assess_budget` returns predicted, budget, deterministic risk level, overrun probability and 80%/90% intervals.
- Model metadata has `selected_model`, `best_params`, `raw_features`, `forecast_features`, CV MAE mean/std, held-out MAE/RMSE/R2, sklearn version, random seed and training date per model.

## Warm engine timing

Measured in this Windows environment after loading artifacts and warming each function; 30 repetitions, median and p95 in milliseconds:

| Call | Median | p95 |
|---|---:|---:|
| `forecast()` | 54.341 | 65.141 |
| `survival()` | 0.244 | 0.257 |
| `will_i_make_it()` | 51.633 | 54.381 |

The engine’s `will_i_make_it()` only invokes planner search if its survival decision is negative. Sensitivity uses direct `forecast()` plus `survival()` calls so slider or perturbation updates do not search the planner grid. Planner and Will I Make It pages remain restricted from profile classification calls.

## Adaptations and constraints

- The reference dataframe does contain realised `battery_mah` and `data_mb`; those columns are used only as retrospective targets in Personal Fit and are excluded from the per-day forecast feature dictionaries.
- `training_bounds` does not provide maximums, so range checks and perturbation upper clamps use the reference split's observed maxima.
- Full grid evaluation is public. Feasibility flags indicate training-bound validity, while survival probability comes from the engine's residual risk bundle.
- The initial browser accessibility scan found Streamlit's horizontal table scroll wrappers were not keyboard-focusable. Read-only data tables now use a local HTML table with a named, focusable scroll region and theme tokens.
- The F12 held-out check found the injected +20% screen-time input increased battery predictions for 60.7% of rows, not close to 100%. The model response is reported as measured; no monotonicity claim is made.
- Low-support trust-label ordering could not be established because the held-out set produced no Low rows. The UI describes these labels as training-domain support checks, not accuracy/confidence levels. Medium rows had larger data MAE than High rows in this evaluation.
