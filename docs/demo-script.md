# Viva walkthrough

1. Home: explain the daily aggregate prediction pipeline and the separation between forecasts and retrospective profiles.
2. Planner: select “student” and apply it. The example represents a Galaxy S21 at 38% charge at 16:00, target 22:00, 700 MB data and 15% reserve. Click Forecast; read the verdict, survival probability, three risk gauges and recommended changes from the actual model output.
3. Explainability: model attribution explains the fitted estimator and is not causal. The current compact UI does not yet provide local SHAP plots; use the stored evaluation figures for the project explanation.
4. Will I Make It: use current charge 95%, target reserve 90%, and 8 hours to show an already-violated goal; then try a normal reserve and compare the computed survival result.
5. Digital Use Profile: manually enter positive daily values or upload a CSV with app_usage_min, screen_on_hours, battery_mah, data_mb. Explain that labels describe simulated reference usage, not a health assessment.
6. Model Evaluation: inspect the held-out model comparison, risk interval evidence and planner solvability tables. Compare every displayed model metric with `models/metadata.json` and the corresponding CSV.

All prediction numbers are generated from the bundled seeded model artifacts and are environment-dependent within the declared serialized bundle.
