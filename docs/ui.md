# PocketPilot interface

Run from the repository root with `streamlit run streamlit_app.py`. Streamlit is the only app runtime. The navigation, shared shell, theme, page guard, state records and design page registry are in `streamlit_app.py`, `app/navigation.py`, `app/ui/shell.py` and `app/guard.py`.

## Page flows

- **Daily Phone Planner** predicts resource use against user-entered battery, mobile-data and screen-time budgets; checks battery survival; and calls the engine planner for a smallest-cost plan or best-effort alternatives.
- **Will I Make It** combines the same engine forecasts with a user time horizon and reserve target.
- **Digital Use Profile** classifies observed days only. It supports manual percentile/centroid comparisons and bounded CSV history with daily labels and trends. Profile output is never a forecast input.
- **Model Evaluation** reads the available saved metrics, figures, residuals, model metadata and test evidence at runtime, with an interpretation for each section.

Both forecast pages save immutable input snapshots and show a stale-result warning after inputs change. The top-level render guard catches page errors and offers page-scoped reset. Model artifacts are cached with `st.cache_resource`; history parsing is cached. SHAP is loaded only when its panel is opened.

## Theme, motion and accessibility

Appearance and reduced-motion controls live in the sidebar. The app follows the browser's color-scheme preference; the appearance switch can force the dark palette. Reduced motion defaults on and follows `prefers-reduced-motion`. SVG gauges have meter roles and accessible values; the percentile and radar charts have accessible names. The app uses local assets and the browser test asserts no off-host requests.

The browser axe gate checks five routed pages at 390 px in light and dark, then Planner and survival result states and CSV-history output. To run it, install `requirements-dev.txt`, install local Playwright Chromium, and place `axe.min.js` at `node_modules/axe-core/axe.min.js`; axe is intentionally not an app dependency. Evidence and screenshots live under `reports/testing_evidence/` and `docs/screenshots/ui/`.

## Data and safety notes

The profile view is retrospective only. Profile labels are neutral. SHAP describes the fitted model response and is not a real-world causal explanation. Wi-Fi shifts, power-saving multipliers, waking-hour assumptions and even drain are labeled as assumptions. The prototype disclaimer is shown throughout the product.

Uploaded histories are limited by engine validation to 366 rows and 1 MB. User-controlled strings are escaped before HTML rendering. Do not add remote scripts, fonts, images or analytics.

## Known design limits

The current release has responsive theming, a reduced-motion control, accessible gauges, result staleness, guards, designed empty/error copy and a development-only component gallery. The full animated signature sequence, dynamic favicon/title, self-hosted type family and a recorded keyboard-only audit are not implemented or verified. Streamlit's built-in page transitions and skeleton timing are renderer controlled; screenshots wait for the page's form or tab content before capture.
