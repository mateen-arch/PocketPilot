# PocketPilot interface

Run from repository root: `streamlit run streamlit_app.py` (PowerShell and Unix). The Streamlit router is the only runtime. Artifacts are cached once with `st.cache_resource`; report CSVs use Streamlit data caching. Prediction pages call the inference predictor.

`ResultRecord` stores an immutable snapshot, stable hash, creation timestamp, engine output and view model. `is_stale` compares canonical JSON hashes. Planner uses this stale check; other pages should be extended to use the same contract before release.

Theme and layout CSS live in `app/ui/shell.py`; widgets and navigation use Streamlit. HTML is limited to constant brand/CSS markup. Reduced motion is enabled by default in the sidebar. Streamlit renderer behavior and custom favicon support depend on the installed Streamlit version.

Profile analysis is retrospective. Never use persona outputs as forecast inputs. SHAP explains the fitted model and is not causal. Wi-Fi shifting, power saving and even drain across waking hours are assumptions.

CSV history is bounded by engine validation to 366 rows and 1 MB. Do not add remote scripts, fonts or images. The current interface is a research prototype and is not an OS battery monitor.
