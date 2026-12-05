from pathlib import Path
import json,pandas as pd,streamlit as st
ROOT=Path(__file__).resolve().parents[2]
def render():
 st.title('Model Evaluation'); tabs=st.tabs(['Dataset & limits','Regression models','Explainability','Profiles','Risk layer','What-if planner','Testing'])
 with tabs[0]: st.dataframe(pd.read_csv(ROOT/'reports/metrics/eda_ds1_summary.csv')); st.image(str(ROOT/'reports/figures/eda_ds1_correlation.png'))
 with tabs[1]:
  m=json.loads((ROOT/'models/metadata.json').read_text())
  for task,label in [('battery','Battery Drain'),('data','Data Consumption'),('screen_time','Screen Time')]:
   st.subheader(label);st.dataframe(pd.read_csv(ROOT/f'reports/metrics/model_comparison_{task}.csv'));st.write(f"Selected {m[task]['selected_model']}; test MAE {m[task]['test_metrics']['mae']:.1f}, lower means smaller typical error.");st.image(str(ROOT/f'reports/figures/predicted_vs_actual_{task}.png'))
 with tabs[2]: st.write('SHAP explains model behavior, not real world causes.');st.image(str(ROOT/'reports/figures/shap_summary_battery.png'))
 with tabs[3]: st.dataframe(pd.read_csv(ROOT/'reports/metrics/clustering_quality.csv'));st.image(str(ROOT/'reports/figures/clustering_pca.png'))
 with tabs[4]: st.dataframe(pd.read_csv(ROOT/'reports/metrics/risk_classification.csv'));st.dataframe(pd.read_csv(ROOT/'reports/metrics/risk_interval_coverage.csv'))
 with tabs[5]: st.dataframe(pd.read_csv(ROOT/'reports/metrics/planner_solvability.csv'))
 with tabs[6]: st.write('Baseline: 110 passed before UI rebuild.')
render()
