"""Opt-in local SHAP explanations; the library import stays off initial paint."""
import pandas as pd
import streamlit as st
from app.components.themed_table import render_table

def render_shap_panel(artifacts,inputs):
    st.caption('SHAP attributes the fitted model output; it does not establish real-world causes. Usage inputs are strongly correlated.')
    tasks=[('battery','Battery Drain','mAh'),('data','Data Consumption','MB'),('screen_time','Screen Time','h')]
    tabs=st.tabs([x[1] for x in tasks])
    for tab,(key,label,unit) in zip(tabs,tasks):
        with tab:
            if st.button(f'Explain {label.lower()}',key=f'p1_shap_{key}'):
                row={k:inputs[k] for k in ('device_model','app_usage_min','apps_installed')}
                if key!='screen_time':row['screen_on_hours']=inputs['screen_on_hours']
                try:
                    from pocketpilot.explain.shap_utils import explain_one
                    result=explain_one(artifacts['pipelines'][key],pd.DataFrame([row]),top_k=5)
                    st.caption(f"Model output: {result['prediction']:.2f} {unit} · baseline: {result['base_value']:.2f} {unit}")
                    frame=pd.DataFrame([{'Feature':c[0],'Input value':str(c[1]),'SHAP contribution':c[2]} for c in result['contributions']])
                    render_table(frame,hide_index=True,label=f'{label} local SHAP contributions')
                except ValueError as exc:st.info(f'Local explanation unavailable: {exc}')
