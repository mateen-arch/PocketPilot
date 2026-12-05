import streamlit as st
st.session_state['_pp_active_page']='home'
from app.state import get_artifacts
from pocketpilot import config
from pathlib import Path
st.title('PocketPilot · Will your phone make it through the day?')
st.write('PocketPilot forecasts daily battery, mobile data and screen time, then tests practical changes against your budgets.')
try:
 a=get_artifacts(); st.success('Inference artifacts loaded and ready')
 st.markdown('### How PocketPilot works')
 st.markdown('Public daily records → cleaning and feature engineering → battery, data and screen-time models → budget risk intervals → what-if planning')
 st.markdown('### Why these algorithms')
 meta=a.get('metadata',{})
 for task in ('battery','data','screen_time'):
  model=meta.get(task,{}).get('selected_model','model metadata unavailable')
  st.markdown(f"**{task.replace('_',' ').title()} — {model}.** Uses daily behavior and device inputs to estimate resource use; the estimate supports budget and survival decisions.")
 st.markdown('**K-Means** groups retrospective daily averages into neutral intensity profiles. **Empirical conformal residuals** estimate budget overrun risk and prediction intervals. The what-if optimizer compares feasible usage adjustments by action cost.')
 st.markdown('### System status')
 for w in a.get('warnings',[]): st.info(w)
 st.caption(f"Known devices: {', '.join(config.KNOWN_DEVICES)}")
except Exception as e: st.error(f'Artifacts are unavailable: {e}')
st.markdown('### Limits')
st.write('The dataset is simulated daily aggregate behavior. Wi-Fi and power-saving effects and even drain across waking hours are assumptions. SHAP explains model behavior, not real-world causes; usage features are strongly correlated. This is not a phone sensor or OS battery monitor.')
st.info('PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor.')
