from app.components.themed_table import render_table
import streamlit as st
import pandas as pd
from pathlib import Path
import html
from app.state import get_artifacts
from app.insights.calibration import personal_fit
from pocketpilot.inference.validation import parse_history_csv

st.session_state['_pp_active_page']='p5_'

def themed_caption(text):
    st.markdown(f'<p style="color:var(--muted)">{html.escape(str(text))}</p>',unsafe_allow_html=True)

st.title('Personal Fit')
st.markdown('<p style="color:var(--ink)">Retrospective back-test: compare your logged days with the population model, then optionally show a separate calibrated view.</p>',unsafe_allow_html=True)
st.info('This is retrospective analysis. History is compared against forecasts; actual battery and data values are never used as forecast inputs. This cannot establish a validated per-person model from population data.')
demo=Path(__file__).resolve().parents[2]/'docs'/'sample_history_biased.csv'
if demo.exists():
    st.download_button('Download synthetic demo history (known 15% bias)',demo.read_bytes(),file_name='sample_history_biased_SYNTHETIC.csv',mime='text/csv',help='Generated from model predictions with a fixed seed, known bias and one injected unusual day; it is not real user data.')
    themed_caption('Synthetic demo data: seeded 15% multiplicative bias with one injected unusual day. The shrinkage rule means the displayed personal factor is intentionally closer to 1 than the raw 15% bias.')
st.download_button('Download history CSV template',b'date,app_usage_min,screen_on_hours,battery_mah,data_mb\n2026-12-01,210,4.5,1450,720\n',file_name='pocketpilot_history_template.csv',mime='text/csv')
with st.form('p5_fit_form'):
    a,b=st.columns(2)
    device=a.pills('Device model',['Google Pixel 5','OnePlus 9','Samsung Galaxy S21','Xiaomi Mi 11','iPhone 12'],default='Samsung Galaxy S21',key='p5_device',width='stretch')
    apps=a.number_input('Apps installed',0,500,45,key='p5_apps')
    capacity=a.number_input('Battery capacity (mAh)',1000,10000,4000,key='p5_capacity')
    battery_budget=b.number_input('Battery budget (mAh)',1.,10000.,1800.,key='p5_battery_budget')
    data_budget=b.number_input('Mobile data budget (MB)',1.,100000.,1000.,key='p5_data_budget')
    screen_budget=b.number_input('Screen-time target (h)',.1,24.,6.,key='p5_screen_budget')
    upload=st.file_uploader('Upload daily history CSV',type=['csv'],key='p5_history')
    run=st.form_submit_button('Compare history',key='p5_run_btn')
if run:
    if upload is None: st.warning('Choose a CSV history file first.')
    else:
        try:
            history=parse_history_csv(upload.getvalue())
            result=personal_fit(get_artifacts(),history,device,int(apps),{'battery_mah':battery_budget,'data_mb':data_budget,'screen_hours':screen_budget})
            result['device_model']=device;result['apps_installed']=int(apps);result['battery_capacity_mah']=int(capacity)
            st.session_state.p5_result=result
            st.session_state.pp_personal_factors={k:v['factor'] for k,v in result['factors'].items() if v['factor'] is not None}
        except ValueError as error: st.error(f'Could not analyze this history: {error}')
result=st.session_state.get('p5_result')
if result:
    st.subheader(f"Back-test across {result['days']} days")
    themed_caption(f"Reference device context: {result.get('device_model','')} · {result.get('apps_installed',0)} apps · {result.get('battery_capacity_mah',0)} mAh capacity. Capacity does not alter the population model's daily mAh forecast.")
    cols=st.columns(2)
    for col,key,label,unit in ((cols[0],'battery','Battery drain','mAh'),(cols[1],'data','Mobile data','MB')):
        item=result['factors'][key]
        if item['factor'] is None:
            col.warning(f"Need at least {item['minimum_days']} days to estimate this reliably.")
        else:
            pct=(item['factor']-1)*100;lo,hi=item['interval_90']
            direction='higher' if pct>=0 else 'lower'
            col.metric(f'{label} factor',f"{item['factor']:.2f}×",f"{pct:+.0f}% vs model")
            themed_caption(f"On this history, {label.lower()} is about {abs(pct):.0f}% {direction} than the model expects ({lo:.2f}–{hi:.2f}× 90% bootstrap range), based on {result['days']} days. Shrinkage weight: {item['shrinkage_weight']:.2f}.")
    themed_caption('Personalised factors are an estimate with a seeded bootstrap range; they post-process predictions and do not change the trained models.')
    st.subheader('Budget report card')
    counts=result['budget_counts']
    if counts:
        st.write(f"Days over your budgets: battery {counts['battery']} of {result['days']}, data {counts['data']} of {result['days']}, screen time {counts['screen_time']} of {result['days']}.")
        import plotly.graph_objects as go
        hist=result['history'];labels=hist['date'].dt.strftime('%b %d').tolist() if 'date' in hist else [str(i+1) for i in range(len(hist))]
        flags=[hist['battery_over_budget'].astype(int).tolist(),hist['data_over_budget'].astype(int).tolist(),hist['screen_over_budget'].astype(int).tolist()]
        flags.append((hist['battery_unusual']|hist['data_unusual']).astype(int).tolist())
        text=[[('Unusual' if i==3 and x else 'In range' if i==3 else 'Over' if x else 'Within') for x in row] for i,row in enumerate(flags)]
        fig=go.Figure(go.Heatmap(z=flags,x=labels,y=['Battery','Data','Screen time','Model range'],text=text,texttemplate='%{text}',colorscale=[[0,'#1d786d'],[.5,'#1d786d'],[.5001,'#bc654e'],[1,'#bc654e']],zmin=0,zmax=1,showscale=False,hovertemplate='%{y} · %{x}: %{text}<extra></extra>'))
        theme=getattr(st.context,'theme',{}) or {};dark=theme.get('type')=='dark' or st.session_state.get('dark_mode',False)
        fig.update_layout(template='plotly_dark' if dark else 'plotly_white',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=240,margin=dict(l=10,r=10,t=10,b=45),xaxis={'tickangle':-45})
        st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
        themed_caption('Calendar-style budget report; cells say Within, Over or Unusual so colour is not the only signal. Unusual observations are outside a model 90% range; dates are history, not future predictions.')
    st.subheader('Unusual days')
    unusual=result['unusual_days']
    if unusual.empty: st.success('No logged days fell outside the model’s 90% prediction ranges for battery or data.')
    else:
        display=unusual.copy()
        display['Note']='Unusual day: actual value fell outside the model 90% range'
        render_table(display)
    with st.expander('Back-test rows and model predictions'):
        render_table(result['history'])
    st.download_button('Download back-test CSV',result['history'].to_csv(index=False),file_name='pocketpilot_personal_fit.csv',mime='text/csv')
else:
    st.markdown('### Start with your own history')
    st.write('Use the same required columns as Digital Use Profile: app_usage_min, screen_on_hours, battery_mah and data_mb. An optional date column adds calendar context.')
st.info('PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor.')
