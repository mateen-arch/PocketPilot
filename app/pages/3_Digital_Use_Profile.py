import streamlit as st
from app.state import get_artifacts
from pocketpilot.inference.predictor import profile,profile_history
from pocketpilot.inference.validation import parse_history_csv
import pandas as pd
st.title('Digital Use Profile');st.caption('Retrospective analysis only, not forecasts.')
a,b=st.tabs(['Manual entry','CSV history'])
with a:
 with st.form('manual'):
  x=st.number_input('App minutes',1.,1440.,240.,key='p3_obs_app');y=st.number_input('Screen hours',.1,24.,5.,key='p3_obs_screen');z=st.number_input('Battery mAh',1.,10000.,1800.,key='p3_obs_bat');w=st.number_input('Data MB',1.,100000.,1000.,key='p3_obs_data');go=st.form_submit_button('Classify',key='p3_classify_btn')
 if go:
  try: st.session_state.p3_result=profile(get_artifacts(),{'app_usage_min':x,'screen_on_hours':y,'battery_mah':z,'data_mb':w})
  except ValueError as e: st.error(str(e))
 if 'p3_result' in st.session_state:
  r=st.session_state.p3_result;st.success('Assigned Behavioral Persona: '+r['profile_label']);st.dataframe(r['percentile_report']);st.dataframe(r['centroid_table'])
with b:
 f=st.file_uploader('History CSV',type=['csv'],key='p3_file_upload')
 if f:
  try:
   df=parse_history_csv(f.getvalue());r=profile_history(get_artifacts(),df);st.subheader('Average profile');st.success(r['average_profile']['profile_label']);st.dataframe(r['average_profile']['percentile_report'],hide_index=True);st.subheader('Share of days by profile');st.dataframe(pd.DataFrame([{'Persona':k,'Share of days':v} for k,v in r['label_shares'].items()]),hide_index=True);st.subheader('Daily profile labels');labels=pd.DataFrame({'Date':df['date'] if 'date' in df else range(1,len(df)+1),'Persona':r['row_labels']});st.dataframe(labels,hide_index=True);st.download_button('Download row labels',labels.to_csv(index=False),file_name='pocketpilot_profile_labels.csv',mime='text/csv')
  except ValueError as e:st.error(str(e))
st.info('Profiles describe usage intensity in simulated reference data and are not a health or addiction assessment.')
