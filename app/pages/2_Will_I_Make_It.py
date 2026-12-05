import streamlit as st
from app.state import get_artifacts
from pocketpilot import config
from pocketpilot.inference.predictor import will_i_make_it
from pocketpilot.inference.formatting import format_hours,format_probability
st.title('Will I Make It?')
with st.form('goal'):
 dev=st.selectbox('Device',config.KNOWN_DEVICES,key='p2_device_model',index=config.KNOWN_DEVICES.index('Samsung Galaxy S21')); app=st.number_input('App use (min)',1,1440,240,key='p2_app_usage_min'); screen=st.number_input('Screen hours',.1,24.,5.,key='p2_screen_on_hours'); apps=st.number_input('Apps installed',0,500,45,key='p2_apps_installed'); cap=st.number_input('Capacity mAh',1000,10000,4000,key='p2_battery_capacity_mah'); pct=st.number_input('Battery now %',1,100,75,key='p2_current_battery_pct'); reserve=st.number_input('Target reserve %',0,99,25,key='p2_target_min_pct'); cur=st.number_input('Current hour',0.,47.,16.,key='p2_current_hour'); dur=st.number_input('Hours needed',.5,24.,6.,key='p2_target_duration_hours'); allow=st.checkbox('Allow assumption actions',True); go=st.form_submit_button('Evaluate',key='p2_eval_btn')
if go:
 if pct<=reserve: st.error('Goal already violated: current battery is at or below target reserve.')
 else: st.session_state.p2_result=will_i_make_it(get_artifacts(),{'device_model':dev,'app_usage_min':app,'screen_on_hours':screen,'apps_installed':apps},{'battery_capacity_mah':cap,'current_battery_pct':pct,'current_hour':cur,'need_until_hour':cur+dur,'min_battery_pct':reserve},allow_assumptions=allow)
if 'p2_result' in st.session_state:
 r=st.session_state.p2_result;s=r['survival'];(st.success if s['expected_to_make_it'] else st.warning)(r['verdict']);st.metric('Expected Survival Time',format_hours(s['hours_until_threshold']));st.metric('P(Make It to Target)',format_probability(s['p_make_it']))
