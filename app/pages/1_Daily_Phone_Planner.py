import streamlit as st
from app.state import get_artifacts,make_record,is_stale
from app.presets import PRESETS
from pocketpilot import config
from pocketpilot.inference.predictor import will_i_make_it
from pocketpilot.inference.formatting import format_hours,format_probability,format_clock
from pocketpilot.inference.validation import validate_inputs
from app.viewmodels import risk_view,plan_sentences
from app.components.gauges import gauge_svg

st.title('Daily Phone Planner'); st.caption('Forecast your daily totals and find a lower-effort plan against your battery, data and screen-time budgets.')
p=st.selectbox('Example inputs',list(PRESETS),format_func=lambda k: PRESETS[k].get('label',k.title()),key='p1_preset_select')
if st.button('Apply preset',key='p1_apply_preset_btn'):
 values=PRESETS[p]
 mapping={'device_model':'device_model','app_usage_min':'app_usage_min','apps_installed':'apps_installed','screen_on_hours':'screen_on_hours','battery_capacity_mah':'battery_capacity_mah','current_battery_pct':'current_battery_pct','min_battery_pct':'min_battery_pct','current_hour':'current_hour','data_mb':'data_budget','screen_hours':'screen_budget'}
 for source,target in mapping.items():
  if source in values: st.session_state['p1_'+target]=values[source]
 if 'need_until_hour' in values and 'current_hour' in values: st.session_state['p1_need_hours']=values['need_until_hour']-values['current_hour']
 st.session_state.setdefault('p1_battery_budget',1800.0)
 st.rerun()
with st.form('planner'):
 a,b,c=st.columns(3)
 dev=a.selectbox('Device',config.KNOWN_DEVICES,key='p1_device_model',index=config.KNOWN_DEVICES.index('Samsung Galaxy S21'))
 app=a.number_input('App use today (min)',1,1440,240,key='p1_app_usage_min')
 apps=a.number_input('Apps installed',0,500,45,key='p1_apps_installed')
 estimate=a.checkbox('Estimate screen time',key='p1_estimate_screen')
 screen=a.number_input('Screen-on hours',.1,24.,5.,key='p1_screen_on_hours',disabled=estimate)
 cap=b.number_input('Battery capacity (mAh)',1000,10000,4000,key='p1_battery_capacity_mah')
 pct=b.number_input('Battery now (%)',1,100,75,key='p1_current_battery_pct')
 reserve=b.number_input('Reserve (%)',0,99,15,key='p1_min_battery_pct')
 cur=b.number_input('Current hour',0.,47.,16.,key='p1_current_hour')
 dur=b.number_input('Hours needed',.5,24.,8.,key='p1_need_hours')
 bat=c.number_input('Battery daily budget (mAh)',1.,10000.,1800.,key='p1_battery_budget')
 data=c.number_input('Mobile data budget (MB)',1.,100000.,1000.,key='p1_data_budget')
 sb=c.number_input('Screen-time target (h)',.1,24.,6.,key='p1_screen_budget')
 assumptions=c.checkbox('Allow assumption-based actions',True,key='p1_allow_assumptions')
 run=st.form_submit_button('Forecast',key='p1_run_btn')
inputs={'device_model':dev,'app_usage_min':app,'apps_installed':apps,'screen_on_hours':screen,'screen_known':not estimate,'battery_capacity_mah':cap,'current_battery_pct':pct,'min_battery_pct':reserve,'current_hour':cur,'need_until_hour':cur+dur,'battery_budget':bat,'data_mb':data,'screen_hours':sb,'allow_assumptions':assumptions}
if run:
 errs=validate_inputs(dev,app,screen if not estimate else 5.,apps,bat,data,sb)
 if pct<=reserve: errs.append(f'Current battery is already at or below your {reserve:.0f}% reserve.')
 if errs:
  for e in errs: st.error(e)
 else:
  with st.spinner('Running the forecast…'):
   result=will_i_make_it(get_artifacts(),{k:inputs[k] for k in ('device_model','app_usage_min','apps_installed','screen_on_hours','screen_known')},{k:inputs[k] for k in ('battery_capacity_mah','current_battery_pct','current_hour','need_until_hour','min_battery_pct')},{'data_mb':data,'screen_hours':sb},assumptions)
  st.session_state.p1_result=make_record(inputs,result)
record=st.session_state.get('p1_result')
if record:
 if is_stale(record,inputs): st.warning('Inputs changed since this result. Press Forecast to update.')
 r=record.engine_result; f=r['forecast']; s=r['survival']; st.subheader('Flight summary')
 (st.success if s['expected_to_make_it'] else st.warning)(f"Verdict: {r['verdict']}")
 cols=st.columns(4); vals=[('Expected Survival Time',format_hours(s['hours_until_threshold'])),('P(Make It to Target)',format_probability(s['p_make_it'])),('Predicted Battery Drain',f"{f['predictions']['battery_mah']:.0f} mAh"),('Predicted Screen Time',f"{f['predictions']['screen_hours']:.1f} h")]
 for c,(label,value) in zip(cols,vals):c.metric(label,value)
 st.markdown('### Resource budgets')
 cols=st.columns(3)
 for c,key,label,unit in zip(cols,('battery','data','screen_time'),('Battery','Data','Screen time'),('mAh','MB','h')):
  x=f['risk'][key]; v=risk_view(x); c.markdown(gauge_svg(label,x['predicted'],x['budget'],unit,v['label']),unsafe_allow_html=True);c.markdown(f"**{label}** · {v['icon']} {v['label']}\n\n{ x['predicted']:.1f} / {x['budget']:.1f} {unit}\n\nOverrun: {format_probability(x['p_overrun'])} · 80% interval {x['interval_80']}")
 st.markdown(f"Battery timeline: {format_clock(inputs['current_hour'])} → {format_clock(inputs['need_until_hour'])} · estimated reserve in {format_hours(s['hours_until_threshold'])}")
 if r.get('plan'):
  st.markdown('### Smallest change that keeps you within budget')
  st.write(' · '.join(plan_sentences(r['plan'].get('recommended_plan') or {})) or r['plan']['status'])
  if 'alternatives' in r['plan']: st.dataframe(r['plan']['alternatives'],hide_index=True)
 with st.expander('Assumptions and interpretation'):
  st.write('Survival uses an even-drain assumption across waking hours. Wi-Fi and power-saving actions are assumptions, not learned effects.')
 st.info('PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor.')
