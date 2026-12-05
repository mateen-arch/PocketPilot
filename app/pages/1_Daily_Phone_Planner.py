from app.components.themed_table import render_table,themed_caption
import streamlit as st
st.session_state['_pp_active_page']='p1_'
from app.state import get_artifacts,make_record,is_stale
from app.presets import PRESETS
from pocketpilot import config
from pocketpilot.inference.predictor import will_i_make_it,forecast as run_forecast,plan as run_plan
from pocketpilot.inference.formatting import format_hours,format_probability,format_clock
from pocketpilot.inference.validation import validate_inputs
from app.viewmodels import risk_view,plan_sentences
from app.components.gauges import gauge_svg
from app.components.timeline import timeline_svg
from app.components.shap_panel import render_shap_panel
from app.insights.personalized_view import calibrated_view
from app.components.lab_panels import render_lab_panels
from app.insights.trust import trust_report
from app.insights.briefing import forecast_briefing

st.title('Daily Phone Planner'); st.markdown('<p style="color:var(--ink)">Forecast your daily totals and find a lower-effort plan against your battery, data and screen-time budgets.</p>',unsafe_allow_html=True)
p=st.pills('Example inputs',options=list(PRESETS),default=next(iter(PRESETS)),format_func=lambda k: PRESETS[k].get('label',k.title()),key='p1_preset_select')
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
 dev=a.pills('Device',options=config.KNOWN_DEVICES,default='Samsung Galaxy S21',key='p1_device_model')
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
   artifacts=get_artifacts()
   engine_inputs={k:inputs[k] for k in ('device_model','app_usage_min','apps_installed','screen_on_hours')}
   user_budgets={'battery_mah':bat,'data_mb':data,'screen_hours':sb}
   user_forecast=run_forecast(artifacts,engine_inputs,user_budgets,screen_known=not estimate)
   result['forecast']=user_forecast
   plan_inputs={**engine_inputs,'screen_on_hours':user_forecast['screen_used']}
   result['plan']=run_plan(artifacts,plan_inputs,user_budgets,allow_assumptions=assumptions)
   result['budgets_used']=user_forecast['budgets_used']
  st.session_state.p1_result=make_record(inputs,result)
record=st.session_state.get('p1_result')
if record:
 stale=is_stale(record,inputs)
 if stale: st.warning('Inputs changed since this result. Press Forecast to update.')
 r=record.engine_result; f=r['forecast']; s=r['survival']; trust=trust_report(get_artifacts(),record.inputs_snapshot,f)
 st.markdown(f"<p style='color:var(--muted)'>Forecast domain support · {trust['label']}</p>",unsafe_allow_html=True)
 if trust['out_of_range']:st.warning('This input is outside what the model was trained on; treat the forecast as unreliable.')
 st.info(forecast_briefing(f,s,r.get('plan'),trust=trust))
 st.subheader('Flight summary')
 (st.success if s['expected_to_make_it'] else st.warning)(f"Verdict: {r['verdict']}")
 cols=st.columns(4); vals=[('Expected Survival Time',format_hours(s['hours_until_threshold'])),('P(Make It to Target)',format_probability(s['p_make_it'])),('Predicted Battery Drain',f"{f['predictions']['battery_mah']:.0f} mAh"),('Predicted Screen Time',f"{f['predictions']['screen_hours']:.1f} h")]
 for c,(label,value) in zip(cols,vals):
  c.metric(label,value)
  with c.popover('How computed'):
   c.write(f"{label} is read from the saved engine result. Battery and data use fitted pipelines with device, app minutes, screen hours and apps installed; survival uses the battery forecast plus your capacity, battery percentage and reserve.")
 st.markdown('### Resource budgets')
 cols=st.columns(3)
 for c,key,label,unit in zip(cols,('battery','data','screen_time'),('Battery','Data','Screen time'),('mAh','MB','h')):
  x=f['risk'][key]; v=risk_view(x); c.markdown(gauge_svg(label,x['predicted'],x['budget'],unit,v['label']),unsafe_allow_html=True);c.markdown(f"**{label}** · {v['icon']} {v['label']}\n\n{ x['predicted']:.1f} / {x['budget']:.1f} {unit}\n\nOverrun: {format_probability(x['p_overrun'])} · 80% interval {x['interval_80']}")
  with c.popover('How computed'):
   c.write(f"The {label.lower()} risk applies the fitted prediction pipeline, then compares its output with your budget using the empirical residual bundle. Watch begins at {config.WATCH_FRACTION:.0%} of budget; overrun probability and interval come from that task's residual distribution.")
 st.markdown(f"Battery timeline: {format_clock(record.inputs_snapshot['current_hour'])} → {format_clock(record.inputs_snapshot['need_until_hour'])} · estimated reserve in {format_hours(s['hours_until_threshold'])}")
 snap=record.inputs_snapshot
 factors=st.session_state.get('pp_personal_factors')
 if factors:
  personal=calibrated_view(get_artifacts(),f,factors,{'battery_mah':snap['battery_budget'],'data_mb':snap['data_mb'],'screen_hours':snap['screen_hours']},{'battery_capacity_mah':snap['battery_capacity_mah'],'current_battery_pct':snap['current_battery_pct'],'current_hour':snap['current_hour'],'need_until_hour':snap['need_until_hour'],'min_battery_pct':snap['min_battery_pct']})
  if personal:
   st.markdown('### Personalised view (uses your history)')
   themed_caption(personal['label'])
   pc=st.columns(4);pc[0].metric('Battery · personalised',f"{personal['forecast']['predictions']['battery_mah']:.0f} mAh",personal['forecast']['risk']['battery']['level']);pc[1].metric('Data · personalised',f"{personal['forecast']['predictions']['data_mb']:.0f} MB",personal['forecast']['risk']['data']['level']);pc[2].metric('Survival · personalised',format_hours(personal['survival']['hours_until_threshold']));pc[3].metric('P(make it) · personalised',format_probability(personal['survival']['p_make_it']))
 st.markdown(timeline_svg(snap['current_hour'],s['hours_needed'],s['hours_until_threshold'],s['hours_until_lower'],s['hours_until_upper']),unsafe_allow_html=True)
 if r.get('plan'):
  st.markdown('### Smallest change that keeps you within budget')
  planner=r['plan'];best=planner.get('best')
  if planner['status']=='already_within_budget': st.success('No change needed: your forecast is within all three budgets.')
  elif best:
   st.warning('Best-effort plan' if planner['status']=='not_achievable' else 'Recommended plan')
   sentences=plan_sentences(best)
   if sentences: st.markdown('\n'.join(f'- {item}' for item in sentences))
   st.markdown(f"**Before → after**  · Battery {planner['baseline']['battery_pred']:.0f} → {best['battery_pred']:.0f} mAh · Data {planner['baseline']['data_pred']:.0f} → {best['data_pred']:.0f} MB · Screen {planner['baseline']['screen_pred']:.1f} → {best['screen_pred']:.1f} h")
   st.metric('Action cost (engine score)',f"{best['action_cost']:.1f}",help=f"Design weights: app minute {config.W1_MINUTES}, power-saving {config.W2_POWER_SAVING}, Wi-Fi percentage point {config.W3_WIFI_PER_PCT_POINT}; these are action-cost weights, not learned values.")
   for key,label in [('battery','Battery'),('data','Data'),('screen_time','Screen time')]:
    risk=best['risk'][key];themed_caption(f"After plan · {label}: {risk['level']} risk, overrun {format_probability(risk['p_overrun'])}")
   if planner['status']=='not_achievable': st.error('The budgets cannot all be met by the available actions. This is the closest engine-scored option.')
  if planner.get('learned_effects_note'): themed_caption(planner['learned_effects_note'])
  for assumption in planner.get('assumptions_used',[]): themed_caption(f'Assumption: {assumption}')
  alternatives=planner.get('alternatives')
  if alternatives is not None and not alternatives.empty:
   st.markdown('#### Other engine-scored options')
   render_table(alternatives,hide_index=True)
 with st.expander('Assumptions and interpretation'):
  for assumption in s.get('assumptions',[]): st.write(f'Assumption: {assumption}')
  for assumption in r.get('plan',{}).get('assumptions_used',[]): st.write(f'Plan assumption: {assumption}')
  themed_caption('SHAP describes the fitted model response, not real-world causation. Correlated usage variables can share attribution.')
 with st.expander('Why this prediction?'):
  render_shap_panel(get_artifacts(),{**snap,'screen_on_hours':f['screen_used']})
 st.info('PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor.')
 render_lab_panels(get_artifacts(),record,'p1',{'battery_mah':snap['battery_budget'],'data_mb':snap['data_mb'],'screen_hours':snap['screen_hours']},{k:snap[k] for k in ('battery_capacity_mah','current_battery_pct','current_hour','need_until_hour','min_battery_pct')})
