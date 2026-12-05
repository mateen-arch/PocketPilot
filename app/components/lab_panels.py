"""Interactive, theme-aware analysis panels shared by the forecast pages."""
from __future__ import annotations
from app.components.themed_table import render_table,themed_caption
from app.components.gauges import gauge_svg
from app.components.shap_panel import render_shap_panel
import time
import pandas as pd
import streamlit as st
from app.insights.sensitivity import sensitivity, sensitivity_takeaway
from app.insights.trust import trust_report
from app.insights.trace_view import trace_forecast
from app.insights.briefing import forecast_briefing
from app.insights.simulator import simulate
from app.insights.frontier import pareto_frontier,best_under_cost,frontier_is_flattening
from app.insights.monthly import monthly_projection
from app.insights.scenarios_store import add_scenario,validate_scenarios
from app.insights.export_pdf import flight_pdf,flight_json
import json
from pocketpilot.planner.scenarios import build_scenario_grid,evaluate_scenarios
from pocketpilot.planner.action_cost import action_cost
from pocketpilot.inference.predictor import survival
from pocketpilot import config

def _apply_daily_allowance(widget_key, value):
    st.session_state[widget_key]=float(value)

def _reset_simulation(page_prefix):
    for suffix in ('sim_app_cut','sim_screen_cut','sim_wifi','sim_power'):
        st.session_state.pop(f'{page_prefix}_{suffix}',None)

def _plotly_template():
    theme=getattr(st.context,'theme',{}) or {}
    return 'plotly_dark' if theme.get('type')=='dark' or st.session_state.get('dark_mode',False) else 'plotly_white'


@st.fragment
def _simulator(artifacts, snap, forecast_result, baseline_survival, budgets, page_prefix, screen_known):
    bounds=artifacts.get('training_bounds',{})
    app_min=max(1,int(bounds.get('app_min',bounds.get('app_usage_min',1))))
    screen_min=max(.1,float(bounds.get('screen_min',bounds.get('screen_on_hours',.1))))
    screen_base=float(forecast_result['screen_used'])
    themed_caption('Each control applies engine scenario evaluation; Wi-Fi share and power saving are assumptions. No planner search runs while you adjust controls.')
    c1,c2,c3=st.columns(3)
    app_cut=c1.slider('App minutes to cut',0,max(0,int(snap['app_usage_min'])-app_min),0,step=1,key=f'{page_prefix}_sim_app_cut')
    screen_cut=c2.slider('Extra screen hours to cut',0.,max(0.,round(screen_base-screen_min,1)),0.,step=.1,key=f'{page_prefix}_sim_screen_cut')
    wifi=c3.slider('Mobile data moved to Wi-Fi · assumption',0.,max(config.PLANNER_WIFI_SHARES),0.,step=.05,key=f'{page_prefix}_sim_wifi')
    power=st.toggle('Power-saving multiplier · assumption',value=False,key=f'{page_prefix}_sim_power')
    started=time.perf_counter()
    try:
        result=simulate(artifacts,{'device_model':snap['device_model'],'app_usage_min':snap['app_usage_min'],'apps_installed':snap['apps_installed'],'screen_on_hours':screen_base},budgets,
            {k:snap[k] for k in ('battery_capacity_mah','current_battery_pct','current_hour','need_until_hour','min_battery_pct')},int(app_cut),float(screen_cut),float(wifi),bool(power))
    except ValueError as e:
        st.warning(str(e));return
    elapsed=(time.perf_counter()-started)*1000
    f,s=result['forecast'],result['survival']; base=forecast_result
    themed_caption(f'Engine update: {elapsed:.0f} ms on this run · action cost {result["action_cost"]:.1f}')
    if app_cut==0 and screen_cut==0 and wifi==0 and not power: st.success('Baseline position: simulator values match the saved forecast.')
    cols=st.columns(4)
    for col,key,label,unit in zip(cols,('battery','data','screen_time'),('Battery','Mobile data','Screen time'),('mAh','MB','h')):
        r=f['risk'][key];old=base['predictions'][{'battery':'battery_mah','data':'data_mb','screen_time':'screen_hours'}[key]];delta=r['predicted']-old
        status='Likely exceed' if r['predicted']>=r['budget'] else 'Watch' if r['predicted']>=config.WATCH_FRACTION*r['budget'] else 'Safe'
        col.markdown(gauge_svg(label,r['predicted'],r['budget'],unit,status),unsafe_allow_html=True)
        col.metric(label,f"{r['predicted']:.0f} {unit}" if unit!='h' else f"{r['predicted']:.1f} h",f"{'↑' if delta>0 else '↓' if delta<0 else '→'} {delta:+.1f} {unit}")
    cols[3].metric('Estimated survival',f"{s['hours_until_threshold']:.1f} h",f"{'↑' if s['hours_until_threshold']>=baseline_survival['hours_until_threshold'] else '↓'} {s['hours_until_threshold']-baseline_survival['hours_until_threshold']:+.1f} h")
    if all(f['risk'][k]['predicted']<=f['risk'][k]['budget'] for k in ('battery','data','screen_time')) and s['p_make_it']>=.5:
        st.success('This combination stays within the three resource budgets and reaches the selected target.')
    themed_caption(f"P(make it to target): {s['p_make_it']:.0%} · {result['assumptions'] and '; '.join(x for x in result['assumptions'] if x) or 'No assumption levers enabled.'}")
    st.button('Reset to baseline',key=f'{page_prefix}_sim_reset',on_click=_reset_simulation,args=(page_prefix,))
    scenario_name=st.text_input('Save this combination as a scenario',key=f'{page_prefix}_scenario_name',max_chars=80)
    if st.button('Save as scenario',key=f'{page_prefix}_save_scenario'):
        try:
            item={'name':scenario_name,'inputs':{'device_model':snap['device_model'],'app_usage_min':snap['app_usage_min'],'screen_on_hours':screen_base,'apps_installed':snap['apps_installed']},'app_cut_min':int(app_cut),'screen_cut_hours':float(screen_cut),'wifi_share':float(wifi),'power_saving':bool(power),'action_cost':result['action_cost'],'forecast':f['predictions'],'survival':s}
            st.session_state[f'{page_prefix}_scenarios']=add_scenario(st.session_state.get(f'{page_prefix}_scenarios',[]),item)
            st.success('Scenario saved for this session.')
        except ValueError as error:st.warning(str(error))


def render_lab_panels(artifacts, record, page_prefix, budgets, survival_inputs):
    snap=record.inputs_snapshot;result=record.engine_result;f=result['forecast'];s=result['survival']
    st.markdown('### Explore this forecast')
    tabs=st.tabs(['Summary','Simulator','Sensitivity','Plan trade-off','Trust','Under the hood'],key=f'{page_prefix}_lab_tabs',on_change='rerun')
    if tabs[0].open:
        st.write('The flight summary and briefing above are the standard engine forecast. The panels beside this tab explore that same saved ResultRecord.')
        themed_caption(f"Current run created {record.created_at}; edits to the inputs trigger the page's stale-result warning.")
        summary_trust=trust_report(artifacts,snap,f)
        st.download_button('Download flight plan (PDF)',flight_pdf(record,summary_trust['label'],summary_trust['reasons']),file_name='pocketpilot_flight_plan.pdf',mime='application/pdf',key=f'{page_prefix}_pdf_export')
        st.download_button('Download result (JSON)',flight_json(record,artifacts.get('metadata')),file_name='pocketpilot_result.json',mime='application/json',key=f'{page_prefix}_json_export')
    if tabs[1].open: _simulator(artifacts,snap,f,s,budgets,page_prefix,bool(snap.get('screen_known',True)))
    if tabs[2].open:
        themed_caption('Bars show how this MODEL responds one input at a time. Inputs are correlated (0.93 to 0.98), so this is not a causal claim.')
        pct=st.segmented_control('Perturbation size',[10,20,30],default=20,key=f'{page_prefix}_sensitivity_pct',format_func=lambda x:f'{x}%')
        metric=st.segmented_control('Rank by',['battery_delta','data_delta','screen_delta','survival_delta'],default='battery_delta',key=f'{page_prefix}_sensitivity_metric',format_func=lambda x:x.replace('_delta','').replace('_',' ').title())
        with st.spinner('Running one-at-a-time real-model comparisons…'):
            frame=sensitivity(artifacts,{k:snap[k] for k in ('device_model','app_usage_min','apps_installed','screen_on_hours','screen_known')},budgets,survival_inputs,snap.get('screen_known',True),int(pct))
        st.write(sensitivity_takeaway(frame,metric))
        fig_data=frame.dropna(subset=[metric]).sort_values(metric)
        import plotly.graph_objects as go
        fig=go.Figure(go.Bar(x=fig_data[metric],y=fig_data['input']+' · '+fig_data['change'],orientation='h',text=fig_data[metric].map(lambda x:f'{x:+.1f}'),textposition='outside',marker_color=['#ef8e7c' if x<0 else '#53c7b7' for x in fig_data[metric]]))
        fig.update_layout(template=_plotly_template(),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=max(300,34*len(fig_data)),margin=dict(l=10,r=60,t=20,b=30),xaxis_title=metric.replace('_delta',' delta').replace('_',' '),yaxis_title='Input')
        st.plotly_chart(fig,width='stretch',config={'displayModeBar':False});render_table(frame)
    if tabs[3].open:
        themed_caption('Points show engine-evaluated action cost against survival probability. Lower cost and higher probability define the Pareto frontier; assumption levers are explicitly marked.')
        grid=build_scenario_grid(); evaluated=evaluate_scenarios({'device_model':snap['device_model'],'app_usage_min':snap['app_usage_min'],'screen_on_hours':f['screen_used'],'apps_installed':snap['apps_installed']},grid,artifacts['pipelines'],artifacts['training_bounds'])
        costs=action_cost(evaluated); rows=[]
        recommendation=(result.get('plan') or {}).get('best')
        for i,row in evaluated.iterrows():
            surv=survival(artifacts,float(row['battery_pred']),survival_inputs['battery_capacity_mah'],survival_inputs['current_battery_pct'],survival_inputs['current_hour'],survival_inputs['need_until_hour'],survival_inputs['min_battery_pct'])
            is_recommended=bool(recommendation and int(recommendation.get('app_cut_min',-1))==int(row.app_cut_min) and float(recommendation.get('screen_cut_hours',-1))==float(row.screen_cut_hours) and float(recommendation.get('wifi_share',-1))==float(row.wifi_share) and bool(recommendation.get('power_saving'))==bool(row.power_saving))
            rows.append({'action_cost':float(costs.iloc[i]),'p_make_it':surv['p_make_it'],'app_cut_min':row.app_cut_min,'screen_cut_hours':row.screen_cut_hours,'wifi_share':row.wifi_share,'power_saving':row.power_saving,'assumption':row.is_assumption_based,'within_bounds':row.within_bounds,'recommended':is_recommended})
        data=pd.DataFrame(rows);front=pareto_frontier(data)
        import plotly.graph_objects as go
        fig=go.Figure();fig.add_trace(go.Scatter(x=data.action_cost,y=data.p_make_it,mode='markers',name='All engine scenarios',text=data.apply(lambda r:f"App cut {r.app_cut_min} min · screen cut {r.screen_cut_hours} h · Wi-Fi {r.wifi_share:.0%}{' (assumption)' if r.assumption else ''}{' · power-saving assumption' if r.power_saving else ''}",axis=1),hovertemplate='%{text}<br>Cost %{x:.1f}<br>P(make it) %{y:.1%}<extra></extra>',marker={'color':'#65827a','size':6,'opacity':.4,'symbol':data.within_bounds.map(lambda x:'circle' if x else 'x')}));fig.add_trace(go.Scatter(x=front.action_cost,y=front.p_make_it,mode='lines+markers',name='Pareto frontier',line={'color':'#55c9b7','width':3},marker={'size':9}));noop=data[(data.app_cut_min==0)&(data.screen_cut_hours==0)&(data.wifi_share==0)&(~data.power_saving)]
        if not noop.empty:fig.add_trace(go.Scatter(x=noop.action_cost,y=noop.p_make_it,mode='markers+text',name='Do nothing',text=['Do nothing'],textposition='bottom right',marker={'symbol':'diamond','size':12,'color':'#f0b35d'}))
        recommended=data[data.recommended]
        if not recommended.empty:fig.add_trace(go.Scatter(x=recommended.action_cost,y=recommended.p_make_it,mode='markers+text',name='Optimizer recommendation',text=['Recommended plan'],textposition='top center',marker={'symbol':'circle-open','size':20,'line':{'color':'#f0b35d','width':3}}))
        fig.update_layout(template=_plotly_template(),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',xaxis_title='Action cost (engine score)',yaxis_title='P(make it)',yaxis_tickformat='.0%',height=390)
        st.plotly_chart(fig,width='stretch',config={'displayModeBar':False});render_table(front)
        max_cost=float(data.action_cost.max())
        cap=st.slider('I can accept an action cost up to X',0.,max(1.,max_cost),max(1.,max_cost*.5),key=f'{page_prefix}_frontier_cost')
        reachable=best_under_cost(data[data.within_bounds],cap)
        if reachable is not None:st.write(f"Best reachable P(make it): {reachable.p_make_it:.0%} at action cost {reachable.action_cost:.1f}; app cut {reachable.app_cut_min:.0f} min, screen cut {reachable.screen_cut_hours:.1f} h, Wi-Fi {reachable.wifi_share:.0%}{' (assumption)' if reachable.assumption else ''}.")
        if frontier_is_flattening(front):themed_caption('Past this point extra effort buys almost nothing (defined as <0.1 percentage point of survival probability per action-cost unit on the last frontier step).')
        themed_caption('Scenario levers use Wi-Fi and power-saving assumptions from the planner. The survival estimate uses the engine’s even-drain assumption.')
        uploaded=st.file_uploader('Import scenario JSON (recomputed through the engine)',type=['json'],key=f'{page_prefix}_scenario_import')
        if uploaded:
            try:
                imported=validate_scenarios(uploaded.getvalue())
                st.session_state[f'{page_prefix}_scenarios']=imported
                st.success(f'Loaded {len(imported)} scenario(s); imported result values are ignored and recalculated.')
            except ValueError as error:st.error(f'Could not import scenarios: {error}')
        saved=st.session_state.get(f'{page_prefix}_scenarios',[])
        if saved:
            compare=[]
            for item in saved[:3]:
                try:
                    recalculated=simulate(artifacts,item['inputs'],budgets,survival_inputs,item['app_cut_min'],item['screen_cut_hours'],item['wifi_share'],item['power_saving'])
                    ff,ss=recalculated['forecast'],recalculated['survival']
                    compare.append({'Scenario':item['name'],'Battery (mAh)':round(ff['predictions']['battery_mah'],1),'Data (MB)':round(ff['predictions']['data_mb'],1),'Screen (h)':round(ff['predictions']['screen_hours'],2),'Survival (h)':round(ss['hours_until_threshold'],2),'P(make it)':round(ss['p_make_it'],3),'Action cost':round(recalculated['action_cost'],1)})
                except (ValueError,KeyError):continue
            if compare:
                st.markdown('#### Saved scenario comparison')
                render_table(pd.DataFrame(compare),hide_index=True)
                st.download_button('Export scenarios as JSON',json.dumps(saved,indent=2),file_name='pocketpilot_scenarios.json',mime='application/json',key=f'{page_prefix}_scenario_export')
    if tabs[4].open:
        report=trust_report(artifacts,snap,f)
        st.markdown(f"### Training-domain support · {report['label']}")
        themed_caption('Transparent heuristic based on training-range membership and distance to reference rows; this is neither an accuracy label nor a calibrated confidence score.')
        render_table(pd.DataFrame(report['checks']));st.info(report['coverage_note'])
    if tabs[5].open:
        themed_caption('Real pipeline trace for this saved forecast. Realised battery_mah, data_mb and behavior_class are excluded from forecast features.')
        try:
            trace=trace_forecast(artifacts,{**snap,'screen_on_hours':f['screen_used']},f)
            st.write(f"Forecast mode; screen-time source: {trace['screen_source']}. Device is checked against the supported list; app minutes 1–1440, screen 0.1–24 hours, and installed apps 0–500 are the input validation ranges.")
            for task,stages in trace['stages'].items():
                with st.expander(f"{task.replace('_',' ').title()} pipeline",expanded=False): render_table(pd.DataFrame(stages))
            st.json({'raw_predictions':trace['predictions'],'screen_source':trace['screen_source'],'leakage_exclusions':trace['excluded'],'models':trace['metadata'],'risk':trace['risk'],'survival':s})
            grid=build_scenario_grid();scenarios=evaluate_scenarios({'device_model':snap['device_model'],'app_usage_min':snap['app_usage_min'],'screen_on_hours':f['screen_used'],'apps_installed':snap['apps_installed']},grid,artifacts['pipelines'],artifacts['training_bounds'])
            budget_feasible=(scenarios.within_bounds & (scenarios.battery_pred<=budgets['battery_mah']) & (scenarios.data_pred<=budgets['data_mb']) & (scenarios.screen_pred<=budgets['screen_hours']))
            st.write(f"Planner search: {len(scenarios)} scenarios evaluated; {int(scenarios.within_bounds.sum())} are inside training bounds and {int(budget_feasible.sum())} meet the three resource budgets. Action-cost design formula: {config.W1_MINUTES:g} × (app-cut minutes + 60 × screen-cut hours) + {config.W2_POWER_SAVING:g} × power-saving + {config.W3_WIFI_PER_PCT_POINT:g} × (100 × Wi-Fi share). These weights are design choices, not learned values.")
            best=(result.get('plan') or {}).get('best')
            if best:st.write(f"Selected plan: app cut {best['app_cut_min']:.0f} min, screen cut {best['screen_cut_hours']:.1f} h, Wi-Fi share {best['wifi_share']:.0%}, power-saving {bool(best['power_saving'])}; action cost {best['action_cost']:.1f}.")
            st.write(f"Battery risk threshold: Safe below {config.WATCH_FRACTION:.0%} of budget; Watch from {config.WATCH_FRACTION:.0%} to budget; Likely exceed at or above budget. Overrun probabilities and 80%/90% ranges are from the saved residual bundles.")
            st.write(f"Survival arithmetic: usable mAh = {survival_inputs['battery_capacity_mah']:.0f} × ({survival_inputs['current_battery_pct']:.1f} − {survival_inputs['min_battery_pct']:.1f}) / 100 = {s['usable_mah']:.1f}; hourly drain = {f['predictions']['battery_mah']:.1f} / {config.WAKING_HOURS:g} = {s['hourly_rate']:.2f} mAh/h (even waking-hour drain is an assumption); time to reserve {s['hours_until_threshold']:.2f} h, hours needed {s['hours_needed']:.2f}, equivalent daily budget {s['equivalent_daily_budget_mah']:.1f} mAh, P(make it) {s['p_make_it']:.1%}.")
            themed_caption('SHAP and sensitivity describe fitted model response, not real-world causes. Usage features are strongly correlated, typically around 0.93–0.98.')
            with st.expander('Local model contributors (optional SHAP)'):
                render_shap_panel(artifacts,{**snap,'screen_on_hours':f['screen_used']})
        except (KeyError,ValueError,FileNotFoundError) as error: st.warning(f'Pipeline trace unavailable: {error}')
        st.write(forecast_briefing(f,s,result.get('plan')))
    if tabs[1].open:
        st.markdown('#### Monthly data planner · derived estimate')
        m1,m2=st.columns(2);left=m1.number_input('Data left in package (MB)',min_value=0.,value=float(budgets['data_mb']),key=f'{page_prefix}_monthly_left');days=m2.number_input('Days left in cycle',min_value=1,max_value=366,value=14,key=f'{page_prefix}_monthly_days')
        monthly=monthly_projection(left,int(days),f['predictions']['data_mb'])
        m1.metric('Daily allowance needed',f"{monthly['daily_allowance_mb']:.0f} MB/day")
        m2.metric('Package covers at forecast pace',f"{monthly['coverage_days']:.1f} days" if monthly['coverage_days']<1e6 else 'No use forecast')
        if monthly['runout_day_offset']:st.write(f"At today's forecast, data may run out around day {monthly['runout_day_offset']} (derived estimate).")
        themed_caption('Monthly totals are a derived estimate; the risk model is calibrated per day and no monthly probability is shown.')
        if page_prefix=='p1':
            st.button('Use daily allowance as my data budget',key='p1_monthly_apply',on_click=_apply_daily_allowance,args=('p1_data_budget',monthly['daily_allowance_mb']))
