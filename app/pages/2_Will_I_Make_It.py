from app.components.themed_table import render_table,themed_caption
import streamlit as st
st.session_state['_pp_active_page']='p2_'
from app.components.gauges import gauge_svg
from app.components.shap_panel import render_shap_panel
from app.components.timeline import timeline_svg
from app.insights.personalized_view import calibrated_view
from app.components.lab_panels import render_lab_panels
from app.insights.trust import trust_report
from app.insights.briefing import forecast_briefing
from app.state import get_artifacts, is_stale, make_record
from app.viewmodels import plan_sentences, risk_view
from pocketpilot import config
from pocketpilot.inference.formatting import format_hours, format_probability, format_clock
from pocketpilot.inference.predictor import will_i_make_it
from pocketpilot.inference.validation import validate_inputs

DISCLAIMER = "PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor."
st.title('Will I Make It?')
st.markdown('<p style="color:var(--ink)">Set the reserve and time you need. The forecast uses daily aggregate behavior, not live phone sensors.</p>',unsafe_allow_html=True)
with st.form('p2_goal_form'):
    left, middle, right = st.columns(3)
    device = left.pills('Device', options=config.KNOWN_DEVICES, default='Samsung Galaxy S21', key='p2_device_model')
    app_minutes = left.number_input('App use today (min)', 1, 1440, 240, key='p2_app_usage_min')
    apps = left.number_input('Apps installed', 0, 500, 45, key='p2_apps_installed')
    estimate_screen = left.checkbox('Estimate screen time', key='p2_estimate_screen')
    screen_hours = left.number_input('Expected screen-on hours', .1, 24., 5., key='p2_screen_on_hours', disabled=estimate_screen)
    capacity = middle.number_input('Battery capacity (mAh)', 1000, 10000, 4000, key='p2_battery_capacity_mah')
    current_pct = middle.number_input('Battery now (%)', 1, 100, 75, key='p2_current_battery_pct')
    target_pct = middle.number_input('Minimum battery to keep (%)', 0, 99, 25, key='p2_target_min_pct')
    current_hour = middle.number_input('Current hour', 0., 47., 16., key='p2_current_hour')
    duration = middle.number_input('Hours you need the phone', .5, 24., 6., key='p2_target_duration_hours')
    data_budget = right.number_input('Optional data budget (MB)', 1., 100000., 10000., key='p2_data_budget')
    screen_budget = right.number_input('Optional screen-time budget (h)', .1, 24., 24., key='p2_screen_budget')
    allow_assumptions = right.checkbox('Allow assumption-based plan actions', True, key='p2_allow_assumptions')
    evaluate = st.form_submit_button('Evaluate goal', key='p2_eval_btn')

inputs = {
    'device_model': device, 'app_usage_min': app_minutes, 'apps_installed': apps,
    'screen_on_hours': screen_hours, 'screen_known': not estimate_screen,
    'battery_capacity_mah': capacity, 'current_battery_pct': current_pct,
    'min_battery_pct': target_pct, 'current_hour': current_hour,
    'need_until_hour': current_hour + duration, 'data_mb': data_budget,
    'screen_hours': screen_budget, 'allow_assumptions': allow_assumptions,
}
if evaluate:
    errors = validate_inputs(device, app_minutes, screen_hours if not estimate_screen else 5., apps, 1., data_budget, screen_budget)
    if current_pct <= target_pct:
        errors.append(f'Goal already violated: current battery {current_pct:.0f}% is at or below the {target_pct:.0f}% reserve.')
    if errors:
        for error in errors:
            st.error(error)
    else:
        try:
            usage_inputs = {key: inputs[key] for key in ('device_model', 'app_usage_min', 'apps_installed', 'screen_on_hours', 'screen_known')}
            survival_inputs = {key: inputs[key] for key in ('battery_capacity_mah', 'current_battery_pct', 'current_hour', 'need_until_hour', 'min_battery_pct')}
            with st.spinner('Evaluating your goal…'):
                result = will_i_make_it(get_artifacts(), usage_inputs, survival_inputs, {'data_mb': data_budget, 'screen_hours': screen_budget}, allow_assumptions)
            st.session_state.p2_result = make_record(inputs, result)
        except ValueError as error:
            st.error(str(error))

record = st.session_state.get('p2_result')
if record:
    snap = record.inputs_snapshot
    stale = is_stale(record, inputs)
    if stale:
        st.warning('Inputs changed since this result. Press Evaluate goal to update.')
    result = record.engine_result
    forecast = result['forecast']
    survival = result['survival']
    trust=trust_report(get_artifacts(),snap,forecast)
    st.markdown(f"<p style='color:var(--muted)'>Forecast domain support · {trust['label']}</p>",unsafe_allow_html=True)
    if trust['out_of_range']:st.warning('This input is outside what the model was trained on; treat the forecast as unreliable.')
    st.info(forecast_briefing(forecast,survival,result.get('plan'),trust=trust))
    factors=st.session_state.get('pp_personal_factors')
    if factors:
        personal=calibrated_view(get_artifacts(),forecast,factors,{'battery_mah':max(1.,survival['equivalent_daily_budget_mah']),'data_mb':snap['data_mb'],'screen_hours':snap['screen_hours']},{'battery_capacity_mah':snap['battery_capacity_mah'],'current_battery_pct':snap['current_battery_pct'],'current_hour':snap['current_hour'],'need_until_hour':snap['need_until_hour'],'min_battery_pct':snap['min_battery_pct']})
        if personal:
            st.markdown('### Personalised view (uses your history)')
            themed_caption(personal['label'])
            pc=st.columns(4);pc[0].metric('Battery · personalised',f"{personal['forecast']['predictions']['battery_mah']:.0f} mAh",personal['forecast']['risk']['battery']['level']);pc[1].metric('Data · personalised',f"{personal['forecast']['predictions']['data_mb']:.0f} MB",personal['forecast']['risk']['data']['level']);pc[2].metric('Survival · personalised',format_hours(personal['survival']['hours_until_threshold']));pc[3].metric('P(make it) · personalised',format_probability(personal['survival']['p_make_it']))
    st.subheader('Survival assessment')
    (st.success if survival['expected_to_make_it'] else st.warning)(f"Verdict: {result['verdict']}")
    metrics = st.columns(4)
    for column, label, value in zip(metrics,
        ('Expected Survival Time', 'P(Make It to Target)', 'Hours Needed', 'Hourly Battery Drain'),
        (format_hours(survival['hours_until_threshold']), format_probability(survival['p_make_it']), format_hours(survival['hours_needed']), f"{survival['hourly_rate']:.1f} mAh/h")):
        column.metric(label, value)
        with column.popover('How computed'):
            if label=='Expected Survival Time':column.write(f"Usable battery {survival['usable_mah']:.1f} mAh divided by assumed hourly drain {survival['hourly_rate']:.2f} mAh/h.")
            elif label=='P(Make It to Target)':column.write(f"One minus battery-overrun probability at the equivalent daily budget {survival['equivalent_daily_budget_mah']:.1f} mAh.")
            elif label=='Hours Needed':column.write(f"Target hour {snap['need_until_hour']:.2f} minus current hour {snap['current_hour']:.2f}.")
            else:column.write(f"Predicted daily battery use {forecast['predictions']['battery_mah']:.1f} mAh divided by {config.WAKING_HOURS:g} waking hours (assumption).")
    themed_caption(f"Usable battery above reserve: {survival['usable_mah']:.0f} mAh · equivalent daily budget: {survival['equivalent_daily_budget_mah']:.0f} mAh · target {format_clock(snap['need_until_hour'])}")
    st.markdown(timeline_svg(snap['current_hour'], survival['hours_needed'], survival['hours_until_threshold'], survival['hours_until_lower'], survival['hours_until_upper']), unsafe_allow_html=True)
    gauge = forecast['risk']['battery']
    state = risk_view(gauge)
    col1, col2 = st.columns([1, 2])
    col1.markdown(gauge_svg('Battery drain', gauge['predicted'], gauge['budget'], 'mAh', state['label']), unsafe_allow_html=True)
    col2.markdown(f"**Battery budget risk · {state['icon']} {state['label']}**\n\nPredicted {gauge['predicted']:.0f} mAh against equivalent daily budget {gauge['budget']:.0f} mAh. Overrun probability: {format_probability(gauge['p_overrun'])}. 80% interval: {gauge['interval_80']} mAh.")
    planner = result.get('plan')
    if planner:
        st.subheader('Behavior changes to consider')
        best = planner.get('best')
        if planner['status'] == 'already_within_budget':
            st.success('No change needed for the supplied budgets.')
        elif best:
            st.warning('Best-effort plan' if planner['status'] == 'not_achievable' else 'Recommended plan')
            sentences = plan_sentences(best)
            if sentences:
                st.markdown('\n'.join(f'- {sentence}' for sentence in sentences))
            st.markdown(f"Before → after: battery {planner['baseline']['battery_pred']:.0f} → {best['battery_pred']:.0f} mAh · data {planner['baseline']['data_pred']:.0f} → {best['data_pred']:.0f} MB · screen {planner['baseline']['screen_pred']:.1f} → {best['screen_pred']:.1f} h")
            st.metric('Plan action cost', f"{best['action_cost']:.1f}", help='Engine design score using the configured app, power-saving, and Wi-Fi weights; not a learned quantity.')
            for resource, risk in best.get('risk', {}).items():
                themed_caption(f"After-plan {resource}: {risk['level']} · overrun {format_probability(risk['p_overrun'])}")
            if planner['status'] == 'not_achievable':
                st.error('The goal is not achievable with the available actions. Charge your phone if possible.')
        themed_caption(planner.get('learned_effects_note', ''))
        for assumption in planner.get('assumptions_used', []):
            themed_caption(f'Assumption: {assumption}')
        alternatives = planner.get('alternatives')
        if alternatives is not None and not alternatives.empty:
            st.markdown('#### Alternative scenarios')
            render_table(alternatives, hide_index=True)
    with st.expander('Assumptions and model limits'):
        for item in survival.get('assumptions', []):
            st.write(f'Assumption: {item}')
        st.write('SHAP explains model output, not real-world causes. Usage features are strongly correlated.')
    with st.expander('Why this prediction?'):
        render_shap_panel(get_artifacts(), {**snap, 'screen_on_hours': forecast['screen_used']})
    st.info(DISCLAIMER)
    render_lab_panels(get_artifacts(),record,'p2',{'battery_mah':forecast['risk']['battery']['budget'],'data_mb':snap['data_mb'],'screen_hours':snap['screen_hours']},{key:snap[key] for key in ('battery_capacity_mah','current_battery_pct','current_hour','need_until_hour','min_battery_pct')})
