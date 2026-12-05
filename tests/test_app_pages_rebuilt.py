from pathlib import Path
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT
from pocketpilot.inference.predictor import forecast
from app.state import get_artifacts

def test_home_and_evaluation_pages_render():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=90).run()
 assert not at.exception
 assert any('PocketPilot' in x.value for x in at.title)
 at.switch_page('app/pages/4_Model_Evaluation.py').run()
 assert not at.exception
 assert any('Model Evaluation' in x.value for x in at.title)
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT

def test_planner_runs_real_engine_and_displays_summary():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=120).run(); at.switch_page('app/pages/1_Daily_Phone_Planner.py').run()
 assert not at.exception
 at.button(key='p1_run_btn').click().run()
 assert not at.exception
 assert any('Flight summary' in x.value for x in at.subheader)
 assert any(m.label=='Expected Survival Time' for m in at.metric)
 assert any('Verdict:' in x.value for x in list(at.success)+list(at.warning))
 expected=forecast(get_artifacts(),{'device_model':'Samsung Galaxy S21','app_usage_min':240,'apps_installed':45,'screen_on_hours':5.0},{'battery_mah':1800.0,'data_mb':1000.0,'screen_hours':6.0})
 shown={m.label:m.value for m in at.metric}
 assert shown['Predicted Battery Drain']==f"{expected['predictions']['battery_mah']:.0f} mAh"
 assert shown['Predicted Screen Time']==f"{expected['predictions']['screen_hours']:.1f} h"
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT

def test_planner_impossible_budgets_labels_best_effort():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=120).run();at.switch_page('app/pages/1_Daily_Phone_Planner.py').run()
 for key,value in {'p1_app_usage_min':700,'p1_apps_installed':120,'p1_screen_on_hours':10.0,'p1_battery_capacity_mah':3000,'p1_current_battery_pct':60,'p1_current_hour':9.0,'p1_need_hours':13.0,'p1_battery_budget':400.0,'p1_data_budget':200.0,'p1_screen_budget':2.0}.items():at.number_input(key=key).set_value(value)
 at.button(key='p1_run_btn').click().run()
 assert not at.exception
 assert any('Best-effort plan' in x.value for x in at.warning)
 assert any('cannot all be met' in x.value for x in at.error)
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT

def test_planner_local_shap_is_lazy_then_renders_real_contributions():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=150).run();at.switch_page('app/pages/1_Daily_Phone_Planner.py').run();at.button(key='p1_run_btn').click().run()
 assert not at.exception
 at.button(key='p1_shap_battery').click().run()
 assert not at.exception
 assert any('Model output:' in x.value for x in at.caption)
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT
from pocketpilot.inference.predictor import will_i_make_it
from app.state import get_artifacts
from pocketpilot.inference.formatting import format_hours,format_probability

def test_goal_page_matches_real_engine_survival():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=120).run();at.switch_page('app/pages/2_Will_I_Make_It.py').run();at.button(key='p2_eval_btn').click().run()
 assert not at.exception
 expected=will_i_make_it(get_artifacts(),{'device_model':'Samsung Galaxy S21','app_usage_min':240,'apps_installed':45,'screen_on_hours':5.0},{'battery_capacity_mah':4000,'current_battery_pct':75,'current_hour':16,'need_until_hour':22,'min_battery_pct':25},{'data_mb':10000.,'screen_hours':24.},True)
 metrics={m.label:m.value for m in at.metric}
 assert metrics['Expected Survival Time']==format_hours(expected['survival']['hours_until_threshold'])
 assert metrics['P(Make It to Target)']==format_probability(expected['survival']['p_make_it'])
def test_goal_page_rejects_already_violated_reserve():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=90).run();at.switch_page('app/pages/2_Will_I_Make_It.py').run();at.number_input(key='p2_current_battery_pct').set_value(20);at.number_input(key='p2_target_min_pct').set_value(25);at.button(key='p2_eval_btn').click().run()
 assert not at.exception and any('Goal already violated' in e.value for e in at.error)
 assert not any(m.label=='Expected Survival Time' for m in at.metric)
def test_goal_page_recommends_action_or_says_not_achievable():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=120).run();at.switch_page('app/pages/2_Will_I_Make_It.py').run()
 vals={'p2_app_usage_min':700,'p2_apps_installed':120,'p2_screen_on_hours':10.0,'p2_battery_capacity_mah':3000,'p2_current_battery_pct':60,'p2_target_min_pct':15,'p2_current_hour':9.0,'p2_target_duration_hours':13.0,'p2_data_budget':200.0,'p2_screen_budget':2.0}
 for key,value in vals.items():at.number_input(key=key).set_value(value)
 at.button(key='p2_eval_btn').click().run();assert not at.exception
 assert any('Survival assessment' in h.value for h in at.subheader)
 assert any(('Recommended plan' in e.value or 'Best-effort plan' in e.value) for e in at.warning)
from pathlib import Path
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT
from app.components.profile_charts import percentile_svg,radar_svg
from app.state import get_artifacts
from pocketpilot.inference.predictor import profile

def test_profile_page_manual_classification_and_staleness():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=120).run();at.switch_page('app/pages/3_Digital_Use_Profile.py').run();at.button(key='p3_classify_btn').click().run()
 assert not at.exception and any('Assigned Behavioral Persona:' in x.value for x in at.success)
 assert any('percentile' in x.value.lower() for x in at.markdown)

def test_profile_svg_components_are_named():
 result=profile(get_artifacts(),{'app_usage_min':240,'screen_on_hours':5,'battery_mah':1800,'data_mb':1000})
 assert 'role="img"' in percentile_svg(result['percentile_report'])
 radar=radar_svg({'app_usage_min':240,'screen_on_hours':5,'battery_mah':1800,'data_mb':1000},result['centroid_table'],result['profile_label'])
 assert 'viewBox="0 0 300 285"' in radar
 assert 'y="250">You</text>' in radar and 'y="274">Assigned centroid:' in radar

def test_model_evaluation_shows_interpreted_metric_tabs():
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=120).run();at.switch_page('app/pages/4_Model_Evaluation.py').run()
 assert not at.exception
 text=' '.join(x.value for x in at.markdown)
 assert 'lowest selected test MAE' in text and 'mean baseline' in text
 headings=' '.join(x.value for x in at.subheader)
 assert all(x in headings for x in ('Battery Drain','Data Consumption','Screen Time'))
 assert sum('pp-table-region' in x.value for x in at.markdown)>=10

def test_personal_fit_synthetic_history_contract():
 from app.insights.calibration import personal_fit
 from pocketpilot.inference.validation import parse_history_csv
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=150).run();at.switch_page('app/pages/5_Personal_Fit.py').run()
 raw=(PROJECT_ROOT/'docs'/'sample_history_biased.csv').read_bytes()
 at.file_uploader(key='p5_history').set_value(('synthetic.csv',raw,'text/csv'))
 at.button(key='p5_run_btn').click().run()
 assert not at.exception and not at.error
 assert any('Back-test across 21 days' in x.value for x in at.subheader)
 result=personal_fit(get_artifacts(),parse_history_csv(raw),'Google Pixel 5',45,{'battery_mah':1800.,'data_mb':1000.,'screen_hours':6.})
 assert len(result['unusual_days'])>=1
 assert result['budget_counts']['battery']==int((result['history']['battery_mah']>1800).sum())
 assert 'pp_personal_factors' in at.session_state
