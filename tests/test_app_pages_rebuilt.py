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
