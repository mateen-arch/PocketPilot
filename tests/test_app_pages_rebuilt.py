from pathlib import Path
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT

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
