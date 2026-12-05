from app.navigation import page_registry,design_enabled

def test_developer_design_page_only_registered_by_explicit_switch():
 assert not design_enabled(None) and not design_enabled('0')
 assert design_enabled('1')
 assert page_registry(False)[-1][1]=='Model Evaluation'
 assert page_registry(True)[-1][1]=='Design review'
from streamlit.testing.v1 import AppTest
from pocketpilot.config import PROJECT_ROOT

def test_design_review_page_is_available_only_in_dev_mode(monkeypatch):
 monkeypatch.setenv('POCKETPILOT_DEV','1')
 at=AppTest.from_file(str(PROJECT_ROOT/'streamlit_app.py'),default_timeout=90).run()
 at.switch_page('app/pages/_design.py').run()
 assert not at.exception and any('Design review' in item.value for item in at.title)
from streamlit.testing.v1 import AppTest


def test_guard_renders_safe_error_and_resets_current_page_keys():
 def app():
  import streamlit as st
  from app.guard import run_guarded
  if not st.session_state.get('_pp_reset_performed'):
   st.session_state['_pp_active_page']='p1_';st.session_state['p1_test_value']=7
   def fail():raise RuntimeError('sample technical message')
   run_guarded(fail)
 at=AppTest.from_function(app).run()
 assert not at.exception and any('could not finish rendering' in e.value for e in at.error)
 assert any('RuntimeError: sample technical message' in x.value for x in at.code)
 at.button(key='pp_reset_page').click().run()
 assert 'p1_test_value' not in at.session_state
