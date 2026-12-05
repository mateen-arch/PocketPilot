from pathlib import Path
import sys,streamlit as st
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from app.ui.shell import inject_theme,header,footer
st.set_page_config(page_title='PocketPilot',page_icon=str(ROOT/'static'/'favicon.png'),layout='wide');inject_theme()
items=[st.Page('app/pages/0_Home.py',title='Home',default=True),st.Page('app/pages/1_Daily_Phone_Planner.py',title='Daily Phone Planner'),st.Page('app/pages/2_Will_I_Make_It.py',title='Will I Make It'),st.Page('app/pages/3_Digital_Use_Profile.py',title='Digital Use Profile'),st.Page('app/pages/4_Model_Evaluation.py',title='Model Evaluation')]
nav=st.navigation(items);header();nav.run();footer()
