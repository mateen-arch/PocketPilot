from pathlib import Path
import os,sys,streamlit as st
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from app.ui.shell import inject_theme,header,footer
from app.navigation import build_pages,design_enabled
from app.guard import run_guarded
st.set_page_config(page_title='PocketPilot',page_icon=str(ROOT/'static'/'favicon.png'),layout='wide');inject_theme()
header()
nav=st.navigation(build_pages(design_enabled(os.getenv('POCKETPILOT_DEV'))))
run_guarded(nav.run)
footer()
