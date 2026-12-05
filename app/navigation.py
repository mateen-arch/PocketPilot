"""Page registry with an explicitly opt-in developer design route."""
import streamlit as st

PAGE_SPECS=[
 ('app/pages/0_Home.py','Home'),
 ('app/pages/1_Daily_Phone_Planner.py','Daily Phone Planner'),
 ('app/pages/2_Will_I_Make_It.py','Will I Make It'),
 ('app/pages/3_Digital_Use_Profile.py','Digital Use Profile'),
 ('app/pages/5_Personal_Fit.py','Personal Fit'),
 ('app/pages/4_Model_Evaluation.py','Model Evaluation'),
]
def design_enabled(value):return value=='1'
def page_registry(dev_mode=False):
    return PAGE_SPECS+([('app/pages/_design.py','Design review')] if dev_mode else [])
def build_pages(dev_mode=False):
    return [st.Page(path,title=title,default=(index==0)) for index,(path,title) in enumerate(page_registry(dev_mode))]
