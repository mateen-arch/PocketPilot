import streamlit as st
from app.components.gauges import gauge_svg
from app.ui.shell import CSS
from app.navigation import build_pages

st.session_state['_pp_active_page']='design_'
st.title('Design review')
st.caption('Development-only reference for the interface system. This route is registered only when POCKETPILOT_DEV=1.')
st.markdown('### Tokens and typography')
st.code('Ink / paper / card / accent / line\nSafe / watch / likely exceed\nSpacing: 4 px base\nNumerals: tabular monospace')
st.markdown('### Risk component states')
columns=st.columns(3)
for column,(label,level,value) in zip(columns,[('Safe','Safe',30),('Watch','Watch',80),('Likely exceed','Likely exceed',120)]):
    column.markdown(gauge_svg(label,value,100,'units',level),unsafe_allow_html=True)
    column.caption(f'{level} · component preview')
st.markdown('### Page states')
st.info('Empty: enter daily phone inputs to run a forecast.')
st.warning('Stale: inputs changed since this result. Run again to update.')
st.error('Error: the model could not evaluate these inputs. Check the values and try again.')
st.markdown('### Motion and accessibility')
st.write('Reduced motion is enabled by default; browser prefers-reduced-motion is also honored. Gauges expose meter roles and accessible names.')
st.code(CSS.replace('<style>','').replace('</style>',''),language='css')
