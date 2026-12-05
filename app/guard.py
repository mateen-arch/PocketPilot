"""Top-level page exception boundary and page-scoped state reset."""
import logging
import streamlit as st

def run_guarded(render_page):
    try:
        render_page()
    except Exception as error:
        logging.exception('PocketPilot page render failed')
        st.error('This page could not finish rendering. Reset its inputs and try again.')
        with st.expander('Technical details'):
            st.code(f'{type(error).__name__}: {error}')
        if st.button('Reset this page',key='pp_reset_page'):
            prefix=st.session_state.get('_pp_active_page','')
            if prefix:
                for key in list(st.session_state.keys()):
                    if key.startswith(prefix):
                        del st.session_state[key]
            st.session_state['_pp_reset_performed']=True
            st.rerun()
