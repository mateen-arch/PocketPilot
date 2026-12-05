import logging,streamlit as st
def guarded(fn):
    try: fn()
    except ValueError as e: st.error(str(e))
    except Exception as e:
        logging.exception('Page render failed'); st.error('PocketPilot could not render this page. Please reset or try again.')
        with st.expander('Technical details'): st.code(f'{type(e).__name__}: {e}')
