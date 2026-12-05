import streamlit as st

CSS = '''<style>
:root{--ink:#182629;--muted:#5d6c6d;--paper:#f4f3ed;--card:#fffefa;--accent:#147d78;--line:#d9ded8;--safe:#16734c;--watch:#99620a;--risk:#b53f48}
@media(prefers-color-scheme:dark){:root{--ink:#e7eeea;--muted:#a8b6af;--paper:#101918;--card:#182321;--accent:#65c9b3;--line:#344540;--safe:#61d39a;--watch:#f3c36a;--risk:#ff8289}}
@media(prefers-color-scheme:dark){[data-testid="stSidebar"]{background:#101918!important}[data-testid="stSidebarNavLink"]{background:#182321!important;color:#e7eeea!important}[data-testid="stSidebarNavLink"] p{color:#e7eeea!important}[data-testid="stSidebarNavLink"][aria-current="page"]{background:#263b36!important}[data-testid="stButton"] button{background:#147d78!important;color:#fff!important;border-color:#65c9b3!important}[data-testid="stAlert"],[data-testid^="stAlertContent"]{background:#182321!important;color:#e7eeea!important;border-color:#52635d!important}[data-testid="stAlert"] p{color:#e7eeea!important}}
/* Stable Streamlit header selector: suppress the hosting toolbar in product screenshots. */[data-testid="stHeader"]{height:0;visibility:hidden}.stApp{background:var(--paper);color:var(--ink)}.stApp label,.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMarkdownContainer"] p{color:var(--ink)!important}.block-container{max-width:1180px;padding-top:1.4rem}
h1,h2,h3{letter-spacing:-.035em}[data-testid="stMetricValue"],.mono{font-variant-numeric:tabular-nums;font-family:ui-monospace,Consolas,monospace}
[data-testid="stForm"],[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1rem}
button:focus-visible,input:focus-visible{outline:3px solid #e0a42b!important;outline-offset:2px}
.pp-brand{display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--line);padding:8px 0 16px;margin-bottom:14px;font-weight:700;font-size:1.1rem}.pp-mark{width:30px;height:30px;border:2px solid var(--accent);border-radius:8px;display:grid;place-items:center;color:var(--accent);font-weight:900}
@media(max-width:768px){.block-container{padding-left:1rem;padding-right:1rem}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
[data-motion="reduce"] *,[data-motion="reduce"] *::before,[data-motion="reduce"] *::after{animation:none!important;transition:none!important}
</style>'''
DISCLAIMER="PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor."
def inject_theme():
 st.markdown(CSS,unsafe_allow_html=True)
 st.sidebar.toggle("Reduce motion",key="reduce_motion",value=True)
 if st.session_state.get("reduce_motion",True):
  st.markdown("<style>*,*::before,*::after{animation:none!important;transition:none!important}</style>",unsafe_allow_html=True)
def header(): st.markdown('<div class="pp-brand"><span class="pp-mark" aria-hidden="true">↗</span> PocketPilot <span style="color:var(--muted);font-size:.8rem">PHONE FLIGHT DECK</span></div>',unsafe_allow_html=True)
def footer(): st.caption(DISCLAIMER)
