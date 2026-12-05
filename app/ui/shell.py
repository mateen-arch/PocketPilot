import streamlit as st

CSS = '''<style>
:root{--ink:#182629;--muted:#5d6c6d;--paper:#f4f3ed;--card:#fffefa;--card-strong:#e8eee8;--accent:#147d78;--line:#d9ded8;--safe:#16734c;--watch:#99620a;--risk:#b53f48}
/* Motion tokens apply to hover and focus feedback only; reduced-motion disables them below. */
:root{--motion-fast:120ms;--motion-standard:200ms;--motion-emphasised:320ms;--ease-standard:cubic-bezier(.2,.7,.2,1)}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
/* Stable Streamlit selectors keep app canvas and secondary text readable in both themes. */[data-testid="stHeader"]{height:3rem;visibility:visible;background:var(--paper)}[data-testid="stExpandSidebarButton"],[data-testid="collapsedControl"],[data-testid="stHeader"] button{color:var(--ink)!important;visibility:visible!important;opacity:1!important}[data-testid="stExpandSidebarButton"] svg,[data-testid="collapsedControl"] svg{color:var(--ink)!important;fill:var(--ink)!important}.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--paper);color:var(--ink)}.stApp label,.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stCaptionContainer"] p,.stApp [data-testid="stMarkdownContainer"] p{color:var(--muted)!important}.stApp [data-testid="stWidgetLabel"] p{color:var(--ink)!important}.block-container{max-width:1180px;padding-top:1.4rem}
body .stApp [data-testid="stCaptionContainer"] p,body .stApp [data-testid="stMarkdownContainer"] p{color:#53645f!important}
h1,h2,h3{letter-spacing:-.035em}[data-testid="stMetricValue"],.mono{font-variant-numeric:tabular-nums;font-family:ui-monospace,Consolas,monospace}
[data-testid="stForm"],[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1rem}
[data-testid="stForm"],[data-testid="stButton"] button,[data-testid="stSidebarNavLink"],[data-testid="stTabs"] button{transition:transform var(--motion-standard) var(--ease-standard),box-shadow var(--motion-standard) var(--ease-standard),background-color var(--motion-standard) var(--ease-standard),border-color var(--motion-standard) var(--ease-standard)}
[data-testid="stForm"]:hover{box-shadow:0 10px 28px rgba(14,36,32,.12);transform:perspective(1200px) rotateX(.2deg) translateY(-2px)}[data-testid="stButton"] button:hover,[data-testid="stSidebarNavLink"]:hover{transform:translateY(-1px);box-shadow:0 5px 14px rgba(20,125,120,.16)}[data-testid="stButton"] button:active{transform:scale(.985)}[data-testid="stTabs"] button[aria-selected="true"]{border-bottom-color:var(--accent)}
[data-testid="stAlertContainer"]{background:var(--card)!important;color:var(--ink)!important;border:1px solid var(--line)!important;border-radius:10px}[data-testid^="stAlertContent"]{background:transparent!important;color:var(--ink)!important}.stApp [data-testid="stAlertContainer"] p{color:var(--ink)!important;background:transparent!important}
/* Static Streamlit tables use theme tokens directly, keeping cells and headers aligned with the page canvas. */
[data-testid="stTable"] > div{overflow:visible!important}
.pp-table-region{max-width:100%;overflow:auto;border:1px solid var(--line);border-radius:10px;background:var(--card);color:var(--ink);outline-offset:3px}
.pp-data-table{width:100%;border-collapse:collapse;color:var(--ink);font-size:.88rem;table-layout:auto}
.pp-data-table th,.pp-data-table td{padding:.48rem .6rem;border-bottom:1px solid var(--line);border-right:1px solid var(--line);text-align:left;vertical-align:top}
.pp-data-table th{color:var(--ink);background:var(--card-strong);font-weight:650}
.pp-data-table td{background:var(--card)}
.pp-data-table tr:last-child td{border-bottom:0}
[data-testid="stTable"]{background:var(--card)!important;border:1px solid var(--line)!important;border-radius:10px;overflow-x:auto}[data-testid="stTable"] table,[data-testid="stTable"] th,[data-testid="stTable"] td{background:var(--card)!important;color:var(--ink)!important;border-color:var(--line)!important}
button:focus-visible,input:focus-visible{outline:3px solid #e0a42b!important;outline-offset:2px}
.pp-brand{display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--line);padding:8px 0 16px;margin-bottom:14px;font-weight:700;font-size:1.1rem}.pp-mark{width:30px;height:30px;border:2px solid var(--accent);border-radius:8px;display:grid;place-items:center;color:var(--accent);font-weight:900}
@media(max-width:768px){.block-container{padding-left:1rem;padding-right:1rem}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
[data-motion="reduce"] *,[data-motion="reduce"] *::before,[data-motion="reduce"] *::after{animation:none!important;transition:none!important}
</style>'''
DISCLAIMER="PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor."
def inject_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.toggle("Reduce motion", key="reduce_motion", value=False)
    dark = st.sidebar.toggle("Dark mode", key="dark_mode", value=False)
    if dark:
        st.markdown('<style>:root{--ink:#e7eeea;--muted:#a8b6af;--paper:#101918;--card:#182321;--card-strong:#1d2c29;--accent:#65c9b3;--line:#344540;--safe:#61d39a;--watch:#f3c36a;--risk:#ff8289}.stApp{background:#101918!important;color:#e7eeea!important}body .stApp [data-testid="stCaptionContainer"] p,body .stApp [data-testid="stMarkdownContainer"] p{color:#a8b6af!important}[data-testid="stSidebar"]{background:#101918!important}[data-testid="stSidebarNavLink"]{background:#182321!important;color:#e7eeea!important}[data-testid="stSidebarNavLink"] p{color:#e7eeea!important}[data-testid="stSidebarNavLink"][aria-current="page"]{background:#263b36!important}[data-testid="stButton"] button{background:#147d78!important;color:#fff!important}[data-testid="stNumberInputContainer"],[data-testid="stTextInput"] [data-baseweb="input"],[data-testid="stSelectbox"] [data-baseweb="select"],[data-testid="stSelectbox"] [data-baseweb="select"] div{background:#182321!important;color:#e7eeea!important;border-color:#52635d!important}[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input,[data-testid="stSelectbox"] [role="combobox"]{background:#182321!important;color:#e7eeea!important;border:1px solid #52635d!important}[data-testid="stNumberInputStepDown"],[data-testid="stNumberInputStepUp"],[data-testid="stSelectbox"] button{background:#182321!important;color:#e7eeea!important;border-color:#52635d!important}.stApp [data-testid="stNumberInputStepDown"] svg,.stApp [data-testid="stNumberInputStepUp"] svg{color:#e7eeea!important;fill:#e7eeea!important}[data-testid="stAlert"],[data-testid^="stAlertContent"]{background:#182321!important;color:#e7eeea!important;border-color:#52635d!important}[data-testid="stAlert"] p,[data-testid^="stAlertContent"] p{color:#e7eeea!important;background:transparent!important}</style>', unsafe_allow_html=True)
    if st.session_state.get("reduce_motion", False):
        st.markdown("<style>*,*::before,*::after{animation:none!important;transition:none!important}</style>", unsafe_allow_html=True)
def header(): st.markdown('<div class="pp-brand"><span class="pp-mark" aria-hidden="true">↗</span> PocketPilot <span style="color:var(--muted);font-size:.8rem">PHONE FLIGHT DECK</span></div>',unsafe_allow_html=True)
def footer(): st.markdown(f'<p style="color:var(--ink)">{DISCLAIMER}</p>',unsafe_allow_html=True)
