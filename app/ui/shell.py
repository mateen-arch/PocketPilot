import streamlit as st

CSS = """
<style>
@import url('data:text/css,');
:root{--ink:#182629;--muted:#5d6c6d;--paper:#f4f3ed;--card:#fffefa;--accent:#147d78;--line:#d9ded8;--safe:#16734c;--watch:#99620a;--risk:#b53f48}
.stApp{background:var(--paper);color:var(--ink)} .block-container{max-width:1180px;padding-top:1.4rem}
h1,h2,h3{letter-spacing:-.035em} [data-testid="stMetricValue"],.mono{font-variant-numeric:tabular-nums;font-family:ui-monospace,Consolas,monospace}
[data-testid="stForm"],[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1rem}
button:focus-visible,input:focus-visible{outline:3px solid #e0a42b!important;outline-offset:2px}
.pp-brand{display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--line);padding:8px 0 16px;margin-bottom:14px;font-weight:700;font-size:1.1rem}
.pp-mark{width:30px;height:30px;border:2px solid var(--accent);border-radius:8px;display:grid;place-items:center;color:var(--accent);font-weight:900}
.pp-card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin:8px 0}
[data-motion="reduce"] *,@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media(max-width:768px){.block-container{padding-left:1rem;padding-right:1rem} [data-testid="stHorizontalBlock"]{flex-wrap:wrap}}
</style>"""
DISCLAIMER="PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor."
def inject_theme():
    st.markdown(CSS,unsafe_allow_html=True)
    st.sidebar.toggle("Reduce motion",key="reduce_motion",value=True)
def header(): st.markdown('<div class="pp-brand"><span class="pp-mark">↗</span> PocketPilot <span style="color:#5d6c6d;font-size:.8rem">PHONE FLIGHT DECK</span></div>',unsafe_allow_html=True)
def footer(): st.caption(DISCLAIMER)
