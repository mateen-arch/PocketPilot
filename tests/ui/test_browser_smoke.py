"""Small local Chromium smoke test; no remote assets are loaded."""
from playwright.sync_api import sync_playwright
from pathlib import Path
from tests.ui.test_boot import ROOT
import os, socket, subprocess, sys, time

def test_local_chromium_navigation_and_mobile_layout():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    env=os.environ.copy(); env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+str(ROOT)
    server=subprocess.Popen([sys.executable,'-m','streamlit','run','streamlit_app.py','--server.headless','true','--server.port',str(port)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        import urllib.request
        deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).read()==b'ok':break
            except Exception:time.sleep(.25)
        with sync_playwright() as p:
            candidates=list((Path.home()/'AppData'/'Local'/'ms-playwright').glob('chromium-*/chrome-win64/chrome.exe'))
            browser=p.chromium.launch(headless=True,executable_path=str(candidates[-1]) if candidates else None)
            page=browser.new_page(viewport={'width':390,'height':844},reduced_motion='reduce')
            errors=[]; remotes=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:remotes.append(r.url) if not r.url.startswith(f'http://127.0.0.1:{port}') and not r.url.startswith('data:') else None)
            page.goto(f'http://127.0.0.1:{port}',wait_until='domcontentloaded',timeout=30000)
            page.get_by_text('How PocketPilot works').wait_for(timeout=30000)
            axe_path=ROOT/'node_modules'/'axe-core'/'axe.min.js'
            routes=['Home','Daily Phone Planner','Will I Make It','Digital Use Profile','Personal Fit','Model Evaluation']
            for scheme in ['light','dark']:
                page.emulate_media(color_scheme=scheme)
                expected_card_bg='rgb(24, 35, 33)' if scheme=='dark' else 'rgb(255, 254, 250)'
                page.set_viewport_size({'width':1440,'height':900})
                page.set_viewport_size({'width':390,'height':844})
                for route in routes:
                    if route=='Home':
                        page.goto(f'http://127.0.0.1:{port}',wait_until='domcontentloaded')
                    else:
                        href=page.get_by_role('link',name=route).get_attribute('href')
                        page.goto(href,wait_until='domcontentloaded')
                        page.get_by_role('heading',name=route).wait_for(timeout=90000)
                        if route in ('Daily Phone Planner','Will I Make It'):
                            page.locator('[data-testid="stForm"] input').first.wait_for(timeout=30000)
                        elif route=='Digital Use Profile':
                            page.get_by_text('Classify observed days',exact=True).wait_for(timeout=30000)
                        elif route=='Personal Fit':
                            page.get_by_text('Download history CSV template',exact=True).wait_for(timeout=30000)
                        elif route=='Model Evaluation':
                            page.get_by_role('tab',name='Dataset').wait_for(timeout=90000)
                            page.locator('.pp-table-region').first.wait_for(timeout=90000)
                        else:
                            page.get_by_text('System status').wait_for(timeout=30000)
                    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),route
                    card_backgrounds=page.locator('[data-testid="stAlertContainer"]').evaluate_all("els=>els.map(e=>getComputedStyle(e).backgroundColor)")
                    assert all(color==expected_card_bg for color in card_backgrounds),(scheme,route,card_backgrounds)
                    if route=='Model Evaluation':
                        assert page.locator('.pp-table-region').count()>0,(scheme,route,'no themed evidence tables')
                        page.wait_for_function("scheme=>{const p=document.querySelector('[data-testid=stCaptionContainer] p');return p&&getComputedStyle(p).color===(scheme==='dark'?'rgb(168, 182, 175)':'rgb(83, 100, 95)')}",arg=scheme,timeout=10000)
                    if axe_path.exists():
                        page.add_script_tag(path=str(axe_path))
                        violations=page.evaluate("async()=>{const r=await axe.run(document);return r.violations.filter(v=>['serious','critical'].includes(v.impact)).map(v=>({id:v.id,impact:v.impact,nodes:v.nodes.map(n=>({target:n.target,html:n.html,summary:n.failureSummary}))}))}")
                        assert not violations,(scheme,route,violations)
            href=page.get_by_role('link',name='Daily Phone Planner').get_attribute('href')
            page.goto(href,wait_until='domcontentloaded');page.get_by_role('button',name='Forecast').click();page.get_by_text('Flight summary').wait_for(timeout=30000)
            expected_card_bg='rgb(24, 35, 33)' if page.evaluate("matchMedia('(prefers-color-scheme: dark)').matches") else 'rgb(255, 254, 250)'
            assert page.locator('[data-testid="stAlertContainer"]').first.evaluate("e=>getComputedStyle(e).backgroundColor")==expected_card_bg
            if axe_path.exists():
                page.add_script_tag(path=str(axe_path))
                violations=page.evaluate("async()=>{const r=await axe.run(document);return r.violations.filter(v=>['serious','critical'].includes(v.impact)).map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))}")
                assert not violations,('Planner result state',violations)
            for tab_name,expected_text in [('Simulator','Baseline position: simulator values match the saved forecast.'),('Sensitivity','Bars show how this MODEL'),('Plan trade-off','Pareto frontier'),('Trust','Transparent heuristic'),('Under the hood','Real pipeline trace')]:
                page.get_by_role('tab',name=tab_name).click()
                page.get_by_text(expected_text,exact=False).wait_for(timeout=60000)
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),tab_name
                if axe_path.exists():
                    page.add_script_tag(path=str(axe_path))
                    violations=page.evaluate("async()=>{const r=await axe.run(document);return r.violations.filter(v=>['serious','critical'].includes(v.impact)).map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))}")
                    assert not violations,(f'{tab_name} result state',violations)
            href=page.get_by_role('link',name='Will I Make It').get_attribute('href')
            page.goto(href,wait_until='domcontentloaded');page.get_by_role('button',name='Evaluate goal').click();page.get_by_text('Survival assessment').wait_for(timeout=30000)
            if axe_path.exists():
                page.add_script_tag(path=str(axe_path))
                violations=page.evaluate("async()=>{const r=await axe.run(document);return r.violations.filter(v=>['serious','critical'].includes(v.impact)).map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))}")
                assert not violations,('Goal result state',violations)
            href=page.get_by_role('link',name='Digital Use Profile').get_attribute('href')
            page.goto(href,wait_until='domcontentloaded')
            page.get_by_role('tab',name='CSV history').click()
            page.locator('input[type="file"]').set_input_files(str(ROOT/'docs'/'sample_history.csv'))
            page.get_by_text('Average profile').wait_for(timeout=30000)
            if axe_path.exists():
                page.add_script_tag(path=str(axe_path))
                violations=page.evaluate("async()=>{const r=await axe.run(document);return r.violations.filter(v=>['serious','critical'].includes(v.impact)).map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))}")
                assert not violations,('Profile history state',violations)
            href=page.get_by_role('link',name='Personal Fit').get_attribute('href');page.goto(href,wait_until='domcontentloaded');page.get_by_role('heading',name='Personal Fit').wait_for()
            page.locator('input[type="file"]').set_input_files(str(ROOT/'docs'/'sample_history_biased.csv'))
            page.get_by_role('button',name='Compare history').click();page.get_by_text('Back-test across 21 days').wait_for(timeout=60000)
            page.get_by_text('Unusual days',exact=True).wait_for(timeout=30000)
            if axe_path.exists():
                page.add_script_tag(path=str(axe_path))
                violations=page.evaluate("async()=>{const r=await axe.run(document);return r.violations.filter(v=>['serious','critical'].includes(v.impact)).map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))}")
                assert not violations,('Personal Fit history state',violations)
            assert not remotes and not errors,(remotes,errors)
            browser.close()
    finally:
        server.terminate()
        try:server.wait(timeout=8)
        except subprocess.TimeoutExpired:server.kill()
