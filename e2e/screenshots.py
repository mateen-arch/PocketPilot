"""Capture every routed page at desktop/mobile sizes in light and dark schemes."""
from pathlib import Path
import os,socket,subprocess,sys,time,urllib.request
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'docs'/'screenshots'/'ui';OUT.mkdir(parents=True,exist_ok=True)
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+str(ROOT)
p=subprocess.Popen([sys.executable,'-m','streamlit','run','streamlit_app.py','--server.headless','true','--server.port',str(port)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 deadline=time.monotonic()+35
 while time.monotonic()<deadline:
  try:
   if urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).read()==b'ok':break
  except Exception:time.sleep(.25)
 with sync_playwright() as pw:
  candidates=list((Path.home()/'AppData'/'Local'/'ms-playwright').glob('chromium-*/chrome-win64/chrome.exe'))
  browser=pw.chromium.launch(headless=True,executable_path=str(candidates[-1]) if candidates else None)
  for theme in ['light','dark']:
   for width in [1440,390]:
    page=browser.new_page(viewport={'width':width,'height':1000},color_scheme=theme,reduced_motion='reduce');page.goto(f'http://127.0.0.1:{port}',wait_until='domcontentloaded');page.locator('.pp-brand').wait_for(state='visible',timeout=30000);page.get_by_role('heading',name='PocketPilot · Will your phone make it through the day?').wait_for(timeout=30000);page.get_by_text('System status').wait_for(timeout=30000)
    if theme=='dark':
     if width<768:
      exp=page.locator('[data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"]').first
      if exp.is_visible():exp.click()
     page.get_by_text('Dark mode',exact=True).click();page.wait_for_timeout(400)
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT/f'home-{width}-{theme}.png'),full_page=True)
    for name in ['Daily Phone Planner','Will I Make It','Digital Use Profile','Personal Fit','Model Evaluation']:
     if width<768:
      exp=page.locator('[data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"]').first
      if exp.is_visible():exp.click()
     href=page.get_by_role('link',name=name).get_attribute('href');page.goto(href,wait_until='domcontentloaded');page.locator('.pp-brand').wait_for(state='visible',timeout=60000);page.get_by_role('heading',name=name).wait_for(timeout=60000)
     if width<768:
      close_btn=page.locator('[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebar"] button[aria-label*="Close"]').first
      if close_btn.is_visible():close_btn.click();page.wait_for_timeout(200)
     if name=='Daily Phone Planner':page.get_by_text('Battery daily budget (mAh)',exact=True).wait_for(timeout=30000)
     elif name=='Will I Make It':page.get_by_text('Minimum battery to keep (%)',exact=True).wait_for(timeout=30000)
     elif name=='Digital Use Profile':page.get_by_text('Classify observed days',exact=True).wait_for(timeout=30000)
     elif name=='Model Evaluation':
      page.get_by_role('heading',name='Model Evaluation').wait_for(timeout=30000)
      page.locator('.pp-table-region').first.wait_for(timeout=30000)
     page.wait_for_timeout(500);page.screenshot(path=str(OUT/f'{name.lower().replace(" ","-")}-{width}-{theme}.png'),full_page=True)
     if name in ('Daily Phone Planner','Will I Make It'):
      page.get_by_role('button',name='Forecast' if name=='Daily Phone Planner' else 'Evaluate goal').click()
      page.get_by_text('Explore this forecast',exact=True).wait_for(timeout=60000)
      for tab_name,slug,ready in [('Summary','summary','Download result (JSON)'),('Simulator','simulator','App minutes to cut'),('Sensitivity','sensitivity','Bars show how this MODEL'),('Plan trade-off','plan-tradeoff','Pareto frontier'),('Trust','trust','Transparent heuristic'),('Under the hood','under-the-hood','Real pipeline trace')]:
       page.get_by_role('tab',name=tab_name).click();page.get_by_text(ready,exact=False).wait_for(timeout=60000);page.wait_for_timeout(250)
       page.screenshot(path=str(OUT/f'{name.lower().replace(" ","-")}-{slug}-{width}-{theme}.png'),full_page=True)
     if name=='Model Evaluation':
      page.get_by_role('tab',name='Lab evaluation').click();page.get_by_text('Seeded extension evaluations',exact=False).wait_for(timeout=30000);page.screenshot(path=str(OUT/f'model-evaluation-lab-evaluation-{width}-{theme}.png'),full_page=True)
    page.close()
  browser.close()
finally:
 p.terminate()
 try:p.wait(timeout=8)
 except subprocess.TimeoutExpired:p.kill()
print('captured 76 base and feature screenshots')
