"""Capture the real Planner input and output states for desktop/mobile and color schemes."""
from pathlib import Path
import os,socket,subprocess,sys,time,urllib.request
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'docs'/'screenshots'/'ui';OUT.mkdir(parents=True,exist_ok=True)
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+str(ROOT)
proc=subprocess.Popen([sys.executable,'-m','streamlit','run','streamlit_app.py','--server.headless','true','--server.port',str(port)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 end=time.monotonic()+35
 while time.monotonic()<end:
  try:
   if urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).read()==b'ok':break
  except Exception:time.sleep(.25)
 with sync_playwright() as pw:
  candidates=list((Path.home()/'AppData'/'Local'/'ms-playwright').glob('chromium-*/chrome-win64/chrome.exe'));browser=pw.chromium.launch(headless=True,executable_path=str(candidates[-1]) if candidates else None)
  for width in [1440,390]:
   for scheme in ['light','dark']:
    page=browser.new_page(viewport={'width':width,'height':1000},color_scheme=scheme,reduced_motion='reduce');page.goto(f'http://127.0.0.1:{port}',wait_until='domcontentloaded')
    href=page.get_by_role('link',name='Daily Phone Planner').get_attribute('href');page.goto(href,wait_until='domcontentloaded');page.locator('.pp-brand').wait_for(state='visible',timeout=30000);page.get_by_role('heading',name='Daily Phone Planner').wait_for(timeout=30000);page.get_by_text('Battery daily budget (mAh)',exact=True).wait_for(timeout=30000)
    page.screenshot(path=str(OUT/f'planner-inputs-{width}-{scheme}.png'),full_page=True)
    page.get_by_role('button',name='Forecast').click();page.get_by_text('Flight summary').wait_for(timeout=30000);page.wait_for_timeout(500)
    page.screenshot(path=str(OUT/f'planner-result-{width}-{scheme}.png'),full_page=True);page.close()
  browser.close()
finally:
 proc.terminate()
 try:proc.wait(timeout=10)
 except subprocess.TimeoutExpired:proc.kill()
print('captured 8 Planner state screenshots')
