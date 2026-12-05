"""Create a clearly synthetic biased history for the Personal Fit walkthrough."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from pocketpilot.inference.predictor import load_artifacts,forecast

def make_sample(path=ROOT/'docs'/'sample_history_biased.csv'):
    artifacts=load_artifacts();rng=np.random.default_rng(20261205);rows=[]
    device='Google Pixel 5';apps=45
    for i in range(21):
        app=float(rng.integers(150,430));screen=float(rng.uniform(3.1,7.2))
        base=forecast(artifacts,{'device_model':device,'app_usage_min':app,'screen_on_hours':screen,'apps_installed':apps},
          {'battery_mah':1e6,'data_mb':1e6,'screen_hours':24},True)['predictions']
        outlier=2.0 if i==20 else 1.0
        rows.append({'date':(pd.Timestamp('2026-11-15')+pd.Timedelta(int(i),unit='D')).date().isoformat(),
          'app_usage_min':round(app,1),'screen_on_hours':round(screen,2),
          'battery_mah':round(base['battery_mah']*1.15*outlier*float(rng.normal(1,.012)),2),
          'data_mb':round(base['data_mb']*1.15*outlier*float(rng.normal(1,.012)),2)})
    pd.DataFrame(rows).to_csv(path,index=False)
    print(f'Wrote synthetic demo history: {path} ({len(rows)} rows; known 15% multiplicative bias; seed=20261205)')
if __name__=='__main__':make_sample()
