"""Transparent domain and evidence checks for a forecast."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from pocketpilot.config import PROJECT_ROOT

NEAR_EDGE_PERCENTILE = 0.05  # Outer five percent of the observed training range.
SIMILARITY_FRACTION = 0.20  # A reference row is similar within +/-20% app and screen use.
MIN_SIMILAR_ROWS = 10  # Fewer nearby examples caps the label at Medium.


def trust_report(artifacts: dict, inputs: dict, forecast: dict) -> dict:
    ref = artifacts.get("reference_df", pd.DataFrame())
    bounds = artifacts.get("training_bounds", {})
    checks = []
    out = []
    near_edge=False
    values=(("app_usage_min","App minutes",float(inputs["app_usage_min"])),
            ("screen_on_hours","Screen-on hours",float(forecast["screen_used"])),
            ("apps_installed","Apps installed",float(inputs["apps_installed"])))
    for col, label, value in values:
        series = ref[col] if col in ref else pd.Series(dtype=float)
        lo, hi = (float(series.min()), float(series.max())) if len(series) else (np.nan,np.nan)
        outside = bool(len(series) and not lo <= value <= hi)
        percentile=float((series <= value).mean()) if len(series) else np.nan
        edge=bool(len(series) and not outside and (percentile<NEAR_EDGE_PERCENTILE or percentile>1-NEAR_EDGE_PERCENTILE))
        near_edge=near_edge or edge
        checks.append({"name":label,"status":"Outside training range" if outside else "Near edge" if edge else "In range" if len(series) else "Unavailable","value":value,"minimum":lo,"maximum":hi,"percentile":percentile})
        if outside: out.append(label)
    distance = None
    if len(ref) and all(c in ref for c in ("app_usage_min","screen_on_hours","apps_installed")):
        cols=["app_usage_min","screen_on_hours","apps_installed"]
        med=ref[cols].median(); scale=ref[cols].quantile(.75)-ref[cols].quantile(.25); scale=scale.replace(0,1)
        x=pd.Series({"app_usage_min":inputs["app_usage_min"],"screen_on_hours":forecast["screen_used"],"apps_installed":inputs["apps_installed"]})
        d=((ref[cols]-med)/scale).sub((x-med)/scale,axis=1).pow(2).sum(axis=1).pow(.5)
        distance=float(d.min())
        subset=ref[(ref.app_usage_min.between(inputs['app_usage_min']*(1-SIMILARITY_FRACTION),inputs['app_usage_min']*(1+SIMILARITY_FRACTION))) & (ref.screen_on_hours.between(forecast['screen_used']*(1-SIMILARITY_FRACTION),forecast['screen_used']*(1+SIMILARITY_FRACTION)))]
        same=int((subset.device_model==inputs['device_model']).sum()) if 'device_model' in subset else 0
        all_count=int(len(subset))
        checks.append({"name":"Similar reference users","status":"Computed","distance_iqr":distance,"all_devices":all_count,"same_device":same})
    else:
        all_count=same=0;checks.append({"name":"Similar reference users","status":"Unavailable","all_devices":0,"same_device":0})
    coverage=[]
    coverage_path=Path(PROJECT_ROOT)/'reports'/'metrics'/'risk_interval_coverage.csv'
    if coverage_path.exists():
        c=pd.read_csv(coverage_path)
        for resource in ('battery','data','screen_time'):
            part=c[c.task==resource]
            if not part.empty:
                rows=part.to_dict('records');coverage.extend(rows)
    checks.append({"name":"Held-out interval coverage","status":"Read from test evidence" if coverage else "Unavailable","coverage":coverage})
    meta=artifacts.get('metadata',{})
    typical={}
    for task in ('battery','data','screen_time'):
        m=meta.get(task,{}).get('test_metrics',{})
        pred_key={'battery':'battery_mah','data':'data_mb','screen_time':'screen_hours'}[task]
        if m: typical[task]={**m,"mae_percent_of_prediction":100*float(m['mae'])/max(float(forecast['predictions'][pred_key]),1e-9)}
    checks.append({"name":"Typical held-out error","status":"Read from model metadata" if typical else "Unavailable","metrics":typical})
    label="Low" if out else "Medium" if all_count<MIN_SIMILAR_ROWS or near_edge else "High"
    reasons=list(out)+([f"Only {all_count} similar reference rows; minimum for High is {MIN_SIMILAR_ROWS}."] if all_count<MIN_SIMILAR_ROWS else [])+(["At least one input is near the edge of the training distribution."] if near_edge else [])
    return {"label":label,"checks":checks,"reasons":reasons,"out_of_range":out,"coverage_note":"Empirical held-out interval coverage is shown for context; nominal intervals are not guarantees for an individual day.","bounds_keys":sorted(bounds)}
