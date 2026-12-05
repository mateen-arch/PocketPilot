"""Retrospective personal-fit estimates using validated history and engine forecasts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pocketpilot.inference.predictor import forecast
from pocketpilot.risk.probabilistic_risk import predict_interval

MIN_DAYS = 5
SHRINKAGE_K = 5
FACTOR_RANGE = (0.5, 2.0)
BOOTSTRAP_RESAMPLES = 1000


def personal_fit(artifacts: dict, history: pd.DataFrame, device_model: str, apps_installed: int,
                 budgets: dict | None = None, seed: int = 2026) -> dict:
    required={"app_usage_min","screen_on_hours","battery_mah","data_mb"}
    if not required.issubset(history.columns): raise ValueError(f"History must include {sorted(required)}.")
    if not 1 <= len(history) <= 366: raise ValueError("History must contain 1 to 366 days.")
    n=len(history); preds=[]; flags=[]
    for _,row in history.iterrows():
        f=forecast(artifacts,{"device_model":device_model,"app_usage_min":float(row.app_usage_min),
            "screen_on_hours":float(row.screen_on_hours),"apps_installed":int(apps_installed)},
            {"battery_mah":1e6,"data_mb":1e6,"screen_hours":1e3},screen_known=True)
        p=f["predictions"];preds.append(p)
        bat90=predict_interval(artifacts["risk"]["battery"],p["battery_mah"],.9)
        data90=predict_interval(artifacts["risk"]["data"],p["data_mb"],.9)
        flags.append({"battery_unusual":not bat90[0]<=float(row.battery_mah)<=bat90[1],
                      "data_unusual":not data90[0]<=float(row.data_mb)<=data90[1],
                      "battery_low90":bat90[0],"battery_high90":bat90[1],
                      "data_low90":data90[0],"data_high90":data90[1]})
    result=history.reset_index(drop=True).copy()
    result["predicted_battery_mah"]=[p["battery_mah"] for p in preds]
    result["predicted_data_mb"]=[p["data_mb"] for p in preds]
    for key in flags[0]: result[key]=[f[key] for f in flags]
    factors={}
    rng=np.random.default_rng(seed)
    for key,actual in (("battery",result.battery_mah.to_numpy()),("data",result.data_mb.to_numpy())):
        predicted=result[f"predicted_{key}_mah" if key=="battery" else "predicted_data_mb"].to_numpy()
        ratios=actual/np.maximum(predicted,1e-9)
        robust=float(np.median(ratios)); weight=n/(n+SHRINKAGE_K)
        estimate=float(np.clip(1+weight*(robust-1),*FACTOR_RANGE))
        if n>=MIN_DAYS:
            samples=np.median(rng.choice(ratios,(BOOTSTRAP_RESAMPLES,n),replace=True),axis=1)
            shrunk=1+weight*(samples-1); interval=tuple(float(x) for x in np.quantile(np.clip(shrunk,*FACTOR_RANGE),[.05,.95]))
        else: interval=None
        factors[key]={"factor":estimate if n>=MIN_DAYS else None,"raw_median_ratio":robust,
            "shrinkage_weight":weight,"interval_90":interval,"days":n,"minimum_days":MIN_DAYS}
    report={"history":result,"factors":factors,"days":n,
       "unusual_days":result[result.battery_unusual|result.data_unusual].copy(),
       "budget_counts":None,"seed":seed,
       "limitation":"Retrospective back-test only; this does not establish a personal model from population data."}
    if budgets:
        result['battery_over_budget']=result.battery_mah>float(budgets['battery_mah'])
        result['data_over_budget']=result.data_mb>float(budgets['data_mb'])
        result['screen_over_budget']=result.screen_on_hours>float(budgets['screen_hours'])
        report["budget_counts"]={"battery":int(result.battery_over_budget.sum()),
            "data":int(result.data_over_budget.sum()),
            "screen_time":int(result.screen_over_budget.sum())}
    return report
