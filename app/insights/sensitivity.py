"""One-at-a-time sensitivity using PocketPilot's public inference engine."""
from __future__ import annotations
import pandas as pd
from pocketpilot.config import KNOWN_DEVICES
from pocketpilot.inference.predictor import forecast as run_forecast, survival as run_survival


def sensitivity(artifacts: dict, inputs: dict, budgets: dict, survival_inputs: dict,
                screen_known: bool = True, change_pct: int = 20) -> pd.DataFrame:
    if change_pct not in (10, 20, 30):
        raise ValueError("Change percentage must be 10, 20 or 30.")
    def evaluate(values):
        f=run_forecast(artifacts,values,budgets,screen_known=bool(values.get('screen_known',True)))
        s=run_survival(artifacts,f,survival_inputs['battery_capacity_mah'],survival_inputs['current_battery_pct'],
            survival_inputs['current_hour'],survival_inputs['need_until_hour'],survival_inputs.get('min_battery_pct',15))
        return f,s
    bf, bs = evaluate(inputs)
    rows = []
    variations = []
    ref=artifacts.get('reference_df')
    for key, label in (("app_usage_min", "App minutes"), ("apps_installed", "Apps installed")):
        low, high = ((1, 1440) if key == "app_usage_min" else (0, 500))
        if isinstance(ref,pd.DataFrame) and key in ref and len(ref):
            low=max(low,float(ref[key].min()));high=min(high,float(ref[key].max()))
        for direction in (-1, 1):
            raw = float(inputs[key]) * (1 + direction * change_pct / 100)
            val = min(high, max(low, raw))
            item = dict(inputs); item[key] = int(val) if key == "apps_installed" else val
            variations.append((label, direction, val != raw, item))
    if screen_known:
        for direction in (-1, 1):
            raw = float(inputs["screen_on_hours"]) * (1 + direction * change_pct / 100)
            lo=max(.1,float(artifacts.get('training_bounds',{}).get('screen_min',artifacts.get('training_bounds',{}).get('screen_on_hours',.1))))
            if isinstance(ref,pd.DataFrame) and 'screen_on_hours' in ref and len(ref):hi=min(24,float(ref.screen_on_hours.max()))
            else:hi=24
            val = min(hi, max(lo, raw)); item = dict(inputs); item["screen_on_hours"] = val
            variations.append(("Screen-on hours", direction, val != raw, item))
    else:
        rows.append({"input":"Screen-on hours", "change":"Skipped", "clamped":False,
                     "battery_delta":None,"data_delta":None,"screen_delta":None,"survival_delta":None})
    for device in KNOWN_DEVICES:
        item = dict(inputs); item["device_model"] = device
        variations.append((f"Device: {device}", 0, False, item))
    for label, direction, clamped, item in variations:
        f, s = evaluate(item)
        sign = "+" if direction > 0 else "-" if direction < 0 else ""
        rows.append({"input":label, "change":f"{sign}{change_pct}%" if direction else "Device swap",
            "clamped":clamped, "battery_delta":f["predictions"]["battery_mah"]-bf["predictions"]["battery_mah"],
            "data_delta":f["predictions"]["data_mb"]-bf["predictions"]["data_mb"],
            "screen_delta":f["predictions"]["screen_hours"]-bf["predictions"]["screen_hours"],
            "survival_delta":s["hours_until_threshold"]-bs["hours_until_threshold"]})
    return pd.DataFrame(rows)


def sensitivity_takeaway(frame: pd.DataFrame, metric: str = "battery_delta") -> str:
    usable = frame.dropna(subset=[metric]).copy()
    if usable.empty: return "No comparable perturbations are available."
    row = usable.loc[usable[metric].abs().idxmax()]
    return f"The largest one-at-a-time change in this model output came from {row['input']}: {row[metric]:+.1f}."
