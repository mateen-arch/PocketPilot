"""Readable per-run trace assembled from public model trace and metadata."""
from __future__ import annotations
import pandas as pd
from pocketpilot.inference.trace import trace_pipeline
from pocketpilot.models.trainer import TASK_RAW_INPUTS_MAP


def trace_forecast(artifacts: dict, inputs: dict, forecast_result: dict) -> dict:
    rows={}
    X=pd.DataFrame([{k:inputs[k] for k in ("device_model","app_usage_min","screen_on_hours","apps_installed")}])
    for task in ("battery","data","screen_time"):
        model=artifacts["pipelines"][task]
        raw=X[TASK_RAW_INPUTS_MAP[task]]
        rows[task]=trace_pipeline(model,raw)
    metadata=artifacts.get("metadata",{})
    return {"inputs":dict(inputs),"excluded":["realised battery_mah","realised data_mb","behavior_class"],
      "stages":rows,"predictions":dict(forecast_result["predictions"]),"metadata":metadata,
      "risk":forecast_result["risk"],"screen_source":forecast_result["screen_source"]}
