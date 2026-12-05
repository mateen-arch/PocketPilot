"""Small safe scenario portfolio and strict JSON interchange."""
from __future__ import annotations
import json
from pocketpilot.config import KNOWN_DEVICES

MAX_SCENARIOS=3
MAX_JSON_BYTES=500_000
ALLOWED={"name","inputs","app_cut_min","screen_cut_hours","wifi_share","power_saving","action_cost","forecast","survival"}

def validate_scenarios(raw: bytes | str) -> list[dict]:
    data=raw.encode('utf-8') if isinstance(raw,str) else raw
    if not isinstance(data,bytes) or len(data)>MAX_JSON_BYTES: raise ValueError("Scenario JSON exceeds the 500 KB limit.")
    try: obj=json.loads(data)
    except (UnicodeDecodeError,json.JSONDecodeError) as e: raise ValueError("Scenario JSON is not valid UTF-8 JSON.") from e
    if isinstance(obj,dict):
        if set(obj)-{"inputs","outputs","created_at","model_metadata","scenarios"} or not isinstance(obj.get('scenarios'),list):
            raise ValueError("JSON must be a scenario list or a PocketPilot result export with a scenarios list.")
        obj=obj['scenarios']
    if not isinstance(obj,list) or len(obj)>MAX_SCENARIOS: raise ValueError("Scenario file must be a list with at most three entries.")
    out=[]
    for i,item in enumerate(obj):
        if not isinstance(item,dict) or set(item)-ALLOWED: raise ValueError(f"Scenario {i+1} contains unsupported fields.")
        name=item.get('name');inputs=item.get('inputs')
        if not isinstance(name,str) or not name.strip() or len(name)>80: raise ValueError(f"Scenario {i+1} needs a name up to 80 characters.")
        if not isinstance(inputs,dict) or inputs.get('device_model') not in KNOWN_DEVICES: raise ValueError(f"Scenario {i+1} has an unknown device model.")
        if set(inputs)!={"device_model","app_usage_min","screen_on_hours","apps_installed"}: raise ValueError(f"Scenario {i+1} inputs have missing or unsupported fields.")
        try:
            app=float(inputs['app_usage_min']);screen=float(inputs['screen_on_hours']);apps=float(inputs['apps_installed'])
            cut=float(item.get('app_cut_min',0));scut=float(item.get('screen_cut_hours',0));wifi=float(item.get('wifi_share',0));power=item.get('power_saving',False)
        except (KeyError,TypeError,ValueError) as e: raise ValueError(f"Scenario {i+1} has invalid numeric inputs.") from e
        if not (1<=app<=1440 and .1<=screen<=24 and 0<=apps<=500 and 0<=cut<=1440 and 0<=scut<=24 and 0<=wifi<=1 and isinstance(power,bool)):
            raise ValueError(f"Scenario {i+1} has values outside the accepted ranges.")
        out.append({"name":name,"inputs":{"device_model":inputs['device_model'],"app_usage_min":app,"screen_on_hours":screen,"apps_installed":int(apps)},"app_cut_min":cut,"screen_cut_hours":scut,"wifi_share":wifi,"power_saving":power})
    return out

def add_scenario(store: list[dict], scenario: dict) -> list[dict]:
    if len(store)>=MAX_SCENARIOS: raise ValueError("You can save up to three scenarios.")
    if not scenario.get('name','').strip() or len(scenario['name'])>80: raise ValueError("Scenario name must be 1 to 80 characters.")
    return [*store,scenario]
