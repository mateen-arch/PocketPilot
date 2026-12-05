"""Light what-if path backed by the engine's own scenario evaluator."""
from __future__ import annotations
import pandas as pd
from pocketpilot.planner.scenarios import evaluate_scenarios
from pocketpilot.planner.action_cost import action_cost
from pocketpilot.inference.predictor import forecast, survival
from pocketpilot.risk.probabilistic_risk import assess_budget
from pocketpilot import config


def simulate(artifacts: dict, inputs: dict, budgets: dict, survival_inputs: dict,
             app_cut_min: int = 0, screen_cut_hours: float = 0., wifi_share: float = 0.,
             power_saving: bool = False, screen_known: bool = True) -> dict:
    grid=pd.DataFrame([{"app_cut_min":int(app_cut_min),"screen_cut_hours":float(screen_cut_hours),
                        "wifi_share":float(wifi_share),"power_saving":bool(power_saving)}])
    evaluated=evaluate_scenarios({**inputs,"screen_on_hours":float(inputs.get("screen_on_hours",5))},grid,
                                 artifacts["pipelines"],artifacts["training_bounds"]).iloc[0]
    if not bool(evaluated["within_bounds"]): raise ValueError("This change would move usage below the training range.")
    changed={**inputs,"app_usage_min":float(evaluated["new_app"]),"screen_on_hours":float(evaluated["new_screen"])}
    f=forecast(artifacts,changed,budgets,screen_known=True)
    # Mirror planner's documented post-prediction Wi-Fi and power-saving assumptions.
    battery=float(evaluated["battery_pred"]);data=float(evaluated["data_pred"]);screen=float(evaluated["screen_pred"])
    f["predictions"]={"battery_mah":battery,"data_mb":data,"screen_hours":screen}
    f["risk"]={"battery":assess_budget(artifacts["risk"]["battery"],battery,float(budgets["battery_mah"])),
               "data":assess_budget(artifacts["risk"]["data"],data,float(budgets["data_mb"])),
               "screen_time":assess_budget(artifacts["risk"]["screen_time"],screen,float(budgets["screen_hours"]))}
    s=survival(artifacts,f,survival_inputs["battery_capacity_mah"],survival_inputs["current_battery_pct"],
       survival_inputs["current_hour"],survival_inputs["need_until_hour"],survival_inputs["min_battery_pct"])
    cost=float(action_cost(grid).iloc[0])
    return {"inputs":changed,"forecast":f,"survival":s,"action_cost":cost,
            "assumptions":["Wi-Fi share is an assumption." if wifi_share else None,
                           f"Power-saving multiplier {config.POWER_SAVING_BATTERY_MULTIPLIER} is an assumption." if power_saving else None],
            "scenario_evaluation":evaluated.to_dict()}
