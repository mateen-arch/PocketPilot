"""Opt-in post-processing view; trained model forecasts remain visible unchanged."""
from pocketpilot.risk.probabilistic_risk import assess_budget
from pocketpilot.inference.predictor import survival

def calibrated_view(artifacts, forecast_result, factors, budgets, survival_inputs):
    if not factors or not factors.get("battery") or not factors.get("data"):
        return None
    pred=dict(forecast_result["predictions"])
    pred["battery_mah"]*=float(factors["battery"]);pred["data_mb"]*=float(factors["data"])
    risks={"battery":assess_budget(artifacts["risk"]["battery"],pred["battery_mah"],budgets["battery_mah"]),
           "data":assess_budget(artifacts["risk"]["data"],pred["data_mb"],budgets["data_mb"]),
           "screen_time":forecast_result["risk"]["screen_time"]}
    f={**forecast_result,"predictions":pred,"risk":risks}
    s=survival(artifacts,f,survival_inputs["battery_capacity_mah"],survival_inputs["current_battery_pct"],
      survival_inputs["current_hour"],survival_inputs["need_until_hour"],survival_inputs["min_battery_pct"])
    return {"forecast":f,"survival":s,"label":"Post-processing layer; the trained models are unchanged."}
