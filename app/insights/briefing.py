"""Deterministic, plain-language summaries based on engine outputs."""
from __future__ import annotations


def forecast_briefing(forecast: dict, survival: dict | None = None, plan: dict | None = None,
                      sensitivity_frame=None, trust: dict | None = None) -> str:
    preds = forecast.get("predictions", {})
    risks = forecast.get("risk", {})
    worst = max(((v.get("p_overrun", 0), k, v) for k, v in risks.items()), default=(0, "resources", {}))
    resource = {"battery": "battery", "data": "mobile data", "screen_time": "screen time"}.get(worst[1], worst[1])
    line = f"The model's highest estimated budget-overrun risk is {resource} ({worst[0]:.0%}); its forecast is {preds.get('battery_mah', 0):.0f} mAh battery drain, {preds.get('data_mb', 0):.0f} MB data and {preds.get('screen_hours', 0):.1f} h screen time."
    if survival:
        line += f" Estimated survival is {survival.get('hours_until_threshold', 0):.1f} hours under the even-drain assumption, with {survival.get('p_make_it', 0):.0%} estimated chance of reaching the target."
    if plan and plan.get("status") == "plan_found" and plan.get("best"):
        best = plan["best"]
        line += f" The engine's lowest-cost feasible suggestion has action cost {best.get('action_cost', 0):.1f}."
    elif plan and plan.get("status") == "not_achievable" and plan.get("best"):
        line += f" The engine found no plan that meets every limit; its closest available alternative has action cost {plan['best'].get('action_cost',0):.1f}."
    elif plan and plan.get("status") == "already_within_budget":
        line += " No change is needed to remain within the supplied budgets."
    if sensitivity_frame is not None and not sensitivity_frame.empty:
        rows=sensitivity_frame.dropna(subset=["battery_delta"])
        if not rows.empty:
            row=rows.loc[rows.battery_delta.abs().idxmax()]
            line += f" Battery forecast changed most for {row['input']} in the tested one-at-a-time comparisons ({row['battery_delta']:+.0f} mAh); this describes model response, not cause."
    if trust:
        line += f" Trust check: {trust.get('label','Unavailable')} based on training range and nearby reference examples."
    return line
