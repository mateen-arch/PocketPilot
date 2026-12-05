"""Derived monthly data pacing estimates; no monthly probability is implied."""
from __future__ import annotations

import math


def monthly_projection(data_left_mb: float, days_left: int, daily_forecast_mb: float) -> dict:
    """Return daily allowance, estimated coverage days and run-out date offset."""
    left, days, daily = float(data_left_mb), int(days_left), float(daily_forecast_mb)
    if not math.isfinite(left) or left < 0:
        raise ValueError("Data left must be a finite non-negative number.")
    if days < 1 or days > 366:
        raise ValueError("Days left must be between 1 and 366.")
    if not math.isfinite(daily) or daily < 0:
        raise ValueError("Daily forecast must be finite and non-negative.")
    return {"daily_allowance_mb": left / days, "coverage_days": math.inf if daily == 0 else left / daily,
            "runout_day_offset": None if daily == 0 or left >= daily * days else max(1, math.ceil(left / daily)),
            "days_left": days, "data_left_mb": left, "daily_forecast_mb": daily,
            "label": "derived estimate"}
