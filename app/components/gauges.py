"""Accessible compact resource gauge with bounded SVG geometry."""
import html
import math

def gauge_svg(title: str,predicted: float,budget: float,unit: str,level: str) -> str:
    predicted=max(0.0,float(predicted));budget=max(0.001,float(budget));maximum=max(budget*1.4,predicted*1.2,1.0)
    ratio=min(1.0,predicted/maximum);tick=min(1.0,budget/maximum)
    angle=-135+ratio*270;rad=math.radians(angle);x=50+35*math.cos(rad);y=55+35*math.sin(rad)
    title=html.escape(str(title));unit=html.escape(str(unit));level=html.escape(str(level))
    return f'<svg viewBox="0 0 100 64" role="meter" aria-label="{title}: {predicted:.1f} of {budget:.1f} {unit}, {level}" aria-valuemin="0" aria-valuemax="{maximum:.2f}" aria-valuenow="{min(predicted,maximum):.2f}" xmlns="http://www.w3.org/2000/svg"><path d="M15 55 A35 35 0 1 1 85 55" fill="none" stroke="var(--line, #d9ded8)" stroke-width="7" stroke-linecap="round"/><path d="M15 55 A35 35 0 1 1 85 55" fill="none" stroke="#147d78" stroke-width="7" stroke-linecap="round" pathLength="100" stroke-dasharray="{ratio*100:.2f} 100"/><line x1="50" y1="55" x2="{50+35*math.cos(math.radians(-135+tick*270)):.2f}" y2="{55+35*math.sin(math.radians(-135+tick*270)):.2f}" stroke="#b53f48" stroke-width="2"/><line x1="50" y1="55" x2="{x:.2f}" y2="{y:.2f}" stroke="var(--ink, #182629)" stroke-width="2"/><circle cx="50" cy="55" r="3" fill="var(--ink, #182629)"/></svg>'
