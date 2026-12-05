"""Accessible battery reserve timeline built from survival engine output."""
import html

def timeline_svg(start_hour:float,needed_hours:float,survival_hours:float,lower_hours:float,upper_hours:float)->str:
    span=max(float(needed_hours),0.5); scale=760/span
    x0=50; x1=810
    lo=max(0,min(span,float(lower_hours))); hi=max(lo,min(span,float(upper_hours))); point=max(0,min(span,float(survival_hours)))
    px=x0+point*scale;lx=x0+lo*scale;hx=x0+hi*scale
    return f'<svg viewBox="0 0 860 100" role="img" aria-label="Battery reserve timeline from hour {start_hour:.1f} for {span:.1f} hours; expected reserve at {point:.1f} hours" xmlns="http://www.w3.org/2000/svg"><line x1="{x0}" y1="50" x2="{x1}" y2="50" stroke="#9aa8a1" stroke-width="4"/><rect x="{lx:.1f}" y="39" width="{max(0,hx-lx):.1f}" height="22" rx="8" fill="#f3c36a" opacity=".45"/><line x1="{px:.1f}" y1="28" x2="{px:.1f}" y2="72" stroke="#b53f48" stroke-width="4"/><circle cx="{px:.1f}" cy="50" r="7" fill="#b53f48"/><text x="50" y="88" font-size="13" fill="var(--muted, #5d6c6d)">{start_hour:.1f} now</text><text x="810" y="88" text-anchor="end" font-size="13" fill="var(--muted, #5d6c6d)">target +{span:.1f} h</text></svg>'
