def risk_view(risk):
    level=risk.get('level','Watch'); return {'label':level,'icon':{'Safe':'✓','Watch':'!','Likely exceed':'↑'}.get(level,'•'),'color':{'Safe':'safe','Watch':'watch','Likely exceed':'risk'}.get(level,'watch')}
def plan_sentences(plan):
    if not plan:return []
    out=[]
    if plan.get('app_cut_min',0):out.append(f"Cut app use by {plan['app_cut_min']:.0f} min")
    if plan.get('screen_cut_hours',0):out.append(f"Cut screen time by {plan['screen_cut_hours']:.1f} h")
    if plan.get('wifi_share',0):
        share=float(plan['wifi_share'])
        pct=share*100 if 0 < share <= 1 else share
        out.append(f"Shift {pct:.0f}% of data to Wi-Fi (assumption)")
    if plan.get('power_saving'):out.append('Turn on power saving (assumption)')
    return out
