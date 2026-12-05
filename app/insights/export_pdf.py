"""One-page offline PDF and JSON exports derived only from a ResultRecord."""
from __future__ import annotations
from dataclasses import asdict,is_dataclass
from io import BytesIO
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DISCLAIMER="PocketPilot is a research and educational prototype trained on aggregated public mobile-usage records. It estimates daily behavior patterns and should not be interpreted as an operating-system-level battery monitor."

def _record(value): return asdict(value) if is_dataclass(value) else value
def _clean(value):
    if hasattr(value,'to_dict'):return value.to_dict(orient='records')
    if hasattr(value,'item'):return value.item()
    if isinstance(value,dict):return {str(k):_clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_clean(v) for v in value]
    return value

def flight_json(record, metadata=None) -> str:
    data=_record(record)
    snap=data.get('inputs_snapshot',{});result=data.get('engine_result',{});f=result.get('forecast',{})
    scenario={'name':'Exported flight plan baseline','inputs':{'device_model':snap.get('device_model'),'app_usage_min':snap.get('app_usage_min'),
        'screen_on_hours':f.get('screen_used',snap.get('screen_on_hours')),'apps_installed':snap.get('apps_installed')},
        'app_cut_min':0,'screen_cut_hours':0,'wifi_share':0,'power_saving':False}
    return json.dumps(_clean({'inputs':snap,'outputs':result,'created_at':data.get('created_at'),
        'model_metadata':metadata or {},'scenarios':[scenario]}),indent=2,allow_nan=False)

def flight_pdf(record, trust_label='Unavailable', reasons=None) -> bytes:
    rec=_record(record);inputs=rec['inputs_snapshot'];result=rec['engine_result'];f=result['forecast'];s=result['survival']
    buf=BytesIO()
    with PdfPages(buf) as pdf:
        fig=plt.figure(figsize=(8.27,11.69),facecolor='#f4f7f5')
        fig.text(.08,.95,'POCKETPILOT  /  PHONE FLIGHT PLAN',fontsize=17,weight='bold',color='#15332e')
        fig.text(.08,.92,f"Created: {rec.get('created_at','')}",fontsize=8,color='#53645f')
        fig.text(.08,.875,'Daily forecast',fontsize=13,weight='bold',color='#15332e')
        lines=[f"Device: {str(inputs.get('device_model',''))[:52]}",f"App use: {inputs.get('app_usage_min',0):,.1f} min · Screen time: {f['predictions']['screen_hours']:,.2f} h",
               f"Apps installed: {inputs.get('apps_installed',0)} · Battery capacity: {inputs.get('battery_capacity_mah',0):,.0f} mAh · Battery now: {inputs.get('current_battery_pct',0):.1f}%",
               f"Battery drain: {f['predictions']['battery_mah']:,.1f} mAh · Data: {f['predictions']['data_mb']:,.1f} MB",
               f"Verdict: {str(result.get('verdict',''))[:150]}",f"Estimated survival: {s['hours_until_threshold']:.2f} h · Needed: {s['hours_needed']:.2f} h · P(make it): {s['p_make_it']:.1%} (even-drain assumption)",
               f"Trust check: {trust_label} (heuristic label, not a probability)"]
        y=.84
        for line in lines:fig.text(.08,y,line,fontsize=9,color='#243a35');y-=.032
        fig.text(.08,y-.01,'Resource budgets',fontsize=12,weight='bold',color='#15332e'); y-=.05
        axes=fig.add_axes([.11,y-.14,.78,.14]);keys=['battery','data','screen_time'];labels=['Battery · mAh','Mobile data · MB','Screen time · h'];vals=[];bud=[]
        for key in keys:
            risk=f['risk'][key];vals.append(float(risk['predicted']));bud.append(max(float(risk['budget']),1e-9))
        axes.barh(labels,[min(1.4,v/b) for v,b in zip(vals,bud)],color='#19877c');axes.axvline(1,color='#d28b49',linestyle='--',linewidth=1);axes.set_xlim(0,1.4);axes.set_xlabel('Predicted / budget (1.0 = budget)');axes.grid(axis='x',alpha=.15)
        for i,(v,b,key) in enumerate(zip(vals,bud,keys)):axes.text(min(1.37,v/b),i,f'  {v:,.1f} / {b:,.1f} · {f["risk"][key]["level"]}',va='center',fontsize=8)
        plan=result.get('plan') or {};best=plan.get('best');yy=y-.21
        fig.text(.08,yy,'Recommended plan',fontsize=12,weight='bold',color='#15332e');yy-=.035
        plan_line='No change required.' if plan.get('status')=='already_within_budget' else f"Action cost {best.get('action_cost',0):.1f}" if best else 'No feasible plan; engine returned its best available result.'
        fig.text(.08,yy,plan_line,fontsize=9,color='#243a35');yy-=.03
        for item in (reasons or plan.get('assumptions_used',[]) or [])[:3]:
            fig.text(.1,yy,'• '+str(item)[:110],fontsize=8,color='#53645f');yy-=.025
        fig.text(.08,.145,'Assumptions',fontsize=11,weight='bold',color='#15332e')
        assumptions=list(s.get('assumptions',[]))+list(plan.get('assumptions_used',[]))
        fig.text(.08,.116,'; '.join(str(x)[:120] for x in assumptions)[:280] or 'No additional assumptions recorded.',fontsize=7,color='#53645f',wrap=True)
        fig.text(.08,.055,DISCLAIMER,fontsize=7,color='#53645f',wrap=True)
        pdf.savefig(fig);plt.close(fig)
    return buf.getvalue()
