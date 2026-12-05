"""Seeded extension checks on the held-out split; writes ext_*.csv evidence."""
from __future__ import annotations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import numpy as np
import pandas as pd
from pocketpilot.config import PROJECT_ROOT
from pocketpilot.inference.predictor import load_artifacts,forecast
from pocketpilot.risk.probabilistic_risk import predict_interval
from pocketpilot.models.trainer import TASK_RAW_INPUTS_MAP,TASK_TARGET_MAP
from app.insights.calibration import MIN_DAYS,SHRINKAGE_K,FACTOR_RANGE
from app.insights.trust import trust_report

SEED=20261205
BIAS_LEVELS=(.8,.9,1.,1.1,1.2,1.5)
USER_DAYS=(3,5,7,14,30)
N_USERS=30

def main():
    rng=np.random.default_rng(SEED);art=load_artifacts();test=pd.read_csv(PROJECT_ROOT/'data'/'processed'/'ds1_test.csv');out=PROJECT_ROOT/'reports'/'metrics';out.mkdir(parents=True,exist_ok=True)
    predicted={};
    for task in ('battery','data','screen_time'):
        X=test[TASK_RAW_INPUTS_MAP[task]];predicted[task]=art['pipelines'][task].predict(X)
    # (1) Bias recovery: split held-out rows into history and evaluation draws.
    recovery=[]
    for task in ('battery','data'):
        ratios=test[TASK_TARGET_MAP[task]].to_numpy()/np.maximum(predicted[task],1e-9)
        for bias in BIAS_LEVELS:
            for k in USER_DAYS:
                errors=[];biases=[];covers=[];needs=0
                for _ in range(N_USERS):
                    sample=rng.choice(ratios,k,replace=True)*bias
                    median=float(np.median(sample));weight=k/(k+SHRINKAGE_K)
                    factor=float(np.clip(1+weight*(median-1),*FACTOR_RANGE))
                    errors.append(abs(factor-bias));biases.append(factor-bias);needs+=k<MIN_DAYS
                    boot=np.median(rng.choice(sample,(1000,k),replace=True),axis=1);bounds=np.quantile(np.clip(1+weight*(boot-1),*FACTOR_RANGE),[.05,.95]);covers.append(bounds[0]<=bias<=bounds[1])
                recovery.append({'task':task,'true_bias':bias,'history_days':k,'users':N_USERS,'mean_abs_factor_error':float(np.mean(errors)),'estimator_bias':float(np.mean(biases)),'bootstrap_90_coverage':float(np.mean(covers)),'share_correctly_needing_more_days':float(needs/N_USERS),'seed':SEED})
    pd.DataFrame(recovery).to_csv(out/'ext_calibration_recovery.csv',index=False,float_format='%.10f')
    # (2) Trust label validity on held-out examples.
    trust_rows=[]
    for i,row in test.iterrows():
        x={'device_model':row.device_model,'app_usage_min':float(row.app_usage_min),'screen_on_hours':float(row.screen_on_hours),'apps_installed':int(row.apps_installed)}
        f=forecast(art,x,{'battery_mah':1e6,'data_mb':1e6,'screen_hours':100},True);label=trust_report(art,x,f)['label']
        trust_rows.append({'trust_label':label,'battery_error':float(row.battery_mah-f['predictions']['battery_mah']),'battery_actual':float(row.battery_mah),'data_error':float(row.data_mb-f['predictions']['data_mb']),'data_actual':float(row.data_mb)})
    tr=pd.DataFrame(trust_rows);valid=[]
    for label,g in tr.groupby('trust_label'):
        for task in ('battery','data'):
            e=g[f'{task}_error'];valid.append({'trust_label':label,'task':task,'count':len(g),'mae':float(e.abs().mean()),'rmse':float(np.sqrt(np.mean(e**2)))})
    valid_df=pd.DataFrame(valid);valid_df.to_csv(out/'ext_trust_validity.csv',index=False,float_format='%.10f')
    low=valid_df[valid_df.trust_label=='Low'];high=valid_df[valid_df.trust_label=='High']
    holds=bool(not low.empty and not high.empty and all(float(low[low.task==t].mae.iloc[0])>float(high[high.task==t].mae.iloc[0]) for t in ('battery','data')))
    # (3) Sensitivity direction for +20% screen input, only where it stays in training range.
    signs=[];magnitudes=[];screen=test.screen_on_hours.to_numpy();upper=float(test.screen_on_hours.max())
    for i,row in test.iterrows():
        base={'device_model':row.device_model,'app_usage_min':row.app_usage_min,'screen_on_hours':row.screen_on_hours,'apps_installed':row.apps_installed}
        changed={**base,'screen_on_hours':min(upper,float(row.screen_on_hours)*1.2)}
        X=pd.DataFrame([base])[TASK_RAW_INPUTS_MAP['battery']];X2=pd.DataFrame([changed])[TASK_RAW_INPUTS_MAP['battery']]
        delta=float(art['pipelines']['battery'].predict(X2)[0]-art['pipelines']['battery'].predict(X)[0]);signs.append(delta>0);magnitudes.append(delta)
    pd.DataFrame([{'task':'battery','positive_response_share':float(np.mean(signs)),'median_delta_mah':float(np.median(magnitudes)),'rows':len(signs),'perturbation_pct':20}]).to_csv(out/'ext_sensitivity_sanity.csv',index=False,float_format='%.10f')
    # (4) Standard versus personal-factor interval coverage under injected bias.
    interval_rows=[];n=len(test);indices=np.arange(n)
    for task in ('battery','data'):
        target=test[TASK_TARGET_MAP[task]].to_numpy();pred=np.asarray(predicted[task]);bundle=art['risk'][task]
        for bias in (.9,1.1,1.2,1.5):
            standard=personal=0;trials=min(80,max(20,n//2))
            for _ in range(trials):
                perm=rng.permutation(indices);k=min(14,max(5,n//3));cal=perm[:k];hold=perm[k:k+1]
                ratios=target[cal]*bias/np.maximum(pred[cal],1e-9);weight=k/(k+SHRINKAGE_K);factor=float(np.clip(1+weight*(np.median(ratios)-1),*FACTOR_RANGE));j=int(hold[0])
                lo,hi=predict_interval(bundle,float(pred[j]),.9);standard+=lo<=target[j]*bias<=hi
                clo,chi=predict_interval(bundle,float(pred[j])*factor,.9);personal+=clo<=target[j]*bias<=chi
            interval_rows.append({'task':task,'true_bias':bias,'users':trials,'standard_90_coverage':standard/trials,'personalised_90_coverage':personal/trials,'difference':(personal-standard)/trials,'seed':SEED})
    pd.DataFrame(interval_rows).to_csv(out/'ext_interval_honesty.csv',index=False,float_format='%.10f')
    print('Extension evaluation (seeded; held-out split):')
    print(f'Calibration recovery rows: {len(recovery)}; CSV=reports/metrics/ext_calibration_recovery.csv')
    print('Trust error label ordering Low > High:', 'PASS' if holds else 'NOT SUPPORTED; labels describe range and support only, not expected error ordering')
    print(valid_df.to_string(index=False))
    print(pd.read_csv(out/'ext_sensitivity_sanity.csv').to_string(index=False))
    print(pd.DataFrame(interval_rows).to_string(index=False))

if __name__=='__main__':main()
