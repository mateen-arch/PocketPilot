import numpy as np
import pandas as pd
import pytest

from app.state import get_artifacts
from app.insights.monthly import monthly_projection
from app.insights.briefing import forecast_briefing
from app.insights.frontier import pareto_frontier,best_under_cost
from app.insights.simulator import simulate
from app.insights.sensitivity import sensitivity
from app.insights.calibration import personal_fit,MIN_DAYS
from app.insights.export_pdf import flight_pdf,flight_json
from app.state import make_record
from app.insights.trace_view import trace_forecast
from app.insights.trust import trust_report
from app.insights.scenarios_store import validate_scenarios,add_scenario
from app.insights.personalized_view import calibrated_view
from pocketpilot.inference.predictor import will_i_make_it,forecast
from pocketpilot.inference.validation import parse_history_csv


@pytest.fixture(scope='module')
def artifacts(): return get_artifacts()

@pytest.fixture
def case():
    return ({'device_model':'Google Pixel 5','app_usage_min':240,'apps_installed':45,'screen_on_hours':5.,'screen_known':True},
       {'battery_mah':1800.,'data_mb':1000.,'screen_hours':6.},
       {'battery_capacity_mah':4000,'current_battery_pct':75,'current_hour':16.,'need_until_hour':22.,'min_battery_pct':15})


def test_monthly_boundaries():
    assert monthly_projection(0,30,300)['daily_allowance_mb']==0
    assert monthly_projection(1000,1,500)['coverage_days']==2
    assert monthly_projection(1000,366,0)['runout_day_offset'] is None
    with pytest.raises(ValueError): monthly_projection(10,0,1)


def test_frontier_ties_and_cost():
    f=pd.DataFrame({'action_cost':[0,1,1,2,3],'p_make_it':[.2,.4,.35,.4,.8]})
    out=pareto_frontier(f)
    assert list(out.action_cost)==[0,1,3]
    assert best_under_cost(f,1)['p_make_it']==.4
    assert pareto_frontier(pd.DataFrame()).empty


def test_simulator_baseline_matches_engine_and_levers(artifacts,case):
    x,b,s=case;direct=will_i_make_it(artifacts,x,s,b)
    got=simulate(artifacts,x,b,s)
    assert got['forecast']['predictions']==direct['forecast']['predictions']
    assert got['survival']['p_make_it']==direct['survival']['p_make_it']
    changed=simulate(artifacts,x,b,s,wifi_share=.2,power_saving=True)
    assert changed['forecast']['predictions']['data_mb']==pytest.approx(got['forecast']['predictions']['data_mb']*.8)
    assert changed['forecast']['predictions']['battery_mah']==pytest.approx(got['forecast']['predictions']['battery_mah']*.85)


def test_sensitivity_matches_direct_engine(artifacts,case):
    x,b,s=case;frame=sensitivity(artifacts,x,b,s,True,20)
    row=frame[(frame.input=='App minutes')&(frame.change=='+20%')].iloc[0]
    changed=dict(x,app_usage_min=288);direct=will_i_make_it(artifacts,changed,s,b)
    baseline=will_i_make_it(artifacts,x,s,b)
    assert row.battery_delta==pytest.approx(direct['forecast']['predictions']['battery_mah']-baseline['forecast']['predictions']['battery_mah'])


def test_sensitivity_estimated_screen_skip_and_clamps(artifacts,case):
    x,b,s=case;x={**x,'app_usage_min':31,'screen_known':False}
    frame=sensitivity(artifacts,x,b,s,False,30)
    assert ((frame.input=='Screen-on hours')&(frame.change=='Skipped')).any()
    assert frame.clamped.any()
    devices=frame[frame.input.str.startswith('Device:')]
    assert len(devices)==5


def test_calibration_seeded_backtest_and_small_n(artifacts):
    history=parse_history_csv((__import__('pathlib').Path(__file__).parents[1]/'docs'/'sample_history_biased.csv').read_bytes())
    budgets={'battery_mah':1800,'data_mb':1000,'screen_hours':6}
    one=personal_fit(artifacts,history,'Google Pixel 5',45,budgets,seed=42)
    two=personal_fit(artifacts,history,'Google Pixel 5',45,budgets,seed=42)
    for key in ('battery','data'):
        assert one['factors'][key]['factor']==pytest.approx(two['factors'][key]['factor'],abs=1e-12)
        assert one['factors'][key]['interval_90']==pytest.approx(two['factors'][key]['interval_90'],abs=1e-12)
    # Robust ratio is shrunk toward 1 by n/(n+K), so 15% generated bias is moderated.
    assert one['factors']['battery']['factor']==pytest.approx(1.117,abs=.02)
    assert one['factors']['data']['factor']==pytest.approx(1.117,abs=.02)
    assert len(one['history'])==21
    assert len(one['unusual_days'])>=1
    assert one['budget_counts']['battery']==int((history.battery_mah>1800).sum())
    short=personal_fit(artifacts,history.iloc[:MIN_DAYS-1],'Google Pixel 5',45,budgets)
    assert short['factors']['battery']['factor'] is None


def test_briefing_uses_supplied_engine_numbers():
    text=forecast_briefing({'predictions':{'battery_mah':1200,'data_mb':500,'screen_hours':4},'risk':{'battery':{'p_overrun':.7}}},{'hours_until_threshold':5,'p_make_it':.6})
    assert '1200 mAh' in text and '5.0 hours' in text and '70%' in text


def test_pdf_and_json_export_one_page(artifacts,case):
    x,b,s=case;result=will_i_make_it(artifacts,x,s,b);record=make_record({**x,**s,**b},result)
    content=flight_pdf(record,'Medium')
    assert content.startswith(b'%PDF')
    import re
    assert len(re.findall(rb'/Type\s*/Page\b',content))==1
    data=__import__('json').loads(flight_json(record,artifacts['metadata']))
    assert data['inputs']['device_model']==x['device_model']
    assert validate_scenarios(flight_json(record,artifacts['metadata']))[0]['inputs']['device_model']==x['device_model']


def test_trace_and_trust_use_real_forecast(artifacts,case):
    x,b,s=case;f=forecast(artifacts,x,b)
    trace=trace_forecast(artifacts,x,f)
    final=trace['stages']['battery'][-1]['output_row'][0]['prediction']
    assert final==pytest.approx(f['predictions']['battery_mah'],abs=1e-3)
    assert trace['excluded']==['realised battery_mah','realised data_mb','behavior_class']
    report=trust_report(artifacts,x,f)
    assert report['label'] in ('High','Medium','Low')
    assert any(row['name']=='Held-out interval coverage' for row in report['checks'])
    outside=trust_report(artifacts,{**x,'app_usage_min':2000},f)
    assert outside['label']=='Low' and outside['out_of_range']==['App minutes']


def test_scenario_json_strict_and_limited():
    import json
    item={'name':'<script>alert(1)</script>','inputs':{'device_model':'Google Pixel 5','app_usage_min':240,'screen_on_hours':5,'apps_installed':45},'app_cut_min':0,'screen_cut_hours':0,'wifi_share':0,'power_saving':False}
    parsed=validate_scenarios(json.dumps([item]))
    assert parsed[0]['name']==item['name']
    with pytest.raises(ValueError):validate_scenarios(json.dumps([{**item,'unexpected':'x'}]))
    with pytest.raises(ValueError):validate_scenarios(json.dumps([item]*4))
    assert len(add_scenario([],parsed[0]))==1


def test_personalized_view_is_separate_postprocessing(artifacts,case):
    x,b,s=case;f=forecast(artifacts,x,b)
    out=calibrated_view(artifacts,f,{'battery':1.1,'data':.9},b,s)
    assert f['predictions']['battery_mah']!=out['forecast']['predictions']['battery_mah']
    assert out['forecast']['predictions']['battery_mah']==pytest.approx(f['predictions']['battery_mah']*1.1)
    assert out['forecast']['predictions']['data_mb']==pytest.approx(f['predictions']['data_mb']*.9)
    assert 'trained models are unchanged' in out['label']
