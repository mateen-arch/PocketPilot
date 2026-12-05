from app.viewmodels import risk_view,plan_sentences

def test_risk_view_levels_and_unknown():
 assert risk_view({'level':'Safe'})['color']=='safe'
 assert risk_view({'level':'Watch'})['color']=='watch'
 assert risk_view({'level':'Likely exceed'})['icon']=='↑'
 assert risk_view({'level':'unknown'})['color']=='watch'
def test_plan_sentences_levers_and_empty():
 assert plan_sentences(None)==[]
 s=plan_sentences({'app_cut_min':45,'screen_cut_hours':1,'wifi_share':.4,'power_saving':True})
 assert len(s)==4 and all('assumption' in x.lower() for x in s[2:])
 assert '40%' in s[2]
