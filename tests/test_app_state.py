from app.state import hash_inputs,is_stale,make_record

def test_result_record_hash_order_independent_and_stale():
 rec=make_record({'x':1,'nested':{'a':2,'b':3}},{'value':4})
 assert not is_stale(rec,{'nested':{'b':3,'a':2},'x':1})
 assert is_stale(rec,{'x':2})
 assert hash_inputs({'a':1,'b':2})==hash_inputs({'b':2,'a':1})
