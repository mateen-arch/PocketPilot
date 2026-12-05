from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib,json
import streamlit as st
from pocketpilot.inference import predictor

@st.cache_resource
def get_artifacts(): return predictor.load_artifacts()
@dataclass(frozen=True)
class ResultRecord:
    inputs_snapshot:dict
    input_hash:str
    created_at:str
    engine_result:dict
    view_model:dict
def hash_inputs(value): return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()
def make_record(inputs,result,view=None): return ResultRecord(inputs,hash_inputs(inputs),datetime.now(timezone.utc).isoformat(),result,view or {})
def is_stale(record,current_inputs): return record.input_hash != hash_inputs(current_inputs)
