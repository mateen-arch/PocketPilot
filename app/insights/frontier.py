"""Pareto frontier for engine-evaluated plan alternatives."""
from __future__ import annotations
import pandas as pd

FLATTENING_GAIN_PER_COST = 0.001

def pareto_frontier(frame: pd.DataFrame, cost_col: str = "action_cost", prob_col: str = "p_make_it") -> pd.DataFrame:
    if frame.empty: return frame.copy()
    if cost_col not in frame or prob_col not in frame: raise ValueError("Frontier requires action_cost and p_make_it columns.")
    f=frame.copy().sort_values([cost_col,prob_col],ascending=[True,False],kind="stable")
    keep=[]; best=float("-inf")
    for i,row in f.iterrows():
        p=float(row[prob_col])
        if p > best:
            keep.append(i);best=p
    return f.loc[keep].reset_index(drop=True)

def best_under_cost(frame: pd.DataFrame, max_cost: float) -> pd.Series | None:
    candidates=frame[frame["action_cost"]<=float(max_cost)]
    if candidates.empty:return None
    return candidates.sort_values(["p_make_it","action_cost"],ascending=[False,True]).iloc[0]

def frontier_is_flattening(front: pd.DataFrame) -> bool:
    """True when the last cost step buys less than 0.1 percentage point per cost unit."""
    if len(front)<2:return False
    last=front.iloc[-1];prior=front.iloc[-2];delta=float(last.action_cost-prior.action_cost)
    return delta>0 and float(last.p_make_it-prior.p_make_it)/delta < FLATTENING_GAIN_PER_COST
