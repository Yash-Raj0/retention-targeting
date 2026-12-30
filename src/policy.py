import numpy as np, pandas as pd

def evaluate(d, budget, cost=15.0, margin=0.30, save=0.25, fx=1.27):
    spend = d.spend_90 * fx
    ev = d.p * save * margin * spend - cost
    n = int(budget // cost)
    picks = {"A. Heuristic (recency)": d.recency.sort_values(ascending=False, kind="stable").index[:n],
             "B. Churn-only": d.p.sort_values(ascending=False, kind="stable").index[:n],
             "C. Expected value": ev[ev > 0].sort_values(ascending=False, kind="stable").index[:n]}
    rows = []
    for name, idx in picks.items():
        profit = (d.churn[idx] * save * margin * spend[idx] - cost).sum()
        rows.append({"policy": name, "targeted": len(idx), "spent": len(idx) * cost,
                     "net_profit": round(float(profit), 2),
                     "roi": round(float(profit / (len(idx) * cost)), 3) if len(idx) else 0.0})
    return pd.DataFrame(rows), ev
