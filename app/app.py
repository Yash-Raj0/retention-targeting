import sys
from pathlib import Path
import pandas as pd, streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policy import evaluate

st.set_page_config(page_title="Retention targeting", layout="wide")
d = pd.read_csv(ROOT / "app/data/test_predictions.csv", index_col="cust")
st.title("Who is worth saving?")
st.caption("Test window: 11 Sep to 9 Dec 2011. Money in USD, converted at 1 GBP = 1.27 USD.")
s = st.sidebar
budget = s.slider("Budget ($)", 0, len(d) * 15, int(len(d) * .1) * 15, 15)
cost = s.slider("Offer cost ($)", 1, 100, 15)
margin = s.slider("Gross margin (%)", 5, 80, 30) / 100
save = s.slider("Save rate (%)", 5, 80, 25) / 100
res, ev = evaluate(d, budget, cost, margin, save)
st.dataframe(res, hide_index=True)
st.bar_chart(res.set_index("policy").net_profit)
cid = st.selectbox("Look up a test customer", d.index)
r = d.loc[cid]
target = ev[cid] > 0 and cid in ev[ev > 0].sort_values(ascending=False, kind="stable").index[:int(budget // cost)]
a, b, c = st.columns(3)
a.metric("Chance of leaving", f"{r.p:.0%}")
b.metric("Expected net value", f"${ev[cid]:,.2f}")
c.metric("Policy C decision", "Target" if target else "Skip")
