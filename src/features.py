import numpy as np, pandas as pd

HORIZON = pd.Timedelta(days=90)
CUTOFFS = [pd.Timestamp(d) for d in ("2010-12-15", "2011-03-15", "2011-06-13", "2011-09-11")]
COLS = ["recency", "tenure", "frequency", "monetary", "spend_90", "orders_90",
        "cancels", "avg_order", "n_countries", "is_uk"]

def features(df, cutoff):
    """One row per active customer, using only rows dated before the cutoff."""
    past = df[df.InvoiceDate < cutoff]
    s, c = past[~past.cancel], past[past.cancel]
    f = s.groupby("cust").agg(first=("InvoiceDate", "min"), last=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"), gross=("revenue", "sum"),
        n_countries=("Country", "nunique"), country=("Country", "last"))
    f["recency"] = (cutoff - f["last"]).dt.days
    f["tenure"] = (cutoff - f["first"]).dt.days
    f["monetary"] = (f.gross + c.groupby("cust").revenue.sum().reindex(f.index, fill_value=0)).clip(lower=0)
    recent = past[past.InvoiceDate >= cutoff - HORIZON]
    f["spend_90"] = recent.groupby("cust").revenue.sum().reindex(f.index, fill_value=0).clip(lower=0)
    f["orders_90"] = recent[~recent.cancel].groupby("cust").Invoice.nunique().reindex(f.index, fill_value=0)
    f["cancels"] = c.groupby("cust").Invoice.nunique().reindex(f.index, fill_value=0)
    f["avg_order"] = f.gross / f.frequency
    f["is_uk"] = (f.country == "United Kingdom").astype(int)
    return f[f.recency <= 365][COLS]

def labelled(df, cutoff):
    assert cutoff + HORIZON <= df.InvoiceDate.max() + pd.Timedelta(days=1), "incomplete label window"
    f = features(df, cutoff)
    fut = df[(df.InvoiceDate >= cutoff) & (df.InvoiceDate < cutoff + HORIZON) & ~df.cancel]
    return f.assign(churn=(~f.index.isin(fut.cust)).astype(int))
