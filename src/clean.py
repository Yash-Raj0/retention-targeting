import json, pandas as pd

def load(path):
    a, b = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str}).values()
    df = pd.concat([a.assign(sheet=1), b.assign(sheet=2)], ignore_index=True)
    df["revenue"] = df.Quantity * df.Price
    return df

def clean(df):
    report = [{"step": "raw", "rows": len(df), "revenue": round(df.revenue.sum(), 2)}]
    def drop(df, mask, reason):
        report.append({"step": "removed: " + reason, "rows": int(mask.sum()),
                       "revenue": round(df.loc[mask, "revenue"].sum(), 2)})
        return df[~mask]
    start2 = df.loc[df.sheet == 2, "InvoiceDate"].min()
    df = drop(df, (df.sheet == 1) & (df.InvoiceDate >= start2), "sheet overlap")
    df = drop(df, df["Customer ID"].isna(), "missing Customer ID")
    df = drop(df, ~df.StockCode.str.match(r"^\d{5}"), "non-product code (postage, fees, manual)")
    df = drop(df, df.Price <= 0, "zero or negative price")
    df = df.assign(cust=df["Customer ID"].astype(int),
                   cancel=df.Invoice.str.startswith("C") | (df.Quantity < 0))
    report.append({"step": "kept", "rows": len(df), "revenue": round(df.revenue.sum(), 2)})
    for name, m in [("of which sales", ~df.cancel), ("of which cancellations", df.cancel)]:
        report.append({"step": name, "rows": int(m.sum()), "revenue": round(df.loc[m, "revenue"].sum(), 2)})
    raw, removed, kept = report[0], report[1:5], report[5]
    assert raw["rows"] == kept["rows"] + sum(r["rows"] for r in removed)
    assert abs(raw["revenue"] - kept["revenue"] - sum(r["revenue"] for r in removed)) < 1
    return df, report

def customer_table(df):
    s = df[~df.cancel]
    t = df.groupby("cust").agg(net_revenue=("revenue", "sum"))
    t = t.join(s.groupby("cust").agg(first_order=("InvoiceDate", "min"), last_order=("InvoiceDate", "max"),
        orders=("Invoice", "nunique"), countries=("Country", "nunique"),
        main_country=("Country", lambda x: x.mode().iat[0])))
    t["orders"] = t.orders.fillna(0).astype(int)
    t["wholesale"] = t.net_revenue > t.net_revenue.quantile(0.99)
    return t.round({"net_revenue": 2}).reset_index()
