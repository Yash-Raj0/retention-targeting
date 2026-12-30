import pandas as pd
from src.features import CUTOFFS, HORIZON, features

def row(cust, inv, date, rev, cancel=False):
    return dict(cust=cust, Invoice=inv, InvoiceDate=pd.Timestamp(date), revenue=rev,
                cancel=cancel, Country="United Kingdom")

def test_future_rows_cannot_change_features():
    cut = pd.Timestamp("2011-03-15")
    past = pd.DataFrame([row(1, "1", "2011-02-01", 100), row(2, "2", "2011-01-01", 50)])
    future = pd.DataFrame([row(1, "C3", "2011-03-20", -100, True), row(1, "4", "2011-03-15", 999),
                           row(3, "5", "2011-04-01", 10)])
    pd.testing.assert_frame_equal(features(past, cut), features(pd.concat([past, future]), cut),
                                  check_dtype=False)

def test_label_windows_do_not_overlap():
    assert all(a + HORIZON <= b for a, b in zip(CUTOFFS, CUTOFFS[1:]))
