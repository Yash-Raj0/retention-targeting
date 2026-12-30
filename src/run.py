import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from src.clean import load, clean, customer_table
from src.features import CUTOFFS, COLS, labelled
from src.policy import evaluate

df, report = clean(load(sys.argv[1]))
pd.DataFrame(report).to_csv("reports/data_quality.csv", index=False)
customer_table(df).to_csv("reports/customers.csv", index=False)
sets = [labelled(df, c) for c in CUTOFFS]
metrics, policies = [], []
for i in range(1, len(CUTOFFS)):
    train, test = pd.concat(sets[:i]), sets[i]
    for name, cols in [("baseline: recency", ["recency"]), ("logistic regression", COLS)]:
        m = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        p = m.fit(train[cols], train.churn).predict_proba(test[cols])[:, 1]
        metrics.append({"test_cutoff": str(CUTOFFS[i].date()), "model": name, "customers": len(test),
            "churn_rate": test.churn.mean(), "pr_auc": average_precision_score(test.churn, p),
            "roc_auc": roc_auc_score(test.churn, p), "brier": brier_score_loss(test.churn, p)})
    test = test.assign(p=p)  # logistic regression
    res, _ = evaluate(test, budget=int(len(test) * 0.10) * 15)
    policies.append(res.assign(test_cutoff=str(CUTOFFS[i].date())))
    for label, g in [("one order", test[test.frequency == 1]), ("repeat", test[test.frequency > 1])]:
        print(CUTOFFS[i].date(), label, len(g), "churn", round(g.churn.mean(), 3))
pd.DataFrame(metrics).round(4).to_csv("reports/metrics.csv", index=False)
pd.concat(policies).to_csv("reports/policies.csv", index=False)
test[["recency", "frequency", "spend_90", "p", "churn"]].to_csv("app/data/test_predictions.csv")
x, y = calibration_curve(test.churn, test.p, n_bins=10, strategy="quantile")[::-1]
plt.plot([0, 1], [0, 1], "--"); plt.plot(x, y, "o-")
plt.xlabel("predicted churn"); plt.ylabel("observed churn"); plt.title("Reliability, final test window")
plt.savefig("reports/reliability.png", dpi=150)
for f in ("data_quality", "metrics", "policies"):
    print(pd.read_csv(f"reports/{f}.csv").to_string(index=False))
