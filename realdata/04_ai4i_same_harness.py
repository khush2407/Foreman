"""
04_ai4i_same_harness.py - re-run the AI4I case study with exactly the same
harness used on the real datasets, so the four sets of results are comparable.

Also answers two questions a reviewer will ask about the original study:
  * How big is the leakage effect? (with vs without the failure-type columns)
  * Does choosing the threshold on the same data that scores it flatter the
    saving? (threshold from all OOF scores vs threshold nested in training)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import (ROOT, RES, SEED, make_models, clone_model, scores, best_threshold,
                    at_threshold, bootstrap_ci, total_cost, write_json)

C_FN, C_TP, C_FP = 12_000, 1_500, 400          # same as pdm/08_business_impact.py
df = pd.read_csv(ROOT.parent / "pdm" / "data" / "ai4i2020.csv")
df.columns = [c.split(" [")[0].replace(" ", "_") for c in df.columns]
y = df["Machine_failure"].values
leak_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
X = pd.DataFrame({"air": df.Air_temperature, "proc": df.Process_temperature,
                  "rpm": df.Rotational_speed, "torque": df.Torque, "wear": df.Tool_wear})
X["temp_diff"] = X.proc - X.air
X["power_w"] = X.torque * X.rpm * 2 * np.pi / 60
X["strain"] = X.wear * X.torque
for t in "LMH":
    X[f"type_{t}"] = (df.Type == t).astype(int)
X_leak = pd.concat([X, df[leak_cols]], axis=1)

skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
for name, XX in [("no leakage columns", X), ("with failure-type columns (leaky)", X_leak)]:
    for k, m in make_models(y.mean()).items():
        oof = np.zeros(len(y)); nested_cost = 0; nested_tp = nested_fn = 0
        for a, b in skf.split(XX, y):
            inner = np.zeros(len(a))
            for a2, b2 in StratifiedKFold(4, shuffle=True, random_state=SEED).split(XX.iloc[a], y[a]):
                inner[b2] = clone_model(m).fit(XX.iloc[a[a2]], y[a[a2]]).predict_proba(XX.iloc[a[b2]])[:, 1]
            t_in, _ = best_threshold(y[a], inner, C_FN, C_FP, C_TP)
            p = clone_model(m).fit(XX.iloc[a], y[a]).predict_proba(XX.iloc[b])[:, 1]
            oof[b] = p
            d = at_threshold(y[b], p, t_in, C_FN, C_FP, C_TP)
            nested_cost += d["cost"]; nested_tp += d["tp"]; nested_fn += d["fn"]
        t_all, _ = best_threshold(y, oof, C_FN, C_FP, C_TP)
        dall = at_threshold(y, oof, t_all, C_FN, C_FP, C_TP)
        d05 = at_threshold(y, oof, .5, C_FN, C_FP, C_TP)
        rows.append(dict(features=name, model=k, pr_auc=scores(y, oof)["pr_auc"],
                         roc_auc=scores(y, oof)["roc_auc"], cost_050=d05["cost"],
                         t_in_sample=t_all, cost_in_sample=dall["cost"],
                         recall_in_sample=dall["recall"], cost_nested=nested_cost,
                         recall_nested=nested_tp / (nested_tp + nested_fn),
                         run_to_failure=int(y.sum()) * C_FN))
        print(rows[-1])
res = pd.DataFrame(rows)
res["saving_nested_vs_rtf_pct"] = 100 * (1 - res.cost_nested / res.run_to_failure)
res["saving_nested_vs_050_pct"] = 100 * (1 - res.cost_nested / res.cost_050)
res.to_csv(RES / "ai4i_same_harness.csv", index=False)
print(res.round(3).to_string())
write_json(res.to_dict("records"), "ai4i_same_harness.json")
