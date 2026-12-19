"""
01_scania.py - Scania APS failures (real trucks, real cost structure).

Why this dataset: it ships with the operator's own cost model
(missed failure = 500, unnecessary check = 10), so it is a direct test of the
cost-optimal threshold idea from the AI4I study, on real fleet data, against
a fixed public test set that other papers report on.

Steps
  1. Clean: parse 'na', drop constant columns, add a missing-count feature,
     save a compact parquet to data/clean/.
  2. 5-fold stratified CV on the official training set -> out-of-fold scores
     for three model families.
  3. Pick the threshold on the training OOF scores only.
  4. Refit on all training data, score the official test set once, report
     cost at 0.50 vs at the cost-optimal threshold, with bootstrap CIs.
  5. Cost-ratio sensitivity, calibration and SHAP.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import (RAW, CLEAN, RES, SEED, style, save, make_models, clone_model,
                    scores, best_threshold, at_threshold, total_cost, bootstrap_ci,
                    ece, plot_pr, plot_cost, shap_plots, write_json, GRID_T,
                    TEAL, AMBER, BLUE, FAIL_RED, INK_MUTED)
import matplotlib.pyplot as plt

C_FP, C_FN = 10, 500
style()
print("=" * 70); print("SCANIA APS - real fleet data, official cost model"); print("=" * 70)

# ── 1. clean ──────────────────────────────────────────────────────────────
def load(name):
    f = next((RAW / "scania").rglob(name))
    with open(f) as fh:                      # skip licence text above the header
        skip = next(i for i, line in enumerate(fh) if line.startswith("class,"))
    df = pd.read_csv(f, skiprows=skip, na_values="na")
    df["y"] = (df.pop("class") == "pos").astype(int)
    return df

if (RAW / "scania").exists():
    tr, te = load("aps_failure_training_set.csv"), load("aps_failure_test_set.csv")
    feats = [c for c in tr.columns if c != "y"]
    const = [c for c in feats if tr[c].nunique(dropna=True) <= 1]
    feats = [c for c in feats if c not in const]
    for d in (tr, te):
        d["n_missing"] = d[feats].isna().sum(1)
    feats.append("n_missing")
    tr[feats + ["y"]].astype("float32").to_parquet(CLEAN / "scania_train.parquet")
    te[feats + ["y"]].astype("float32").to_parquet(CLEAN / "scania_test.parquet")
else:                                   # no raw files: use the committed clean tables
    tr, te = pd.read_parquet(CLEAN / "scania_train.parquet"), pd.read_parquet(CLEAN / "scania_test.parquet")
    tr["y"], te["y"] = tr.y.astype(int), te.y.astype(int)
    feats = [c for c in tr.columns if c != "y"]
    const = ["cd_000"]
miss = tr[feats[:-1]].isna().mean()

clean_info = dict(train_rows=len(tr), test_rows=len(te), train_pos=int(tr.y.sum()),
                  test_pos=int(te.y.sum()), raw_features=len(feats) - 1 + len(const),
                  constant_dropped=const, features_used=len(feats),
                  cols_over_50pct_missing=int((miss > .5).sum()),
                  overall_missing_pct=float(tr[feats[:-1]].isna().mean().mean() * 100))
print(clean_info)

# Missingness itself is informative here: check it before using it
mr = tr.groupby("y")["n_missing"].mean()
print(f"mean missing values per row: neg {mr[0]:.1f}  pos {mr[1]:.1f}")

X, y = tr[feats], tr.y.values
Xt, yt = te[feats], te.y.values

# ── 2. CV on training set ─────────────────────────────────────────────────
models = make_models(y.mean())
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = {k: np.zeros(len(y)) for k in models}
for k, m in models.items():
    for f, (a, b) in enumerate(skf.split(X, y)):
        mm = clone_model(m).fit(X.iloc[a], y[a])
        oof[k][b] = mm.predict_proba(X.iloc[b])[:, 1]
    print(f"  CV {k:13s} PR-AUC {scores(y, oof[k])['pr_auc']:.3f}")

# ── 3 + 4. threshold from train OOF, one shot on test ─────────────────────
rows, test_p, fitted = [], {}, {}
for k, m in models.items():
    t_best, _ = best_threshold(y, oof[k], C_FN, C_FP)
    mm = clone_model(m).fit(X, y); fitted[k] = mm
    p = mm.predict_proba(Xt)[:, 1]; test_p[k] = p
    s = scores(yt, p)
    d05 = at_threshold(yt, p, 0.5, C_FN, C_FP)
    dop = at_threshold(yt, p, t_best, C_FN, C_FP)
    t_oracle, _ = best_threshold(yt, p, C_FN, C_FP)
    rows.append(dict(model=k, cv_pr_auc=scores(y, oof[k])["pr_auc"],
                     test_pr_auc=s["pr_auc"], test_roc_auc=s["roc_auc"], brier=s["brier"],
                     ece=ece(yt, p), t_chosen_on_train=t_best,
                     cost_at_050=d05["cost"], recall_050=d05["recall"], fp_050=d05["fp"],
                     cost_at_opt=dop["cost"], recall_opt=dop["recall"], fp_opt=dop["fp"],
                     fn_opt=dop["fn"], precision_opt=dop["precision"],
                     oracle_t=t_oracle,
                     oracle_cost=total_cost(yt, p, t_oracle, C_FN, C_FP)))
res = pd.DataFrame(rows)
res["saving_vs_050_pct"] = 100 * (1 - res.cost_at_opt / res.cost_at_050)
res["no_model_cost"] = int(yt.sum()) * C_FN          # never check = all failures missed
res["check_all_cost"] = len(yt) * C_FP               # check every truck
res.to_csv(RES / "scania_models.csv", index=False)
print(res.round(3).T)

best = res.sort_values("cost_at_opt").iloc[0]["model"]
pb, tb = test_p[best], float(res.set_index("model").loc[best, "t_chosen_on_train"])
ci_opt = bootstrap_ci(lambda i: total_cost(yt[i], pb[i], tb, C_FN, C_FP), len(yt))
ci_05 = bootstrap_ci(lambda i: total_cost(yt[i], pb[i], .5, C_FN, C_FP), len(yt))
ci_sav = bootstrap_ci(lambda i: 1 - total_cost(yt[i], pb[i], tb, C_FN, C_FP) /
                      max(total_cost(yt[i], pb[i], .5, C_FN, C_FP), 1), len(yt))
ci_ap = bootstrap_ci(lambda i: scores(yt[i], pb[i])["pr_auc"], len(yt))
print(f"best={best}  cost@opt CI {ci_opt}  cost@0.5 CI {ci_05}  saving CI {ci_sav}")

# ── 5a. cost-ratio sensitivity (threshold always chosen on train OOF) ─────
sens = []
for ratio in [5, 10, 20, 50, 100, 200]:
    cfn = C_FP * ratio
    t, _ = best_threshold(y, oof[best], cfn, C_FP)
    c_opt = total_cost(yt, pb, t, cfn, C_FP); c05 = total_cost(yt, pb, .5, cfn, C_FP)
    sens.append(dict(fn_fp_ratio=ratio, threshold=t, cost_opt=c_opt, cost_050=c05,
                     saving_pct=100 * (1 - c_opt / c05),
                     recall=at_threshold(yt, pb, t, cfn, C_FP)["recall"]))
sens = pd.DataFrame(sens); sens.to_csv(RES / "scania_cost_sensitivity.csv", index=False)
print(sens.round(3))

# ── figures ───────────────────────────────────────────────────────────────
plot_pr({k: (yt, test_p[k]) for k in models}, "Scania APS - official test set",
        "scania_pr_curves", yt.mean())
costs = np.array([total_cost(yt, pb, t, C_FN, C_FP) for t in GRID_T])
plot_cost(GRID_T, costs, tb, int(yt.sum()) * C_FN,
          f"Scania test cost vs threshold ({best})", "scania_cost_curve", unit="cost units")

fig, ax = plt.subplots(figsize=(5.6, 4.0))
from sklearn.calibration import calibration_curve
for k, c in zip(models, [BLUE, AMBER, TEAL]):
    fy, fx = calibration_curve(yt, test_p[k], n_bins=10, strategy="quantile")
    ax.plot(fx, fy, marker="o", color=c, label=k)
ax.plot([0, 1], [0, 1], ls="--", color=INK_MUTED, lw=1)
ax.set_xscale("symlog", linthresh=0.01); ax.set_yscale("symlog", linthresh=0.01)
ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed failure rate")
ax.set_title("Scania - calibration (test set)"); ax.legend()
save(fig, "scania_calibration")

imp = shap_plots(fitted["XGBoost"], Xt, feats, "scania_shap", "Scania APS - SHAP (XGBoost)")
imp.to_csv(RES / "scania_shap_importance.csv", header=["mean_abs_shap"])
top10_share = float(imp.head(10).sum() / imp.sum())

# ── robustness: does the result depend on the random seed? ───────────────
from xgboost import XGBClassifier
seed_rows = []
for sd in range(5):
    m = clone_model(models["XGBoost"]).set_params(random_state=sd)
    o = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y):
        o[b] = clone_model(m).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    t, _ = best_threshold(y, o, C_FN, C_FP)
    p = clone_model(m).fit(X, y).predict_proba(Xt)[:, 1]
    seed_rows.append(dict(seed=sd, threshold=t, test_pr_auc=scores(yt, p)["pr_auc"],
                          cost_opt=total_cost(yt, p, t, C_FN, C_FP),
                          cost_050=total_cost(yt, p, .5, C_FN, C_FP)))
seeds = pd.DataFrame(seed_rows); seeds["saving_pct"] = 100 * (1 - seeds.cost_opt / seeds.cost_050)
seeds.to_csv(RES / "scania_seed_stability.csv", index=False)
print(seeds.round(3).to_string())

# ── data for the app's interactive threshold explorer ─────────────────────
APP = RES.parent / "app"; APP.mkdir(exist_ok=True)
pd.DataFrame({"y": yt, "p_xgb": test_p["XGBoost"].round(5), "p_rf": test_p["RandomForest"].round(5),
              "p_lr": test_p["LogReg"].round(5)}).to_csv(APP / "scania_test_scores.csv.gz", index=False)

write_json(dict(clean=clean_info, missing_per_row={"neg": mr[0], "pos": mr[1]},
                best_model=best, threshold=tb, cost_opt_ci=ci_opt, cost_050_ci=ci_05,
                saving_ci=ci_sav, pr_auc_ci=ci_ap, shap_top10_share=top10_share,
                seed_stability=dict(saving_min=seeds.saving_pct.min(), saving_max=seeds.saving_pct.max(),
                                    cost_min=seeds.cost_opt.min(), cost_max=seeds.cost_opt.max()),
                results=res.to_dict("records")), "scania_summary.json")
