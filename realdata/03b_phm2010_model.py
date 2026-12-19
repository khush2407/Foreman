"""
03b_phm2010_model.py - tool wear on a real CNC milling machine (PHM 2010).

Why this dataset: it is the closest real match to the AI4I tool-wear case.
Three cutters (c1, c4, c6) were run to end of life; flank wear was measured
after every one of their 315 cuts.

Questions answered
  1. How well do force/vibration/AE features track wear on an UNSEEN cutter?
     (leave-one-cutter-out) - and how much does a random row split
     overstate it? This is the leakage lesson from AI4I on real data.
  2. "Replace now?" as a classification with a cost-optimal threshold picked
     only on the training cutters (nested).
  3. Condition-based vs fixed-interval tool changes: how much tool life is
     used, and how many cuts are made with a worn tool.
  4. Which sensors matter (SHAP by sensor group).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from scipy.optimize import curve_fit
from common import (CLEAN, RES, SEED, style, save, make_models, clone_model, scores,
                    best_threshold, at_threshold, write_json, shap_plots,
                    BLUE, AMBER, TEAL, PURPLE, FAIL_RED, INK_MUTED)
import matplotlib.pyplot as plt

style()
VB_LIMIT = 150          # um; replace when max flank wear reaches this (sensitivity below)
C_FP, C_FN = 1, 10      # early change (lost tool life) vs cutting with a worn tool
print("=" * 70); print("PHM 2010 - real CNC milling tool wear (c1, c4, c6)"); print("=" * 70)

F = pd.read_csv(CLEAN / "phm2010_features.csv.gz")
F["vb"] = F[["flute_1", "flute_2", "flute_3"]].max(1)
F = F.dropna(subset=["vb"]).sort_values(["cutter", "cut"]).reset_index(drop=True)
drop = ["cutter", "cut", "flute_1", "flute_2", "flute_3", "vb", "n_samples"]
feats = [c for c in F.columns if c not in drop]
X, vb, grp = F[feats], F["vb"].values, F["cutter"].values
info = dict(cuts=len(F), per_cutter=F.groupby("cutter").size().to_dict(),
            vb_range=F.groupby("cutter")["vb"].agg(["min", "max"]).round(1).to_dict("index"),
            features=len(feats), samples_per_cut_median=float(F["n_samples"].median()))
print(info)

# ── 1. wear regression: leave-one-cutter-out vs random split ──────────────
regs = {"Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "RandomForest": RandomForestRegressor(400, min_samples_leaf=2, n_jobs=2, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8,
                                colsample_bytree=0.7, n_jobs=2, random_state=SEED)}
from sklearn.base import clone
reg_rows, loco_pred = [], {}
for k, m in regs.items():
    pl = np.zeros(len(vb)); pr = np.zeros(len(vb))
    for c in (1, 4, 6):
        te = grp == c
        pl[te] = clone(m).fit(X[~te], vb[~te]).predict(X[te])
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        pr[b] = clone(m).fit(X.iloc[a], vb[a]).predict(X.iloc[b])
    loco_pred[k] = pl
    for split, p in [("leave-one-cutter-out", pl), ("random 5-fold", pr)]:
        reg_rows.append(dict(model=k, split=split, rmse=mean_squared_error(vb, p) ** .5,
                             mae=mean_absolute_error(vb, p), r2=r2_score(vb, p)))
    for c in (1, 4, 6):
        te = grp == c
        reg_rows.append(dict(model=k, split=f"LOCO test c{c}",
                             rmse=mean_squared_error(vb[te], pl[te]) ** .5,
                             mae=mean_absolute_error(vb[te], pl[te]), r2=r2_score(vb[te], pl[te])))
reg = pd.DataFrame(reg_rows); reg.to_csv(RES / "phm2010_regression.csv", index=False)
print(reg.round(2).to_string())

# ── 2. replace-now classification with nested cost threshold ──────────────
def run_cls(limit, c_fn=C_FN, c_fp=C_FP):
    y = (vb >= limit).astype(int)
    out, oof = [], {}
    for k, m in make_models(y.mean()).items():
        p_all = np.zeros(len(y))
        for c in (1, 4, 6):
            te, tr = grp == c, grp != c
            inner = np.zeros(len(y))
            for c2 in [q for q in (1, 4, 6) if q != c]:
                te2, tr2 = grp == c2, tr & (grp != c2)
                if y[tr2].sum() == 0 or y[tr2].sum() == tr2.sum():
                    inner[te2] = y[tr2].mean(); continue
                inner[te2] = clone_model(m).fit(X[tr2], y[tr2]).predict_proba(X[te2])[:, 1]
            t, _ = best_threshold(y[tr], inner[tr], c_fn, c_fp)
            p = clone_model(m).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]; p_all[te] = p
            d = at_threshold(y[te], p, t, c_fn, c_fp); d5 = at_threshold(y[te], p, .5, c_fn, c_fp)
            out.append(dict(model=k, limit_um=limit, test_cutter=c, threshold=t,
                            pr_auc=scores(y[te], p)["pr_auc"] if 0 < y[te].sum() < te.sum() else np.nan,
                            cost_opt=d["cost"], cost_050=d5["cost"], recall_opt=d["recall"],
                            recall_050=d5["recall"], fp_opt=d["fp"], fn_opt=d["fn"],
                            positives=int(y[te].sum())))
        oof[k] = p_all
    return pd.DataFrame(out), oof, y

cls, oof, ycls = run_cls(VB_LIMIT)
cls.to_csv(RES / "phm2010_classification.csv", index=False)
print(cls.round(3).to_string())
cls_sum = cls.groupby("model")[["cost_opt", "cost_050", "fn_opt", "fp_opt"]].sum()
cls_sum["saving_pct"] = 100 * (1 - cls_sum.cost_opt / cls_sum.cost_050)
print(cls_sum.round(2))

sens = []
for lim in [120, 135, 150, 165]:
    for ratio in [5, 10, 20]:
        r, _, _ = run_cls(lim, c_fn=ratio, c_fp=1)
        r = r[r.model == "XGBoost"]
        sens.append(dict(limit_um=lim, fn_fp_ratio=ratio, cost_opt=r.cost_opt.sum(),
                         cost_050=r.cost_050.sum(), missed_worn_cuts=r.fn_opt.sum(),
                         early_flags=r.fp_opt.sum()))
sens = pd.DataFrame(sens); sens["saving_pct"] = 100 * (1 - sens.cost_opt / sens.cost_050)
sens.to_csv(RES / "phm2010_sensitivity.csv", index=False); print(sens.round(2).to_string())

# ── 3. condition-based vs fixed-interval tool change ──────────────────────
def policies(limit):
    life = {}
    for c in (1, 4, 6):
        d = F[F.cutter == c]
        reached = d[d.vb >= limit]
        life[c] = int(reached.cut.min()) if len(reached) else int(d.cut.max())
    out = []
    for c in (1, 4, 6):
        d = F[F.cutter == c].reset_index(drop=True)
        others = [q for q in (1, 4, 6) if q != c]
        fixed_n = min(life[q] for q in others)    # safe interval learned from the other tools
        # condition-based: change at the first cut where the LOCO wear estimate
        # crosses the limit (XGBoost regression, no data from this cutter used)
        est = loco_pred["XGBoost"][F.cutter.values == c]
        cb = int(d.cut[np.argmax(est >= limit)]) if (est >= limit).any() else int(d.cut.max())
        # with a safety margin = RMSE when one of the OTHER two cutters is held out
        errs = []
        for hold in others:
            tr_m = F.cutter.values == [q for q in others if q != hold][0]
            te_m = F.cutter.values == hold
            pm = clone(regs["XGBoost"]).fit(X[tr_m], vb[tr_m]).predict(X[te_m])
            errs.append(mean_squared_error(vb[te_m], pm) ** .5)
        margin = float(np.mean(errs))
        hit = est >= limit - margin
        cbm = int(d.cut[np.argmax(hit)]) if hit.any() else int(d.cut.max())
        for name, n in [("fixed interval", fixed_n), ("condition-based", cb),
                        ("condition-based + margin", cbm)]:
            out.append(dict(limit_um=limit, cutter=c, policy=name, change_at_cut=n,
                            true_life=life[c], life_used_pct=100 * min(n, life[c]) / life[c],
                            worn_cuts=max(0, n - life[c]),
                            margin_um=margin if "margin" in name else 0.0))
    return pd.DataFrame(out)

policy = policies(VB_LIMIT); policy.to_csv(RES / "phm2010_policy.csv", index=False)
print(policy.to_string())
pol_all = pd.concat([policies(L) for L in (120, 135, 150, 165)])
pol_sum = pol_all.groupby(["limit_um", "policy"]).agg(worn_cuts=("worn_cuts", "sum"),
                                                     life_used_pct=("life_used_pct", "mean")).reset_index()
pol_sum.to_csv(RES / "phm2010_policy_by_limit.csv", index=False)
print(pol_sum.round(1).to_string())

# data for the app's wear explorer
APP = RES.parent / "app"; APP.mkdir(exist_ok=True)
rnd_pred = np.zeros(len(vb))
for a_, b_ in KFold(5, shuffle=True, random_state=SEED).split(X):
    rnd_pred[b_] = clone(regs["XGBoost"]).fit(X.iloc[a_], vb[a_]).predict(X.iloc[b_])
pd.DataFrame({"cutter": F.cutter, "cut": F.cut, "vb": vb.round(2),
              "pred_loco": loco_pred["XGBoost"].round(2), "pred_random": rnd_pred.round(2),
              "pred_rf": loco_pred["RandomForest"].round(2), "pred_ridge": loco_pred["Ridge"].round(2)}
             ).to_csv(APP / "phm2010_predictions.csv", index=False)

# ── 4. SHAP by sensor group ───────────────────────────────────────────────
xgb = clone(regs["XGBoost"]).fit(X, vb)
imp = shap_plots(xgb, X, feats, "phm2010_shap", "PHM 2010 - SHAP for wear (XGBoost)")
imp.to_csv(RES / "phm2010_shap_importance.csv", header=["mean_abs_shap"])
group = imp.groupby(lambda f: "Force" if f.startswith("F") else
                    "Vibration" if f.startswith("V") else "Acoustic emission").sum()
group = (group / group.sum()).sort_values(ascending=False)
print(group.round(3))

# ── figures ───────────────────────────────────────────────────────────────
cols = {1: BLUE, 4: AMBER, 6: TEAL}
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
for ax, c in zip(axes, (1, 4, 6)):
    m = F.cutter.values == c
    ax.plot(F.cut[m], vb[m], color=INK_MUTED, lw=1.2, label="Measured")
    ax.plot(F.cut[m], loco_pred["XGBoost"][m], color=cols[c], lw=1.2, label="Predicted (unseen tool)")
    ax.axhline(VB_LIMIT, color=FAIL_RED, ls="--", lw=1)
    ax.set_title(f"Cutter c{c}"); ax.set_xlabel("Cut number")
axes[0].set_ylabel("Max flank wear (µm)"); axes[0].legend(fontsize=8)
fig.suptitle("PHM 2010 - wear predicted for a cutter the model never saw",
             fontsize=11, fontweight="bold", y=1.09)
save(fig, "phm2010_wear_loco")

r = reg[reg.split.isin(["leave-one-cutter-out", "random 5-fold"])].pivot(index="model", columns="split", values="rmse")
fig, ax = plt.subplots(figsize=(5.4, 3.6))
xx = np.arange(len(r)); w = 0.38
ax.bar(xx - w / 2, r["random 5-fold"], w, color=INK_MUTED, label="Random 5-fold (leaky)")
ax.bar(xx + w / 2, r["leave-one-cutter-out"], w, color=TEAL, label="Leave-one-cutter-out")
for i, (a, b) in enumerate(zip(r["random 5-fold"], r["leave-one-cutter-out"])):
    ax.text(i - w / 2, a + 0.5, f"{a:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, b + 0.5, f"{b:.1f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(r.index); ax.set_ylabel("RMSE (µm)")
ax.set_title("PHM 2010 - random split overstates accuracy"); ax.legend()
save(fig, "phm2010_split_gap")

fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.barh(group.index[::-1], group.values[::-1], color=[TEAL, AMBER, BLUE][:len(group)][::-1])
for i, v in enumerate(group.values[::-1]):
    ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=9)
ax.set_xlim(0, 1); ax.set_xlabel("Share of mean |SHAP|"); ax.set_title("PHM 2010 - which sensors matter")
save(fig, "phm2010_sensor_groups")

write_json(dict(clean=info, vb_limit_um=VB_LIMIT, costs=dict(fp=C_FP, fn=C_FN),
                regression=reg.to_dict("records"), classification_summary=cls_sum.reset_index().to_dict("records"),
                policy=policy.to_dict("records"), sensor_groups=group.to_dict(),
                shap_top=imp.head(10).to_dict()), "phm2010_summary.json")
