"""
05_compare.py - put the four datasets side by side (AI4I + three real ones).

Reads the result files written by 01-04 and makes:
  results/cross_dataset_summary.csv / .md   - one row per dataset
  figures/cross_validation_gap.png/.pdf    - how much leaky evaluation flatters
  figures/cross_threshold_effect.png/.pdf  - what the cost threshold is worth
"""
import json
import numpy as np
import pandas as pd
from common import RES, style, save, TEAL, AMBER, BLUE, INK_MUTED, FAIL_RED
import matplotlib.pyplot as plt

style()
J = lambda n: json.loads((RES / n).read_text())
ai = pd.read_csv(RES / "ai4i_same_harness.csv")
sc = J("scania_summary.json"); scm = pd.DataFrame(sc["results"]).set_index("model")
mt = J("metropt3_summary.json")
ph = J("phm2010_summary.json"); phr = pd.DataFrame(ph["regression"])
pol = pd.read_csv(RES / "phm2010_policy.csv")

clean_ai = ai[ai.features == "no leakage columns"].set_index("model")
leak_ai = ai[ai.features != "no leakage columns"].set_index("model")
best_ai = clean_ai.pr_auc.idxmax()
mt_sum = pd.DataFrame(mt["summary"]).set_index("model")
mt_base = pd.DataFrame(mt["baselines"]).set_index("model")
loco = phr[phr.split == "leave-one-cutter-out"].set_index("model")
rnd = phr[phr.split == "random 5-fold"].set_index("model")

rows = [
    dict(dataset="AI4I 2020", kind="Synthetic (UCI #601)", asset="CNC milling process",
         size="10,000 cycles", failures="339 failed cycles",
         validation="Stratified 5-fold; threshold nested in training folds",
         main_result=f"{best_ai} PR-AUC {clean_ai.pr_auc.max():.3f}; "
                     f"cost {clean_ai.loc[best_ai,'saving_nested_vs_rtf_pct']:.1f}% below run-to-failure",
         leakage_or_split=f"Failure-type columns lift PR-AUC to {leak_ai.pr_auc.max():.3f}",
         threshold=f"In-sample threshold understates cost by "
                   f"{100*(1-clean_ai.loc[best_ai,'cost_in_sample']/clean_ai.loc[best_ai,'cost_nested']):.1f}%"),
    dict(dataset="Scania APS", kind="Real fleet (UCI #421)", asset="Truck air pressure system",
         size="60,000 train + 16,000 test trucks", failures="1,000 + 375 APS failures",
         validation="Official train/test split; threshold from training OOF only",
         main_result=f"{sc['best_model']} test PR-AUC {scm.loc[sc['best_model'],'test_pr_auc']:.3f}; "
                     f"challenge cost {scm.loc[sc['best_model'],'cost_at_opt']:,.0f} "
                     f"(5 other seeds 8,050-10,610; IDA 2016 winner 9,920)",
         leakage_or_split="Missing-value count is a real signal (29 vs 14 per row)",
         threshold=f"{scm.loc[sc['best_model'],'saving_vs_050_pct']:.0f}% cheaper than 0.50 "
                   f"(95% CI {100*sc['saving_ci'][0]:.0f}-{100*sc['saving_ci'][1]:.0f}%)"),
    dict(dataset="MetroPT-3", kind="Real train (UCI #791)", asset="Metro air compressor",
         size="1.52 M readings (10 s), Feb-Aug 2020", failures="4 air-leak failures",
         validation="Leave-one-failure-out, 24 h purge; threshold from other failures",
         main_result=f"Isolation Forest caught {int(mt_base.loc['IsolationForest','detected'])}/4, "
                     f"median {abs(mt_base.loc['IsolationForest','median_lead_h'])*60:.0f} min after onset, "
                     f"{int(mt_base.loc['IsolationForest','false_alarms'])} false alarms in 30 weeks; "
                     f"supervised XGBoost {int(mt_sum.loc['XGBoost','detected'])}/4",
         leakage_or_split="Only 4 events: supervised models cannot learn early warning",
         threshold="Event-level cost (miss = 50 checks) picked on training failures"),
    dict(dataset="PHM 2010", kind="Real CNC test rig (PHM Society)", asset="Ball-nose milling cutter",
         size="945 cuts, 3 cutters, 50 kHz", failures="3 run-to-wear tools",
         validation="Leave-one-cutter-out",
         main_result=f"XGBoost wear RMSE {loco.loc['XGBoost','rmse']:.1f} µm on an unseen cutter "
                     f"(R² {loco.loc['XGBoost','r2']:.2f})",
         leakage_or_split=f"Random split shows RMSE {rnd.loc['XGBoost','rmse']:.1f} µm "
                          f"({loco.loc['XGBoost','rmse']/rnd.loc['XGBoost','rmse']:.1f}x too optimistic)",
         threshold="With a learned safety margin: 0 worn cuts vs 45 for a fixed interval"),
]
T = pd.DataFrame(rows)
T.to_csv(RES / "cross_dataset_summary.csv", index=False)
(RES / "cross_dataset_summary.md").write_text(T.to_markdown(index=False))
print(T.to_string())

# ── figure 1: leaky vs honest evaluation ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
ax = axes[0]
m = list(clean_ai.index)
x = np.arange(len(m)); w = .38
ax.bar(x - w/2, leak_ai.loc[m, "pr_auc"], w, color=INK_MUTED, label="With failure-type columns")
ax.bar(x + w/2, clean_ai.loc[m, "pr_auc"], w, color=TEAL, label="Leakage removed")
ax.set_xticks(x); ax.set_xticklabels(m); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_ylabel("PR-AUC (higher is better)")
ax.set_title("AI4I - label leakage"); ax.legend(fontsize=8, loc="upper center", ncol=2)
ax = axes[1]
m = list(loco.index)
ax.bar(x - w/2, rnd.loc[m, "rmse"], w, color=INK_MUTED, label="Random 5-fold")
ax.bar(x + w/2, loco.loc[m, "rmse"], w, color=TEAL, label="Leave-one-cutter-out")
ax.set_xticks(x); ax.set_xticklabels(m); ax.set_ylabel("Wear RMSE, µm (lower is better)")
ax.set_title("PHM 2010 - split leakage"); ax.legend(fontsize=8)
fig.suptitle("Leaky evaluation makes models look far better than they are",
             fontsize=11, fontweight="bold", y=1.09)
save(fig, "cross_validation_gap")

# ── figure 2: threshold effect vs cost ratio (Scania, test set) ───────────
sens = pd.read_csv(RES / "scania_cost_sensitivity.csv")
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.plot(sens.fn_fp_ratio, sens.saving_pct, marker="o", color=TEAL)
ax.set_xscale("log"); ax.set_xticks(sens.fn_fp_ratio); ax.set_xticklabels(sens.fn_fp_ratio)
ax.axvline(50, color=FAIL_RED, ls="--", lw=1, label="Scania's own ratio (500:10)")
ax.set_xlabel("Cost of a missed failure / cost of a false alarm")
ax.set_ylabel("Cost saving vs threshold 0.50 (%)")
ax.set_title("Scania test set - the threshold matters more as misses get costlier")
ax.legend()
save(fig, "cross_threshold_effect")
