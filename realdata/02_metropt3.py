"""
02_metropt3.py - MetroPT-3 air compressor (real metro train, Porto).

Why this dataset: real sensor streams with real, documented failures
(four air-leak events, Feb-Aug 2020). It tests whether the approach gives
early warning on a live asset, not only row-by-row classification.

Steps
  1. Clean: parse timestamps, sort, drop duplicates, flag gaps, resample to
     10-minute windows with summary features (means, spread, duty cycles,
     compressor start counts). Saved to data/clean/metropt3_windows.parquet.
  2. Label: a window is positive if it falls in the lead window
     [failure start - LEAD_H, failure end].
  3. Leave-one-failure-out CV: the timeline is cut into four segments, one
     failure each; a 24 h purge gap around the test segment stops leakage
     through overlapping windows.
  4. Threshold picked on the training segments only (inner
     leave-one-failure-out), minimising missed failures x C_MISS +
     false-alarm episodes x C_FA.
  5. Event-level results (detected? lead time? false alarms per week),
     an unsupervised Isolation Forest baseline (the approach used in the
     original MetroPT papers), lead-window sensitivity, drift (PSI), SHAP.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from common import (RAW, CLEAN, RES, SEED, style, save, make_models, clone_model,
                    scores, write_json, shap_plots, TEAL, AMBER, BLUE, FAIL_RED,
                    INK_MUTED, PURPLE)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

style()
WIN = "10min"
LEAD_H = 6               # main setting; sensitivity below
PURGE = pd.Timedelta("24h")
C_MISS, C_FA = 50, 1     # relative cost: a missed air leak vs one false-alarm check
MERGE = pd.Timedelta("1h")   # alarms closer than this count as one episode
PERSIST = 2              # windows in a row above threshold before alarming

FAILURES = pd.DataFrame({          # UCI #791 failure report
    "start": pd.to_datetime(["2020-04-18 00:00", "2020-05-29 23:30",
                             "2020-06-05 10:00", "2020-07-15 14:30"]),
    "end": pd.to_datetime(["2020-04-18 23:59", "2020-05-30 06:00",
                           "2020-06-07 14:30", "2020-07-15 19:00"])})
print("=" * 70); print("METROPT-3 - real air compressor, 4 documented failures"); print("=" * 70)

# ── 1. clean + window ─────────────────────────────────────────────────────
cache = CLEAN / "metropt3_windows.parquet"
if cache.exists():
    W = pd.read_parquet(cache)
    info = pd.read_json(RES / "metropt3_clean_info.json", typ="series").to_dict()
else:
    f = next((RAW / "metropt3").rglob("*.csv"))
    df = pd.read_csv(f)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    n0 = len(df)
    df = df.sort_values("timestamp").drop_duplicates("timestamp")
    gaps = df["timestamp"].diff().dt.total_seconds()
    analog = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
    digital = [c for c in df.columns if c not in analog + ["timestamp"]]
    info = dict(raw_rows=n0, rows_after_dedup=len(df),
                start=str(df.timestamp.min()), end=str(df.timestamp.max()),
                median_step_s=float(gaps.median()),
                gaps_over_10min=int((gaps > 600).sum()),
                longest_gap_h=float(gaps.max() / 3600),
                analog=analog, digital=digital,
                missing_values=int(df.isna().sum().sum()))
    print(info)
    df = df.set_index("timestamp")
    # compressor starts: COMP goes 1 -> 0 when the compressor loads (signal is inverted)
    starts = (df["COMP"].diff() < 0).astype(int)
    agg = {}
    r = df[analog].resample(WIN)
    for stat in ["mean", "std", "min", "max"]:
        a = getattr(r, stat)(); a.columns = [f"{c}_{stat}" for c in a.columns]; agg[stat] = a
    duty = df[digital].resample(WIN).mean(); duty.columns = [f"{c}_duty" for c in duty.columns]
    W = pd.concat(list(agg.values()) + [duty], axis=1)
    W["comp_starts"] = starts.resample(WIN).sum()
    W["n_samples"] = df["TP2"].resample(WIN).count()
    W["tp2_tp3_gap"] = W["TP2_mean"] - W["TP3_mean"]
    W["reservoir_drop"] = W["Reservoirs_max"] - W["Reservoirs_min"]
    W["current_per_start"] = W["Motor_current_mean"] / (W["comp_starts"] + 1)
    # physics-based features (an air leak makes the compressor run longer,
    # vent through the unloading valve, and lose pressure faster when idle)
    loaded = (df["COMP"] == 0).astype(int)
    run_id = (loaded.diff() != 0).cumsum()
    run_len = loaded.groupby(run_id).cumcount().add(1) * loaded * 10 / 60   # minutes
    W["max_loaded_run_min"] = run_len.resample(WIN).max()
    W["venting_frac"] = ((df["DV_pressure"] > 0.5) & (loaded == 1)).resample(WIN).mean()
    idle = df["Motor_current"] < 1
    dres = df["Reservoirs"].diff().where(idle & idle.shift(1, fill_value=False))
    W["idle_leak_bar_per_h"] = -dres.resample(WIN).mean() * 360
    W["oil_temp_rise"] = W["Oil_temperature_mean"] - W["Oil_temperature_mean"].rolling(144, min_periods=12).mean()
    # slow trends: 6 h and 24 h rolling means of the key signals
    for c in ["Oil_temperature_mean", "Motor_current_mean", "comp_starts", "TP3_min",
              "COMP_duty", "max_loaded_run_min", "idle_leak_bar_per_h", "venting_frac"]:
        W[f"{c}_6h"] = W[c].rolling(36, min_periods=6).mean()
        W[f"{c}_24h"] = W[c].rolling(144, min_periods=12).mean()
    info["windows_total"] = len(W)
    W = W[W["n_samples"] >= 20]          # drop windows with almost no data
    info["windows_kept"] = len(W)
    W.astype("float32").to_parquet(cache)
    pd.Series(info).to_json(RES / "metropt3_clean_info.json")

feats = [c for c in W.columns if c != "n_samples"]
W = W.copy()
W[feats] = W[feats].ffill().fillna(0)


def label(index, lead_h):
    y = np.zeros(len(index), int); ev = np.full(len(index), -1)
    for i, r in FAILURES.iterrows():
        m = (index >= r.start - pd.Timedelta(hours=lead_h)) & (index <= r.end)
        y[m] = 1; ev[m] = i
    return y, ev


# segments: cut halfway between consecutive failures
mids = [FAILURES.end[i] + (FAILURES.start[i + 1] - FAILURES.end[i]) / 2 for i in range(3)]
edges = [W.index.min() - pd.Timedelta("1s")] + mids + [W.index.max() + pd.Timedelta("1s")]
seg = np.searchsorted(np.array(edges[1:-1], dtype="datetime64[ns]"), W.index.values)


def alarms(index, p, t):
    """Turn window scores into alarm episodes (persistence + merging)."""
    above = pd.Series(p >= t, index=index)
    run = above.rolling(PERSIST, min_periods=PERSIST).sum() >= PERSIST
    times = index[run.values]
    eps = []
    for ts in times:
        if eps and ts - eps[-1][1] <= MERGE:
            eps[-1][1] = ts
        else:
            eps.append([ts, ts])
    return eps


def event_eval(index, p, t, lead_h, events):
    eps = alarms(index, p, t)
    detected, leads, fa = [], [], 0
    for i in events:
        r = FAILURES.loc[i]
        lo, hi = r.start - pd.Timedelta(hours=lead_h), r.end
        hit = [e for e in eps if e[0] <= hi and e[1] >= lo]
        detected.append(bool(hit))
        leads.append((r.start - hit[0][0]).total_seconds() / 3600 if hit else np.nan)
    for e in eps:
        ok = any(e[0] <= r.end + pd.Timedelta("12h") and
                 e[1] >= r.start - pd.Timedelta(hours=lead_h) - pd.Timedelta("12h")
                 for _, r in FAILURES.iterrows())
        fa += 0 if ok else 1
    weeks = (index.max() - index.min()).total_seconds() / (7 * 86400)
    return dict(detected=detected, lead_h=leads, false_alarms=fa,
                fa_per_week=fa / max(weeks, 1e-9))


def pick_threshold(idx, p, lead_h, events):
    grid = np.unique(np.quantile(p, np.linspace(0.80, 0.9995, 120)))
    best = (np.inf, 0.5)
    for t in grid:
        e = event_eval(idx, p, t, lead_h, events)
        c = C_MISS * (len(events) - sum(e["detected"])) + C_FA * e["false_alarms"]
        if c < best[0]:
            best = (c, float(t))
    return best[1]


def run(lead_h, model_names=("LogReg", "RandomForest", "XGBoost"), keep=False):
    y, ev = label(W.index, lead_h)
    X = W[feats]
    out, oof = [], {k: np.full(len(y), np.nan) for k in model_names}
    models = make_models(y.mean())
    for k in model_names:
        for s in range(4):
            te = seg == s
            seg_start, seg_end = W.index[te].min(), W.index[te].max()
            tr = (~te) & ((W.index < seg_start - PURGE) | (W.index > seg_end + PURGE))
            m = clone_model(models[k]).fit(X[tr], y[tr])
            # inner loop for the threshold: leave one training failure out
            inner_p = np.full(len(y), np.nan)
            for s2 in [q for q in range(4) if q != s]:
                te2 = tr & (seg == s2)
                tr2 = tr & (seg != s2)
                m2 = clone_model(models[k]).fit(X[tr2], y[tr2])
                inner_p[te2] = m2.predict_proba(X[te2])[:, 1]
            mask = tr & ~np.isnan(inner_p)
            t = pick_threshold(W.index[mask], inner_p[mask], lead_h,
                               [q for q in range(4) if q != s])
            p = m.predict_proba(X[te])[:, 1]; oof[k][te] = p
            e = event_eval(W.index[te], p, t, lead_h, [s])
            out.append(dict(model=k, lead_h=lead_h, test_failure=s + 1, threshold=t,
                            detected=e["detected"][0], lead_time_h=e["lead_h"][0],
                            false_alarms=e["false_alarms"],
                            fa_per_week=e["fa_per_week"],
                            window_pr_auc=scores(y[te], p)["pr_auc"]))
    return pd.DataFrame(out), oof, y


res, oof, y = run(LEAD_H, keep=True)
res.to_csv(RES / "metropt3_event_results.csv", index=False)
summ = res.groupby("model").agg(detected=("detected", "sum"),
                                median_lead_h=("lead_time_h", "median"),
                                false_alarms=("false_alarms", "sum"),
                                fa_per_week=("fa_per_week", "mean"),
                                window_pr_auc=("window_pr_auc", "mean"))
summ["cost"] = C_MISS * (4 - summ.detected) + C_FA * summ.false_alarms
summ["run_to_failure_cost"] = 4 * C_MISS
print(res.round(2).to_string()); print(summ.round(2).to_string())

# ── baselines: Isolation Forest (as in the original MetroPT papers) and a
#    plain operator rule (compressor loaded non-stop for 30+ minutes) ───────
ifr = []
y6, _ = label(W.index, LEAD_H)
iso_score = np.full(len(W), np.nan); iso_thr = np.full(len(W), np.nan)
for s in range(4):
    te = seg == s
    seg_start, seg_end = W.index[te].min(), W.index[te].max()
    trall = (~te) & ((W.index < seg_start - PURGE) | (W.index > seg_end + PURGE))
    tr = trall & (y6 == 0)                       # fit on normal data only
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED).fit(W.loc[tr, feats])
    s_tr = -iso.score_samples(W.loc[trall, feats]); s_te = -iso.score_samples(W.loc[te, feats])
    t = pick_threshold(W.index[trall], s_tr, LEAD_H, [q for q in range(4) if q != s])
    iso_score[te] = s_te; iso_thr[te] = t
    for name, sc, thr in [("IsolationForest", s_te, t),
                          ("Rule: loaded >= 30 min", W.loc[te, "max_loaded_run_min"].values, 30.0)]:
        e = event_eval(W.index[te], sc, thr, LEAD_H, [s])
        ifr.append(dict(model=name, test_failure=s + 1, detected=e["detected"][0],
                        lead_time_h=e["lead_h"][0], false_alarms=e["false_alarms"],
                        fa_per_week=e["fa_per_week"],
                        window_pr_auc=average_precision_score(y6[te], sc)))
ifr = pd.DataFrame(ifr); ifr.to_csv(RES / "metropt3_baselines.csv", index=False)
print(ifr.round(2).to_string())
base_summ = ifr.groupby("model").agg(detected=("detected", "sum"),
                                     median_lead_h=("lead_time_h", "median"),
                                     false_alarms=("false_alarms", "sum"),
                                     fa_per_week=("fa_per_week", "mean"),
                                     window_pr_auc=("window_pr_auc", "mean"))
base_summ["cost"] = C_MISS * (4 - base_summ.detected) + C_FA * base_summ.false_alarms
print(base_summ.round(2).to_string())

# ── data for the app's failure timeline ───────────────────────────────────
APP = RES.parent / "app"; APP.mkdir(exist_ok=True)
xthr = res[res.model == "XGBoost"].set_index("test_failure").threshold
pd.DataFrame({"time": W.index.strftime("%Y-%m-%d %H:%M"), "segment": seg + 1, "label": y6,
              "xgb": np.round(oof["XGBoost"], 4), "xgb_thr": [round(xthr[s_ + 1], 4) for s_ in seg],
              "iso": np.round(iso_score, 4), "iso_thr": np.round(iso_thr, 4),
              "loaded_run_min": W["max_loaded_run_min"].round(1).values,
              "oil_temp": W["Oil_temperature_mean"].round(2).values,
              "motor_current": W["Motor_current_mean"].round(3).values,
              "reservoir_bar": W["Reservoirs_mean"].round(3).values}
             ).to_csv(APP / "metropt3_scores.csv.gz", index=False)
FAILURES.assign(start=FAILURES.start.dt.strftime("%Y-%m-%d %H:%M"),
                end=FAILURES.end.dt.strftime("%Y-%m-%d %H:%M")).to_csv(APP / "metropt3_failures.csv", index=False)

# ── lead-window sensitivity (XGBoost) ─────────────────────────────────────
sens = []
for L in [1, 3, 6, 12, 24]:
    r, _, _ = run(L, model_names=("XGBoost",))
    sens.append(dict(lead_h=L, detected=int(r.detected.sum()),
                     median_lead_h=float(r.lead_time_h.median()),
                     false_alarms=int(r.false_alarms.sum()),
                     window_pr_auc=float(r.window_pr_auc.mean())))
sens = pd.DataFrame(sens); sens.to_csv(RES / "metropt3_lead_sensitivity.csv", index=False)
print(sens.to_string())

# ── drift: PSI of each month vs the first full month ──────────────────────
def psi(a, b, bins=10):
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    pa = np.histogram(a, q)[0] / len(a) + 1e-4
    pb = np.histogram(np.clip(b, q[0], q[-1]), q)[0] / len(b) + 1e-4
    return float(np.sum((pb - pa) * np.log(pb / pa)))

# (near-constant signals such as DV_pressure give unstable PSI, so they are left out)
key = ["Oil_temperature_mean", "Motor_current_mean", "TP2_mean", "comp_starts",
       "Reservoirs_mean", "H1_mean"]
months = W.index.to_period("M")
full = [m for m in months.unique() if (months == m).sum() >= 7 * 144]   # skip part-months
base = W[months == full[1]]                     # March 2020 = first full normal month
drift = pd.DataFrame({m.strftime("%Y-%m"): {k: psi(base[k].values, W.loc[months == m, k].values)
                                             for k in key} for m in full}).T
drift.to_csv(RES / "metropt3_drift_psi.csv")
print(drift.round(2))

# ── figures ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
axes[0].plot(W.index, W["Oil_temperature_mean"], color=BLUE, lw=0.5)
axes[0].set_ylabel("Oil temp (°C)")
axes[1].plot(W.index, oof["XGBoost"], color=TEAL, lw=0.5)
axes[1].set_ylabel("Failure score"); axes[1].set_ylim(0, 1)
for ax in axes:
    for _, r in FAILURES.iterrows():
        ax.axvspan(r.start - pd.Timedelta(hours=LEAD_H), r.end, color=FAIL_RED, alpha=0.18, lw=0)
axes[0].set_title("MetroPT-3 - out-of-fold failure score (red = lead window + failure)")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
save(fig, "metropt3_timeline")

fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.8), sharey=True)
for s, ax in enumerate(axes):
    r = FAILURES.loc[s]
    m = (W.index >= r.start - pd.Timedelta("36h")) & (W.index <= r.end + pd.Timedelta("12h"))
    hrs = (W.index[m] - r.start).total_seconds() / 3600
    ax.plot(hrs, oof["XGBoost"][m], color=TEAL, lw=1)
    ax.axvspan(-LEAD_H, (r.end - r.start).total_seconds() / 3600, color=FAIL_RED, alpha=0.15, lw=0)
    ax.axvline(0, color=FAIL_RED, lw=1)
    thr = res[(res.model == "XGBoost") & (res.test_failure == s + 1)].threshold.iloc[0]
    ax.axhline(thr, color=INK_MUTED, ls="--", lw=1)
    ax.set_title(f"Failure {s+1}"); ax.set_xlabel("Hours from failure start")
axes[0].set_ylabel("Failure score")
fig.suptitle("MetroPT-3 - score around each failure (dashed = threshold set on other failures)",
             fontsize=11, fontweight="bold", y=1.09)
save(fig, "metropt3_events")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for k, c in zip(key, [BLUE, AMBER, TEAL, PURPLE, FAIL_RED, INK_MUTED]):
    ax.plot(drift.index, drift[k], marker="o", color=c, label=k.replace("_mean", ""))
ax.axhline(0.25, color=FAIL_RED, ls="--", lw=1, label="PSI 0.25 (major shift)")
ax.axhline(0.10, color=AMBER, ls=":", lw=1, label="PSI 0.10 (minor shift)")
ax.set_ylabel("PSI vs March"); ax.set_title("MetroPT-3 - monthly drift")
ax.legend(fontsize=7, ncol=2)
save(fig, "metropt3_drift")

y_all, _ = label(W.index, LEAD_H)
xgb = clone_model(make_models(y_all.mean())["XGBoost"]).fit(W[feats], y_all)
imp = shap_plots(xgb, W[feats], feats, "metropt3_shap", "MetroPT-3 - SHAP (XGBoost)")
imp.to_csv(RES / "metropt3_shap_importance.csv", header=["mean_abs_shap"])

write_json(dict(clean=info, lead_h=LEAD_H, costs=dict(miss=C_MISS, false_alarm=C_FA),
                summary=summ.reset_index().to_dict("records"),
                baselines=base_summ.reset_index().to_dict("records"),
                lead_sensitivity=sens.to_dict("records"),
                shap_top=imp.head(10).to_dict()), "metropt3_summary.json")
