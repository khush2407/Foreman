"""
realworld.py — the real-data validation, for the app
====================================================
Reads the files written by ../realdata (Scania trucks, MetroPT-3 metro
compressor, PHM 2010 milling cutters) and does the small live calculations
behind the interactive charts. Nothing here retrains a model: the scores
were produced once by the realdata scripts with grouped splits.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "realdata" / "outputs"
APP, RES = ROOT / "app", ROOT / "results"


def available() -> bool:
    return (APP / "scania_test_scores.csv.gz").exists()


@lru_cache(maxsize=1)
def summaries() -> dict:
    j = lambda n: json.loads((RES / n).read_text())
    return {"scania": j("scania_summary.json"), "metro": j("metropt3_summary.json"),
            "phm": j("phm2010_summary.json"),
            "ai4i": pd.read_csv(RES / "ai4i_same_harness.csv"),
            "cross": pd.read_csv(RES / "cross_dataset_summary.csv")}


# ── Scania: threshold explorer ────────────────────────────────────────────
@lru_cache(maxsize=1)
def scania_scores() -> pd.DataFrame:
    return pd.read_csv(APP / "scania_test_scores.csv.gz")


def confusion(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def scania_curve(col: str, c_fn: float, c_fp: float) -> pd.DataFrame:
    d = scania_scores(); y = d["y"].to_numpy(); p = d[col].to_numpy()
    grid = np.round(np.concatenate([np.arange(0.001, 0.05, 0.001), np.arange(0.05, 0.999, 0.005)]), 3)
    rows = []
    for t in grid:
        tp, fp, fn, tn = confusion(y, p, t)
        rows.append({"threshold": t, "cost": fn * c_fn + fp * c_fp, "recall": tp / max(tp + fn, 1),
                     "checks": tp + fp})
    return pd.DataFrame(rows)


# ── MetroPT-3: failure timeline ───────────────────────────────────────────
@lru_cache(maxsize=1)
def metro() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(APP / "metropt3_scores.csv.gz", parse_dates=["time"])
    f = pd.read_csv(APP / "metropt3_failures.csv", parse_dates=["start", "end"])
    return d, f


def metro_events(detector: str, lead_h: float = 6.0, persist: int = 2, merge_h: float = 1.0) -> dict:
    """Alarm episodes and event-level results for one detector over the whole
    period. Thresholds are the ones each test segment got from the OTHER
    failures, exactly as in the study."""
    d, f = metro()
    if detector == "Rule: compressor loaded 30+ min":
        score, thr = d["loaded_run_min"].to_numpy(), np.full(len(d), 30.0)
    elif detector == "Isolation Forest":
        score, thr = d["iso"].to_numpy(), d["iso_thr"].to_numpy()
    else:
        score, thr = d["xgb"].to_numpy(), d["xgb_thr"].to_numpy()
    above = pd.Series(score >= thr, index=d["time"])
    run = above.rolling(persist, min_periods=persist).sum() >= persist
    times = d["time"][run.to_numpy()]
    eps = []
    for ts in times:
        if eps and ts - eps[-1][1] <= pd.Timedelta(hours=merge_h):
            eps[-1][1] = ts
        else:
            eps.append([ts, ts])
    res = []
    for i, r in f.iterrows():
        lo, hi = r.start - pd.Timedelta(hours=lead_h), r.end
        hit = [e for e in eps if e[0] <= hi and e[1] >= lo]
        res.append({"failure": i + 1, "start": r.start, "detected": bool(hit),
                    "delay_min": (hit[0][0] - r.start).total_seconds() / 60 if hit else np.nan})
    fa = 0
    for e in eps:
        ok = any(e[0] <= r.end + pd.Timedelta("12h") and
                 e[1] >= r.start - pd.Timedelta(hours=lead_h) - pd.Timedelta("12h") for _, r in f.iterrows())
        fa += 0 if ok else 1
    weeks = (d["time"].max() - d["time"].min()).total_seconds() / (7 * 86400)
    return {"events": pd.DataFrame(res), "false_alarms": fa, "fa_per_week": fa / weeks,
            "episodes": eps, "score": score, "thr": thr}


# ── PHM 2010: wear explorer ───────────────────────────────────────────────
@lru_cache(maxsize=1)
def phm() -> pd.DataFrame:
    return pd.read_csv(APP / "phm2010_predictions.csv")


def phm_policy(cutter: int, limit: float, margin: float) -> dict:
    d = phm(); c = d[d.cutter == cutter]
    life = c.loc[c.vb >= limit, "cut"].min()
    life = int(life) if pd.notna(life) else int(c.cut.max())
    hit = c.pred_loco >= (limit - margin)
    change = int(c.cut[hit.idxmax()]) if hit.any() else int(c.cut.max())
    others = [q for q in (1, 4, 6) if q != cutter]
    fixed = []
    for q in others:
        cq = d[d.cutter == q]; l = cq.loc[cq.vb >= limit, "cut"].min()
        fixed.append(int(l) if pd.notna(l) else int(cq.cut.max()))
    fixed_n = min(fixed)
    return {"life": life, "change": change, "fixed": fixed_n,
            "worn_cuts": max(0, change - life), "used": 100 * min(change, life) / life,
            "fixed_worn": max(0, fixed_n - life), "fixed_used": 100 * min(fixed_n, life) / life}
