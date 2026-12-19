"""
common.py - shared tools for the real-data validation study.

Every dataset script uses the same models, the same metrics, the same
cost-threshold logic and the same figure style, so results can be compared
side by side with the AI4I case study in ../pdm.

Two rules apply everywhere (they are the main lessons from the AI4I work):
  1. Splits are grouped (by tool, by failure event, or by the official
     train/test split), never random rows from the same tool or episode.
  2. The decision threshold is picked on training data only (out-of-fold
     predictions inside the training part), then applied once to the test
     part. Picking it on the test data would flatter the result.
"""
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pdm"))
from pdm_style import (apply_style, BLUE, AMBER, TEAL, PURPLE, FAIL_RED,  # noqa
                       OK_GREEN, INK, INK_MUTED, GRID, pct_axis)
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss, precision_recall_curve)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "outputs" / "figures"
RES = ROOT / "outputs" / "results"
for p in (RAW, CLEAN, FIG, RES):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
MODEL_COLORS = {"LogReg": BLUE, "RandomForest": AMBER, "XGBoost": TEAL}


def style():
    apply_style()
    plt.rcParams.update({"savefig.dpi": 600})


def save(fig, name):
    """Save every figure twice: 600-dpi PNG and vector PDF (for the paper)."""
    fig.savefig(FIG / f"{name}.png", dpi=600)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"    saved  figures/{name}.png + .pdf")


# ── models ────────────────────────────────────────────────────────────────
def make_models(pos_rate, n_jobs=2):
    """Same three model families for every dataset. Class imbalance is handled
    with class weights (no SMOTE) so nothing synthetic leaks across folds."""
    spw = (1 - pos_rate) / max(pos_rate, 1e-6)
    return {
        "LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=2000, C=0.5,
                                                   class_weight="balanced")),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"),
                                      RandomForestClassifier(
                                          n_estimators=300, min_samples_leaf=2,
                                          class_weight="balanced_subsample",
                                          n_jobs=n_jobs, random_state=SEED)),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5,
                                 subsample=0.8, colsample_bytree=0.8,
                                 min_child_weight=2, scale_pos_weight=spw,
                                 eval_metric="aucpr", n_jobs=n_jobs,
                                 tree_method="hist", random_state=SEED),
    }


def clone_model(m):
    from sklearn.base import clone
    return clone(m)


# ── metrics ───────────────────────────────────────────────────────────────
def scores(y, p):
    y = np.asarray(y)
    out = {"pr_auc": average_precision_score(y, p),
           "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
           "brier": brier_score_loss(y, p),
           "base_rate": y.mean()}
    return out


def confusion_at(y, p, t):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def total_cost(y, p, t, c_fn, c_fp, c_tp=0.0):
    tp, fp, fn, tn = confusion_at(y, p, t)
    return tp * c_tp + fp * c_fp + fn * c_fn


GRID_T = np.round(np.arange(0.005, 0.996, 0.005), 3)


def best_threshold(y, p, c_fn, c_fp, c_tp=0.0, grid=GRID_T):
    costs = np.array([total_cost(y, p, t, c_fn, c_fp, c_tp) for t in grid])
    i = int(np.argmin(costs))
    return float(grid[i]), costs


def at_threshold(y, p, t, c_fn, c_fp, c_tp=0.0):
    tp, fp, fn, tn = confusion_at(y, p, t)
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    return {"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": rec, "precision": prec,
            "cost": tp * c_tp + fp * c_fp + fn * c_fn}


def bootstrap_ci(stat_fn, n, groups=None, reps=1000, seed=SEED):
    """Percentile CI. If groups are given, resample whole groups (tools,
    events) so correlated rows stay together."""
    rng = np.random.default_rng(seed)
    vals = []
    if groups is None:
        for _ in range(reps):
            idx = rng.integers(0, n, n)
            vals.append(stat_fn(idx))
    else:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        pos = {g: np.where(groups == g)[0] for g in ug}
        for _ in range(reps):
            pick = rng.choice(ug, len(ug), replace=True)
            idx = np.concatenate([pos[g] for g in pick])
            vals.append(stat_fn(idx))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ece(y, p, bins=10):
    """Expected calibration error (equal-frequency bins)."""
    y = np.asarray(y); p = np.asarray(p)
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[-1] += 1e-9
    e = 0.0
    for lo, hi in zip(q[:-1], q[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


# ── shared figures ────────────────────────────────────────────────────────
def plot_pr(curves, title, name, base_rate):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for lab, (y, p) in curves.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rc, pr, color=MODEL_COLORS.get(lab, PURPLE), label=f"{lab} (PR-AUC {ap:.3f})")
    ax.axhline(base_rate, color=INK_MUTED, ls="--", lw=1, label=f"No-skill ({base_rate:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc="upper right")
    save(fig, name)


def plot_cost(grid, costs, t_best, ref_cost, title, name, unit="$"):
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(grid, costs, color=TEAL)
    ax.axvline(0.5, color=INK_MUTED, ls="--", lw=1, label="Default 0.50")
    ax.axvline(t_best, color=FAIL_RED, lw=1.5, label=f"Chosen on training data ({t_best:.3f})")
    if ref_cost is not None:
        ax.axhline(ref_cost, color=AMBER, ls=":", lw=1.5, label="Run to failure")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel(f"Total cost ({unit})")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title(title); ax.legend(loc="center right")
    save(fig, name)


def shap_plots(model, X, feat_names, name, title, max_display=15, sample=3000):
    import shap
    Xs = X if len(X) <= sample else X.sample(sample, random_state=SEED)
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(Xs)
    imp = pd.Series(np.abs(sv).mean(0), index=feat_names).sort_values(ascending=False)
    fig = plt.figure(figsize=(6.4, 0.32 * max_display + 1.4))
    shap.summary_plot(sv, Xs, feature_names=feat_names, max_display=max_display,
                      show=False, plot_size=None)
    plt.title(title, fontsize=12, fontweight="bold")
    fig = plt.gcf()
    save(fig, name)
    return imp


def write_json(obj, name):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    (RES / name).write_text(json.dumps(obj, indent=2, default=conv))
    print(f"    saved  results/{name}")
