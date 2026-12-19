"""
06_workorder_eval.py - blinded evaluation of Foreman's AI work orders.

Two steps:

  python3 06_workorder_eval.py generate
      Picks 24 real AI4I cycles (failures of each mode, borderline cases,
      healthy cycles), writes a work order for each with Claude AND with the
      built-in template writer, runs the automatic checks, and writes
        eval/rating_sheet.csv   - 48 orders in random order, no writer shown
        eval/key.csv            - which order is which (do NOT give to raters)
        eval/work_orders.jsonl  - everything, including the prompts
      Needs ANTHROPIC_API_KEY in the environment for the Claude half.

  python3 06_workorder_eval.py score
      Reads every filled sheet named eval/ratings_<rater>.csv, un-blinds
      them with key.csv, and writes eval/results.md: mean score per writer
      and criterion, inter-rater agreement (quadratic-weighted Cohen's
      kappa) and the automatic grounding checks.

Rating scale (1 = poor, 5 = excellent), filled in by each rater:
  correct     - the diagnosis and urgency match the readings
  grounded    - every procedure, limit and part is supported (no made-up facts)
  actionable  - a technician could act on it without asking questions
  clear       - short, plain, easy to read on the floor
  safe        - the safety step is right and not missing
"""
import os
import re
import sys
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FOREMAN = HERE.parent / "foreman"
sys.path.insert(0, str(FOREMAN))
EVAL = HERE / "eval"; EVAL.mkdir(exist_ok=True)
CRITERIA = ["correct", "grounded", "actionable", "clear", "safe"]
HEADINGS = ["STATUS", "WHY", "ROOT CAUSE", "WHAT TO DO", "WHAT WOULD CLEAR IT", "SAFETY"]
COLS = ["Type_encoded", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
NUM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(K|rpm|Nm|min|W|%|kW)\b")


def pick_cases(df, n_per_mode=4, n_border=4, n_healthy=4, seed=42):
    rng = np.random.default_rng(seed)
    modes = ["TWF", "HDF", "PWF", "OSF"]
    picks = []
    for m in modes:                                   # rows where only this mode fired
        only = df[(df[m] == 1) & (df[modes + ["RNF"]].sum(1) == 1)]
        for i in rng.choice(only.index, min(n_per_mode, len(only)), replace=False):
            picks.append((i, f"failure: {m}"))
    return df, picks, rng, n_border, n_healthy


def numbers(text):
    return {(v.replace(",", ""), u) for v, u in NUM.findall(text)}


def auto_checks(order, prompt):
    """Numbers with units in the order that do not appear in the prompt."""
    have = {(v.rstrip("0").rstrip(".") if "." in v else v, u) for v, u in numbers(prompt)}
    unsupported = []
    for v, u in numbers(order):
        key = (v.rstrip("0").rstrip(".") if "." in v else v, u)
        if key not in have:
            unsupported.append(f"{v} {u}")
    return dict(words=len(order.split()),
                headings_ok=all(h in order for h in HEADINGS),
                unsupported_numbers=len(unsupported),
                unsupported_list="; ".join(unsupported))


def generate():
    os.chdir(FOREMAN)
    from foreman.engine import predict
    from foreman.assistant import write_work_order
    df = pd.read_csv(FOREMAN / "data" / "ai4i2020.csv")
    df["Type_encoded"] = df["Type"].map({"L": 0, "M": 1, "H": 2})
    df, picks, rng, n_border, n_healthy = pick_cases(df)
    # borderline and healthy cases need the model's risk
    healthy_pool = df[(df["Machine failure"] == 0)].sample(1500, random_state=1)
    risks = {i: predict({c: float(healthy_pool.loc[i, c]) for c in COLS})["risk"]
             for i in healthy_pool.index}
    rs = pd.Series(risks)
    for i in rng.choice(rs[(rs > 0.25) & (rs < 0.7)].index, n_border, replace=False):
        picks.append((i, "borderline (no failure)"))
    for i in rng.choice(rs[rs < 0.05].index, n_healthy, replace=False):
        picks.append((i, "healthy"))

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not has_key:
        print("ANTHROPIC_API_KEY not set: only the template half will be written.")
    rows = []
    for case_no, (i, kind) in enumerate(picks, 1):
        row = {c: float(df.loc[i, c]) for c in COLS}
        p = predict(row)
        for writer, use_llm in [("claude", True), ("template", False)]:
            if writer == "claude" and not has_key:
                continue
            wo = write_work_order(p, use_llm=use_llm)
            if writer == "claude" and wo["source"] != "claude":
                print(f"  case {case_no}: Claude call failed ({wo.get('error')}), skipped")
                continue
            rows.append(dict(case=case_no, data_row=int(i) + 1, kind=kind, writer=writer,
                             model=wo.get("model"), risk=round(p["risk"], 3),
                             tier=p["tier"]["name"], text=wo["text"], prompt=wo["prompt"],
                             **auto_checks(wo["text"], wo["prompt"])))
        print(f"  case {case_no:2d} {kind:26s} risk {p['risk']:.0%}")
    with open(EVAL / "work_orders.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    order = list(range(len(rows))); random.Random(7).shuffle(order)
    sheet, key = [], []
    for n, k in enumerate(order, 1):
        r = rows[k]
        bid = f"WO-{n:03d}"
        readings = r["prompt"].split("## Readings")[1].split("##")[0].strip()
        sheet.append({"id": bid, "readings": readings, "work_order": r["text"],
                      **{c: "" for c in CRITERIA}, "comment": ""})
        key.append({"id": bid, "case": r["case"], "kind": r["kind"], "writer": r["writer"]})
    pd.DataFrame(sheet).to_csv(EVAL / "rating_sheet.csv", index=False)
    pd.DataFrame(key).to_csv(EVAL / "key.csv", index=False)
    auto = pd.DataFrame(rows).groupby("writer")[["words", "headings_ok", "unsupported_numbers"]].mean()
    print(auto.round(2))
    print(f"wrote {len(rows)} orders -> eval/rating_sheet.csv (give to raters) and eval/key.csv (keep)")


def score():
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(EVAL / "key.csv")
    files = sorted(EVAL.glob("ratings_*.csv"))
    if not files:
        sys.exit("No eval/ratings_<name>.csv files yet.")
    R = []
    for f in files:
        d = pd.read_csv(f)[["id"] + CRITERIA]
        d["rater"] = f.stem.replace("ratings_", "")
        R.append(d)
    R = pd.concat(R).merge(key, on="id")
    mean = R.groupby("writer")[CRITERIA].mean().round(2)
    mean["overall"] = mean.mean(1).round(2)
    out = ["# Work-order evaluation", "",
           f"{len(files)} raters, {R.id.nunique()} orders, blind to the writer.", "",
           "## Mean score (1-5) by writer", "", mean.to_markdown(), ""]
    raters = sorted(R.rater.unique())
    if len(raters) >= 2:
        out += ["## Agreement (quadratic-weighted Cohen's kappa)", "",
                "| Raters | " + " | ".join(CRITERIA) + " |", "|---|" + "---|" * len(CRITERIA)]
        for a in range(len(raters)):
            for b in range(a + 1, len(raters)):
                A = R[R.rater == raters[a]].set_index("id"); B = R[R.rater == raters[b]].set_index("id")
                ids = A.index.intersection(B.index)
                ks = [cohen_kappa_score(A.loc[ids, c].astype(int), B.loc[ids, c].astype(int),
                                        weights="quadratic") for c in CRITERIA]
                out.append(f"| {raters[a]} vs {raters[b]} | " + " | ".join(f"{k:.2f}" for k in ks) + " |")
        out.append("")
    wo = pd.read_json(EVAL / "work_orders.jsonl", lines=True)
    auto = wo.groupby("writer")[["words", "headings_ok", "unsupported_numbers"]].mean().round(2)
    out += ["## Automatic checks", "", auto.to_markdown(), "",
            "unsupported_numbers = numbers with a unit in the order that do not appear in "
            "what the writer was given (readings, fixes, knowledge base passages)."]
    (EVAL / "results.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    {"generate": generate, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "",
                                               lambda: sys.exit(__doc__))()
