"""
Foreman — AI maintenance assistant
==================================
ISE 298 · Khush Hemant Patel · Supervisor: Dr. Behin Elahi

Run with:  streamlit run app.py
"""
import os
import sys
import html
from pathlib import Path

# Make "foreman" mean the package next to this file, even when the app is
# launched from the repository root (as Streamlit Community Cloud does),
# where the outer foreman/ folder would otherwise shadow it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from foreman.engine import (predict, what_if, load, example_cases, score_many,
                            component_mode, fmt, QUALITY, READING_LABELS)
from foreman.assistant import write_work_order, to_html
from foreman.knowledge import retrieve
from foreman import schematic
from foreman import reliability as rel
from foreman import plant
from foreman import ui
from foreman import realworld as rw

# Hosted on Streamlit Community Cloud the app starts from the repository
# root, not this folder. Move here so data/ and models/ resolve the same way
# locally and online.
os.chdir(Path(__file__).resolve().parent)

# On Streamlit Community Cloud the API key lives in the app's Secrets, not
# in the shell. Copy it into the environment so the rest of the code is the
# same locally and hosted.
try:
    for _k in ("ANTHROPIC_API_KEY", "ANTHROPIC_WORKSPACE_ID", "FOREMAN_MODEL",
               "APP_PASSWORD"):
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

st.set_page_config(page_title="Foreman · AI predictive maintenance", page_icon="🔧", layout="wide")

# ── optional access gate (hosted version) ────────────────────────────────
# Set APP_PASSWORD in the app's Secrets to stop strangers from spending the
# Claude credits. Locally, with no password set, the app opens directly.
_pw = os.environ.get("APP_PASSWORD")
if _pw and not st.session_state.get("unlocked"):
    st.markdown("### Foreman")
    st.caption("AI-Enabled Predictive Maintenance · ISE 298 · San José State University")
    entered = st.text_input("Access code", type="password")
    if entered == _pw:
        st.session_state["unlocked"] = True
        st.rerun()
    elif entered:
        st.error("That code is not right.")
    st.stop()

# ── styling ───────────────────────────────────────────────────────────────
st.markdown(ui.CSS, unsafe_allow_html=True)


def chart(c, height=None):
    """Altair chart in the Foreman theme, full width."""
    st.altair_chart(c.properties(height=height) if height else c, width="stretch", theme=None)


# ── example cases: typical rows from the real dataset ────────────────────
CASES = example_cases()


@st.cache_data
def tool_life_model():
    """Fit the tool life model once: 120 tool lifetimes found in the data."""
    df = pd.read_csv("data/ai4i2020.csv")
    tools = rel.tool_lives(df)
    beta, eta = rel.weibull_fit(tools["life"], tools["failed"])
    km_t, km_s = rel.kaplan_meier(tools["life"], tools["failed"])
    return {"df": df, "tools": tools, "beta": beta, "eta": eta,
            "km_t": km_t, "km_s": km_s, "rates": rel.mode_rates(df),
            "co": rel.co_occurrence(df), "by_age": rel.failure_prob_by_wear(df, 20)}


LIFE = tool_life_model()

SLIDERS = {   # session key -> dataset column
    "q": "Type_encoded", "air": "Air temperature [K]",
    "proc": "Process temperature [K]", "rpm": "Rotational speed [rpm]",
    "tq": "Torque [Nm]", "wear": "Tool wear [min]",
}
CAST = {"q": int, "rpm": int, "wear": int}


def load_case():
    """Copy the chosen example into the sliders. Runs when the dropdown
    changes or Reset is pressed, so edits never leak between examples."""
    c = CASES[st.session_state["case"]]
    for key, col in SLIDERS.items():
        st.session_state[key] = CAST.get(key, float)(c[col])


if "case" not in st.session_state:
    st.session_state["case"] = "Power failure"
    load_case()

# ── header ────────────────────────────────────────────────────────────────
has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
REAL = rw.available()
if REAL:
    _S = rw.summaries()
    _sc = pd.DataFrame(_S["scania"]["results"]).set_index("model").loc[_S["scania"]["best_model"]]
    _iso = [b for b in _S["metro"]["baselines"] if b["model"] == "IsolationForest"][0]
    KPIS = [("76%", "lower maintenance cost than run-to-failure (AI4I)"),
            ("91%", "of failures caught at the cost-optimal alarm"),
            (f"{_sc['saving_vs_050_pct']:.0f}%", "cost cut on 16,000 real Scania trucks"),
            (f"{_iso['detected']}/4", "real metro air leaks detected (MetroPT-3)")]
else:
    KPIS = [("76%", "lower maintenance cost than run-to-failure"), ("91%", "of failures caught"),
            ("179 min", "best age to change the tool"), ("+62%", "line output with a standby machine")]
st.markdown(ui.hero(KPIS, "Claude" if has_key else "built-in writer"), unsafe_allow_html=True)

tab_one, tab_real, tab_batch, tab_rel, tab_dem, tab_line, tab_about = st.tabs(
    [":material/precision_manufacturing: Single cycle", ":material/verified: Real-world proof",
     ":material/table_view: Score a shift", ":material/monitoring: Reliability",
     ":material/inventory_2: Demand & spares", ":material/conveyor_belt: Production line",
     ":material/info: How it works"])


# ══════════════════════════════════════════════════════════════════════════
# SINGLE CYCLE
# ══════════════════════════════════════════════════════════════════════════
with tab_one:
    with st.sidebar:
        st.markdown("#### :material/sensors: Sensor readings")
        st.caption("Pick a real cycle from the data, then move any slider.")
        st.selectbox("Load an example", list(CASES.keys()), key="case",
                     on_change=load_case)
        c = CASES[st.session_state["case"]]

        q = st.select_slider("Product quality", options=[0, 1, 2],
                             format_func=lambda v: QUALITY[v], key="q")
        air = st.slider("Air temperature (K)", 295.0, 305.0, step=.1, key="air")
        proc = st.slider("Process temperature (K)", 305.0, 314.0, step=.1,
                         key="proc")
        rpm = st.slider("Rotational speed (rpm)", 1160, 2890, step=1, key="rpm")
        tq = st.slider("Torque (Nm)", 3.0, 77.0, step=.1, key="tq")
        wear = st.slider("Tool wear (min)", 0, 253, step=1, key="wear")

        edited = any(abs(float(st.session_state[k]) - float(c[col])) > 1e-6
                     for k, col in SLIDERS.items())
        if edited:
            st.caption("Edited from the example.")
            st.button("Reset to example", on_click=load_case, icon=":material/restart_alt:")

        st.divider()
        use_llm = st.toggle("Use Claude to write the order", value=has_key,
                            disabled=not has_key)
        st.caption("Everything on the page re-scores as you move a slider.")

    row = {
        "Type_encoded": q, "Air temperature [K]": air,
        "Process temperature [K]": proc, "Rotational speed [rpm]": rpm,
        "Torque [Nm]": tq, "Tool wear [min]": wear,
    }
    p = predict(row)
    risk, tier = p["risk"], p["tier"]
    alarm = load()["kb"]["policy"]["tiers"][1]["max_risk"]

    TONE = {"none": (ui.TEAL_D, "rgba(15,157,143,.12)", ":material/check_circle:"),
            "low":  ("#B45309", "rgba(217,119,6,.13)", ":material/schedule:"),
            "high": (ui.RED, "rgba(193,54,47,.12)", ":material/warning:")}
    fg, bg, _ico = TONE[tier["urgency"]]

    # ── top row: gauge, action, derived values ───────────────────────────
    g1, g2 = st.columns([1, 2.2], gap="medium")
    with g1:
        with st.container(border=True, key="card_1"):
            st.markdown(ui.gauge(risk, alarm), unsafe_allow_html=True)
            st.markdown(f'<div style="text-align:center;margin-top:-4px">'
                        f'<span class="fm-tier" style="color:{fg};background:{bg}">'
                        f'{tier["name"]}</span></div>', unsafe_allow_html=True)
    with g2:
        k1, k2, k3 = st.columns(3)
        k1.metric("Mechanical power", fmt(p["readings"]["Power [W]"], "W"),
                  help="Torque × angular speed. The power-failure rule fires outside 3,500–9,000 W.")
        k2.metric("Temp differential", fmt(p["readings"]["Temp_diff [K]"], "K"),
                  help="Process minus air temperature. Small gaps at low speed mean heat cannot leave.")
        surv = rel.conditional_survival(max(wear, 1), 10, LIFE["beta"], LIFE["eta"])
        k3.metric("Tool survives 10 more min", f"{surv:.0%}",
                  help="From the Weibull tool-life model fitted to 120 real tool lifetimes.")
        top = p["factors"][0]
        lead = (f"Biggest driver: <b>{html.escape(top['name'])}</b> at "
                f"<b>{fmt(top['value'], top['unit'])}</b>. ")
        if p["root_causes"]:
            rc0 = p["root_causes"][0]
            lead += f"Root cause: <b>{html.escape(rc0['kind'].lower())}</b> — {html.escape(rc0['text'])}."
        else:
            lead += "Every reading is inside its documented limits."
        st.markdown(f'<div class="fm-callout{" warn" if risk >= alarm else ""}" '
                    f'style="margin-top:12px">{lead}</div>', unsafe_allow_html=True)

    st.write("")

    # ── where + why ──────────────────────────────────────────────────────
    col_where, col_why = st.columns([1.25, 1], gap="medium")

    with col_where:
        with st.container(border=True, key="card_2"):
            st.markdown('<div class="fm-lab">Where to look</div>', unsafe_allow_html=True)
            st.markdown(schematic.render(component_mode(p), risk, alarm),
                        unsafe_allow_html=True)

            st.markdown('<div class="fm-lab" style="margin-top:.9rem">'
                        'Failure mode probability</div>', unsafe_allow_html=True)
            kb_modes = load()["kb"]["modes"]
            bars = []
            for code, prob in sorted(p["modes"].items(), key=lambda t: -t[1]):
                w = max(prob * 100, 1.2)
                col = (f"linear-gradient(90deg,{ui.AMBER},{ui.RED})" if prob >= .5
                       else "linear-gradient(90deg,#CBD5E1,#94A3B8)")
                bars.append(
                    f'<div class="fm-bar-row"><div class="fm-bar-name">'
                    f'{kb_modes[code]["label"]}</div>'
                    f'<div class="fm-bar-track"><div class="fm-bar-fill" '
                    f'style="width:{w:.1f}%;background:{col}"></div></div>'
                    f'<div class="fm-bar-val">{prob:.0%}</div></div>')
            st.markdown("".join(bars), unsafe_allow_html=True)

            ws = p["wear_state"]
            wear_txt = {"replace": (ui.RED, "inside the 200–240 min replacement window"),
                        "approaching": (ui.AMBER, "approaching the replacement window"),
                        "ok": (ui.TEAL, "within normal range")}[ws]
            st.markdown(
                f'<div class="fm-bar-row"><div class="fm-bar-name">Tool wear clock</div>'
                f'<div class="fm-bar-track"><div class="fm-bar-fill" '
                f'style="width:{min(wear/253*100,100):.1f}%;background:{wear_txt[0]}">'
                f'</div></div><div class="fm-bar-val">{wear:.0f} min</div></div>'
                f'<div class="fm-src">Tool wear is read from the clock, not predicted — '
                f'the dataset fires this mode at a random point in the window. '
                f'Currently {wear_txt[1]}. Tool life model: '
                f'<b>{surv:.0%}</b> chance this tool lasts another 10 minutes.</div>',
                unsafe_allow_html=True)

    with col_why:
        with st.container(border=True, key="card_3"):
            st.markdown('<div class="fm-lab">Why — what drove this</div>',
                        unsafe_allow_html=True)
            fac = p["factors"]
            span = max(abs(f["contribution"]) for f in fac) or 1
            rows = []
            for f in fac:
                pct = abs(f["contribution"]) / span * 50
                pos = f["contribution"] > 0
                colr = (f"linear-gradient(90deg,{ui.AMBER},{ui.RED})" if pos
                        else f"linear-gradient(270deg,{ui.TEAL},#5EEAD4)")
                style = (f"left:50%;width:{pct:.1f}%" if pos
                         else f"right:50%;width:{pct:.1f}%")
                val = fmt(f["value"], f["unit"])
                rows.append(
                    f'<div class="fm-bar-row"><div class="fm-bar-name">{f["name"]}</div>'
                    f'<div class="fm-bar-track" style="overflow:visible">'
                    f'<div style="position:absolute;left:50%;top:-3px;bottom:-3px;'
                    f'width:2px;background:#94A3B8;border-radius:2px"></div>'
                    f'<div class="fm-bar-fill" style="{style};background:{colr}"></div>'
                    f'</div><div class="fm-bar-val">{val}</div></div>')
            st.markdown("".join(rows), unsafe_allow_html=True)
            st.markdown(f'<div class="fm-src">Left of centre pushes toward healthy, '
                        f'right pushes toward failure. Method: {fac[0]["method"]}.</div>',
                        unsafe_allow_html=True)

            st.markdown('<div class="fm-lab" style="margin-top:.9rem">'
                        'Outside documented limits</div>', unsafe_allow_html=True)
            if p["envelope_flags"]:
                for f in p["envelope_flags"]:
                    st.markdown(f'<div class="fm-flag">{html.escape(f["text"])}</div>',
                                unsafe_allow_html=True)
            else:
                st.markdown('<div class="fm-src">No reading is outside a '
                            'documented operating limit.</div>',
                            unsafe_allow_html=True)

            st.markdown('<div class="fm-lab" style="margin-top:.9rem">Root cause</div>',
                        unsafe_allow_html=True)
            if p["root_causes"]:
                for c in p["root_causes"]:
                    tone = ui.BLUE if c["kind"] == "Operating setting" else ui.AMBER
                    st.markdown(
                        f'<div class="fm-rc" style="border-left-color:{tone}">'
                        f'<div class="fm-rc-k" style="color:{tone}">{c["kind"]} · {c["category"]}</div>'
                        f'{html.escape(c["text"])}.<br><b>{html.escape(c["adapt"])}</b></div>',
                        unsafe_allow_html=True)
            else:
                st.markdown('<div class="fm-src">None. Every reading is inside its '
                            'documented limits.</div>', unsafe_allow_html=True)

    st.write("")

    # ── work order + what-if ─────────────────────────────────────────────
    col_wo, col_fix = st.columns([1.35, 1], gap="medium")

    with col_wo:
        with st.spinner("Writing the work order…"):
            wo = write_work_order(p, use_llm=use_llm)
        origin = (f'Claude · {wo["model"]}' if wo["source"] == "claude" else "built-in writer")
        wo_no = f"WO-{abs(hash(tuple(round(v, 1) for v in row.values()))) % 90000 + 10000}"
        st.markdown(
            f'<div class="fm-ticket"><div class="fm-ticket-head"><b>WORK ORDER · {wo_no}</b>'
            f'<span>{html.escape(origin)}</span></div>'
            f'<div class="fm-ticket-stripe" style="background:{fg}"></div>'
            + to_html(wo["text"]) + '</div>', unsafe_allow_html=True)

        cited = ", ".join(e["code"] for e in wo["retrieved"]["entries"]) or "none"
        st.markdown(f'<div class="fm-src">Grounded in knowledge base entries: '
                    f'<b>{cited}</b> · every procedure and limit comes from those entries.</div>',
                    unsafe_allow_html=True)
        if wo.get("error"):
            st.caption(f"Claude call failed, fell back to the template — {wo['error']}")

        with st.expander("Show what the assistant was given", icon=":material/description:"):
            st.code(wo["prompt"], language=None, wrap_lines=True)

    with col_fix:
        with st.container(border=True, key="card_4"):
            st.markdown('<div class="fm-lab">What would clear it</div>',
                        unsafe_allow_html=True)
            fixes = wo["fixes"]
            if risk < .15:
                st.markdown('<div class="fm-callout">Nothing to clear. Risk is already under 15%.</div>',
                            unsafe_allow_html=True)
            elif fixes:
                for f in fixes[:3]:
                    st.markdown(
                        f'<div class="fm-rc" style="border-left-color:{ui.TEAL}">'
                        f'<b>{html.escape(f["name"])}</b> {fmt(f["from"], f["unit"])} → '
                        f'<b>{fmt(f["to"], f["unit"])}</b><br>'
                        f'risk {f["risk_from"]:.0%} → <b style="color:{ui.TEAL_D}">{f["risk_to"]:.0%}</b></div>',
                        unsafe_allow_html=True)
            else:
                st.markdown('<div class="fm-callout warn">No single operating change brings risk '
                            'under 15%. Inspection is required.</div>', unsafe_allow_html=True)

            st.markdown('<div class="fm-lab" style="margin-top:1rem">'
                        'Risk across the range</div>', unsafe_allow_html=True)
            sweep_on = st.selectbox(
                "Change one reading, keep the rest fixed",
                ["Torque [Nm]", "Rotational speed [rpm]", "Tool wear [min]"],
                format_func=lambda f: READING_LABELS[f])
            lo, hi = {"Torque [Nm]": (3.8, 76.6),
                      "Rotational speed [rpm]": (1168, 2886),
                      "Tool wear [min]": (0, 253)}[sweep_on]
            grid = np.linspace(lo, hi, 80)
            curve = what_if(row, sweep_on, grid)
            unit = sweep_on.split("[")[1].rstrip("]")
            xlab = f"{READING_LABELS[sweep_on]} ({unit})"
            cdf = pd.DataFrame({"x": [v for v, _ in curve], "risk": [r for _, r in curve]})
            area = alt.Chart(cdf).mark_area(
                line={"color": ui.TEAL, "strokeWidth": 2.5},
                color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                                   stops=[alt.GradientStop(color="rgba(15,157,143,0.02)", offset=0),
                                          alt.GradientStop(color="rgba(15,157,143,0.35)", offset=1)])
            ).encode(x=alt.X("x:Q", title=xlab), y=alt.Y("risk:Q", title="Failure risk",
                                                          axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                     tooltip=[alt.Tooltip("x:Q", title=READING_LABELS[sweep_on], format=".1f"),
                              alt.Tooltip("risk:Q", title="Risk", format=".0%")])
            thr = alt.Chart(pd.DataFrame({"y": [alarm]})).mark_rule(color=ui.RED, strokeDash=[5, 4]).encode(y="y:Q")
            now = alt.Chart(pd.DataFrame({"x": [row[sweep_on]], "risk": [risk]})).mark_point(
                size=140, filled=True, color=ui.NAVY, stroke="white", strokeWidth=2).encode(x="x:Q", y="risk:Q")
            chart(area + thr + now, 210)
            st.caption(f"Dot = now ({fmt(row[sweep_on], unit)}, risk {risk:.0%}). "
                       f"Dashed line = alarm threshold {alarm:.0%}.")


# ══════════════════════════════════════════════════════════════════════════
# REAL-WORLD PROOF
# ══════════════════════════════════════════════════════════════════════════
with tab_real:
    if not REAL:
        st.info("Run `bash realdata/run_all.sh` to create the real-data results.")
    else:
        S = rw.summaries()
        scm = pd.DataFrame(S["scania"]["results"]).set_index("model")
        best = S["scania"]["best_model"]
        phr = pd.DataFrame(S["phm"]["regression"])
        loco = phr[phr.split == "leave-one-cutter-out"].set_index("model")
        rnd = phr[phr.split == "random 5-fold"].set_index("model")
        iso = [b_ for b_ in S["metro"]["baselines"] if b_["model"] == "IsolationForest"][0]
        iso_ev = rw.metro_events("Isolation Forest")

        st.markdown(ui.section(
            "Real-world validation",
            "The same method, tested on three real machines",
            "AI4I is synthetic, so every claim was re-tested on public data from real assets: "
            "a truck fleet, a metro train and a CNC milling rig. Splits are grouped (by tool, by "
            "failure or the official test set) and every threshold is picked on training data only."),
            unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3, gap="medium")
        d1.markdown(ui.ds_card(
            "Scania trucks · air pressure system", f"−{scm.loc[best, 'saving_vs_050_pct']:.0f}%",
            f"maintenance cost vs the default 0.50 cut-off, on 16,000 unseen trucks "
            f"(95% CI {100*S['scania']['saving_ci'][0]:.0f}–{100*S['scania']['saving_ci'][1]:.0f}%)",
            f"76,000 trucks · Scania's own costs · 60–67% across 5 random seeds · on par with the 2016 challenge winner",
            "linear-gradient(135deg,#0B1F33,#0F766E)", "truck"), unsafe_allow_html=True)
        d2.markdown(ui.ds_card(
            "Metro do Porto · air compressor", f"{iso['detected']}/4",
            f"real air-leak failures caught, a median {abs(iso['median_lead_h'])*60:.0f} min after onset, "
            f"{iso_ev['false_alarms']} false alarms in 30 weeks",
            "1.5 M sensor readings · Feb–Aug 2020 · threshold set on the other failures",
            "linear-gradient(135deg,#1E1B4B,#2C6FAF)", "train"), unsafe_allow_html=True)
        d3.markdown(ui.ds_card(
            "PHM 2010 · CNC milling cutters",
            f"{loco.loc['XGBoost', 'rmse'] / rnd.loc['XGBoost', 'rmse']:.1f}×",
            f"how much a random split flatters the model: {rnd.loc['XGBoost', 'rmse']:.1f} µm "
            f"error vs {loco.loc['XGBoost', 'rmse']:.1f} µm on a tool it never saw",
            "945 cuts · 3 cutters run to wear · 50 kHz force, vibration, acoustic emission",
            "linear-gradient(135deg,#3B0764,#B45309)", "mill"), unsafe_allow_html=True)

        # ── Scania threshold explorer ────────────────────────────────────
        st.markdown(ui.section(
            "Scania APS · 16,000 trucks",
            "Move the alarm threshold and watch the bill change",
            "Each truck gets a failure score. Below the threshold it drives on; above it, it gets a "
            "workshop check. A missed failure costs 500, a check costs 10 (Scania's own numbers)."),
            unsafe_allow_html=True)
        sc1, sc2 = st.columns([1, 2.1], gap="medium")
        with sc1:
            with st.container(border=True, key="card_5"):
                mlabel = st.segmented_control("Model", ["XGBoost", "Random forest", "Logistic regression"],
                                              default="XGBoost", key="sc_model") or "XGBoost"
                col = {"XGBoost": "p_xgb", "Random forest": "p_rf", "Logistic regression": "p_lr"}[mlabel]
                mkey = {"XGBoost": "XGBoost", "Random forest": "RandomForest",
                        "Logistic regression": "LogReg"}[mlabel]
                c_fn = st.select_slider("Cost of a missed failure (a check = 10)",
                                        options=[50, 100, 200, 500, 1000, 2000], value=500, key="sc_cfn")
                t_train = float(scm.loc[mkey, "t_chosen_on_train"])
                t = st.slider("Alarm threshold", 0.005, 0.95, value=0.5, step=0.005, format="%.3f",
                              key="sc_t")
                if st.button("Use the threshold picked on training data", icon=":material/auto_fix_high:"):
                    st.session_state["sc_t"] = t_train
                    st.rerun()
        sd = rw.scania_scores()
        y_, p_ = sd["y"].to_numpy(), sd[col].to_numpy()
        tp, fp, fn, tn = rw.confusion(y_, p_, t)
        cost = fn * c_fn + fp * 10
        tp5, fp5, fn5, tn5 = rw.confusion(y_, p_, 0.5)
        cost5 = fn5 * c_fn + fp5 * 10
        curve = rw.scania_curve(col, c_fn, 10)
        tbest = float(curve.loc[curve.cost.idxmin(), "threshold"])
        with sc2:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total cost", f"{cost:,.0f}", f"{cost - cost5:+,.0f} vs 0.50" if cost != cost5 else None,
                      delta_color="inverse")
            m2.metric("Failures caught", f"{tp}/{tp + fn}", f"{tp / (tp + fn):.1%}", delta_color="off")
            m3.metric("Missed failures", f"{fn}", help="Each one costs the 'missed failure' amount")
            m4.metric("Workshop checks", f"{tp + fp:,}", f"{fp:,} unneeded", delta_color="off")
            base_ = alt.Chart(curve).encode(x=alt.X("threshold:Q", title="Alarm threshold (square-root scale)",
                                                     scale=alt.Scale(type="sqrt", domain=[0, 1]),
                                                     axis=alt.Axis(values=[0, .01, .03, .1, .2, .3, .5, .75, 1],
                                                                   format="~g")))
            line = base_.mark_line(color=ui.TEAL, strokeWidth=3).encode(
                y=alt.Y("cost:Q", title="Total cost", axis=alt.Axis(format=",.0f")),
                tooltip=[alt.Tooltip("threshold:Q", format=".3f"), alt.Tooltip("cost:Q", format=",.0f"),
                         alt.Tooltip("recall:Q", format=".1%", title="caught")])
            marks = pd.DataFrame({"t": [0.5, t_train, t], "lab": ["default 0.50", "picked on training", "you"],
                                  "c": [ui.GREY, ui.AMBER, ui.NAVY]})
            rules = alt.Chart(marks).mark_rule(strokeDash=[4, 4], strokeWidth=1.6).encode(
                x="t:Q", color=alt.Color("lab:N", scale=alt.Scale(domain=list(marks.lab), range=list(marks.c)),
                                         legend=alt.Legend(title=None)))
            you = alt.Chart(pd.DataFrame({"t": [t], "c": [cost]})).mark_point(
                size=180, filled=True, color=ui.NAVY, stroke="white", strokeWidth=2).encode(x="t:Q", y="c:Q")
            chart(line + rules + you, 260)
        st.markdown(f'<div class="fm-callout">With a missed failure at {c_fn} and a check at 10, the cheapest '
                    f'threshold on the test trucks is <b>{tbest:.3f}</b>. The one picked on training data only '
                    f'was <b>{t_train:.3f}</b> and cost <b>{scm.loc[mkey, "cost_at_opt"]:,.0f}</b> at the real '
                    f'500:10 costs, against <b>{scm.loc[mkey, "cost_at_050"]:,.0f}</b> at 0.50. Across five '
                    f'random seeds XGBoost lands between 8,050 and 10,610, level with the 2016 challenge '
                    f'winner (9,920).</div>', unsafe_allow_html=True)

        # ── MetroPT-3 timeline ───────────────────────────────────────────
        st.markdown(ui.section(
            "MetroPT-3 · Metro do Porto",
            "Would we have caught the air leaks?",
            "Four documented air-leak failures in seven months of compressor data. Each detector's "
            "threshold for a failure was set using only the other three."), unsafe_allow_html=True)
        mt1, mt2 = st.columns([1, 2.1], gap="medium")
        with mt1:
            with st.container(border=True, key="card_6"):
                det = st.radio("Detector", ["Isolation Forest", "XGBoost (supervised)",
                                            "Rule: compressor loaded 30+ min"], key="mt_det")
                fsel = st.segmented_control("Zoom to failure", [1, 2, 3, 4], default=4,
                                            format_func=lambda v: f"#{v}", key="mt_f") or 4
                ev = rw.metro_events(det)
                e = ev["events"]
                st.metric("Failures caught", f"{int(e.detected.sum())}/4")
                st.metric("False alarms", f"{ev['fa_per_week']:.1f} a week",
                          f"{ev['false_alarms']} in 30 weeks", delta_color="off")
                st.caption("Supervised XGBoost learns from only three failures at a time, so it "
                           "misses the fourth; detectors trained on normal running do better.")
        md, mf = rw.metro()
        r_ = mf.iloc[fsel - 1]
        win = (md.time >= r_.start - pd.Timedelta("36h")) & (md.time <= r_.end + pd.Timedelta("12h"))
        z = md[win].copy()
        z["score"] = ev["score"][win.to_numpy()]
        z["thr"] = ev["thr"][win.to_numpy()]
        with mt2:
            row_ = e.iloc[fsel - 1]
            chips = (ui.chip("&#10003; caught", "good") if row_.detected else ui.chip("&#10007; missed", "bad"))
            if row_.detected:
                dm = row_.delay_min
                chips += " " + ui.chip(f"{abs(dm):.0f} min {'after' if dm >= 0 else 'before'} the failure began",
                                       "warn" if dm >= 0 else "good")
            st.markdown(f"<div class='fm-stat'>{ui.chip(f'Failure #{fsel} · {r_.start:%d %b %Y %H:%M}')} "
                        f"{chips}</div>", unsafe_allow_html=True)
            band = alt.Chart(pd.DataFrame({"a": [r_.start], "b": [r_.end]})).mark_rect(
                color=ui.RED, opacity=.12).encode(x="a:T", x2="b:T")
            sc_line = alt.Chart(z).mark_line(color=ui.BLUE, strokeWidth=2).encode(
                x=alt.X("time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelAngle=0, tickCount=6)),
                y=alt.Y("score:Q", title="Detector score"),
                tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("score:Q", format=".3f")])
            thr_l = alt.Chart(z).mark_line(color=ui.RED, strokeDash=[5, 4], strokeWidth=1.5).encode(
                x="time:T", y="thr:Q")
            chart(band + sc_line + thr_l, 220)
            xax = alt.X("time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelAngle=0, tickCount=6))
            oil = alt.Chart(z).mark_line(color=ui.AMBER, strokeWidth=1.6).encode(
                x=xax, y=alt.Y("oil_temp:Q", title="Oil temp (°C)", scale=alt.Scale(zero=False),
                               axis=alt.Axis(titleColor=ui.AMBER)),
                tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("oil_temp:Q", format=".1f")])
            cur = alt.Chart(z).mark_line(color=ui.TEAL, strokeWidth=1.6, opacity=.85).encode(
                x=xax, y=alt.Y("motor_current:Q", title="Motor current (A)", axis=alt.Axis(titleColor=ui.TEAL)),
                tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("motor_current:Q", format=".2f")])
            sensor = alt.layer(band, oil, cur).resolve_scale(y="independent")
            chart(sensor, 150)
            st.caption("Red band = the failure as reported. Dashed line = the threshold this detector "
                       "learned from the other failures. Below: the raw signals the operator would see.")

        # ── PHM 2010 wear explorer ───────────────────────────────────────
        st.markdown(ui.section(
            "PHM 2010 · CNC milling cutters",
            "Honest testing versus the flattering kind",
            "Wear predicted for a cutter the model never saw, next to what a random split (cuts of "
            "the same tool in both training and test) would show you."), unsafe_allow_html=True)
        ph1, ph2 = st.columns([1, 2.1], gap="medium")
        with ph1:
            with st.container(border=True, key="card_7"):
                cut_sel = st.segmented_control("Cutter", [1, 4, 6], default=6, format_func=lambda v: f"c{v}",
                                               key="ph_c") or 6
                leaky = st.toggle("Show the random-split prediction (leaky)", value=True, key="ph_leak")
                limit = st.slider("Replace the tool at wear (µm)", 120, 165, 150, 15, key="ph_lim")
                margin = st.slider("Safety margin (µm)", 0, 40, 25, 5, key="ph_m",
                                   help="Change the tool when predicted wear is within this margin of the "
                                        "limit. The study learns it from the other cutters (18–30 µm).")
        pol = rw.phm_policy(cut_sel, limit, margin)
        pdat = rw.phm()
        pc = pdat[pdat.cutter == cut_sel]
        with ph2:
            m1, m2, m3 = st.columns(3)
            m1.metric("Tool actually worn at", f"cut {pol['life']}")
            m2.metric("Model says change at", f"cut {pol['change']}",
                      f"{pol['worn_cuts']} worn cuts" if pol["worn_cuts"] else
                      f"{pol['used']:.0f}% of life used",
                      delta_color="inverse" if pol["worn_cuts"] else "normal")
            m3.metric("Fixed interval says", f"cut {pol['fixed']}",
                      f"{pol['fixed_worn']} worn cuts" if pol["fixed_worn"] else
                      f"{pol['fixed_used']:.0f}% of life used",
                      delta_color="inverse" if pol["fixed_worn"] else "normal")
            series = ["vb", "pred_loco"] + (["pred_random"] if leaky else [])
            names = {"vb": "Measured wear", "pred_loco": "Predicted, unseen tool (honest)",
                     "pred_random": "Predicted, random split (leaky)"}
            long = pc.melt(id_vars="cut", value_vars=series, var_name="s", value_name="wear")
            long["s"] = long["s"].map(names)
            lines = alt.Chart(long).mark_line(strokeWidth=2.4).encode(
                x=alt.X("cut:Q", title="Cut number"), y=alt.Y("wear:Q", title="Max flank wear (µm)"),
                color=alt.Color("s:N", scale=alt.Scale(domain=list(names.values()),
                                                        range=[ui.INK, ui.TEAL, "#C084FC"]),
                                legend=alt.Legend(title=None)),
                strokeDash=alt.condition(alt.datum.s == names["pred_random"], alt.value([5, 3]), alt.value([1, 0])),
                tooltip=["cut:Q", "s:N", alt.Tooltip("wear:Q", format=".1f")])
            lim_l = alt.Chart(pd.DataFrame({"y": [limit]})).mark_rule(color=ui.RED, strokeDash=[5, 4]).encode(y="y:Q")
            chg = alt.Chart(pd.DataFrame({"x": [pol["change"]]})).mark_rule(color=ui.TEAL, strokeWidth=2).encode(x="x:Q")
            chart(lines + lim_l + chg, 270)
            r_l = phr[(phr.model == "XGBoost") & (phr.split == f"LOCO test c{cut_sel}")].iloc[0]
            st.caption(f"Error on c{cut_sel} when it was never seen: RMSE {r_l.rmse:.1f} µm. Random split over "
                       f"all cutters: {rnd.loc['XGBoost', 'rmse']:.1f} µm. Red dashed = wear limit; teal = when "
                       "the model says change the tool.")

        # ── what it means ────────────────────────────────────────────────
        st.markdown(ui.section("What the real data says", "Four findings that hold up"), unsafe_allow_html=True)
        f1, f2, f3, f4 = st.columns(4, gap="medium")
        cards = [
            ("Leakage is huge", f"A random split made the wear model look "
             f"{loco.loc['XGBoost', 'rmse'] / rnd.loc['XGBoost', 'rmse']:.1f}× better. On AI4I the failure-type "
             "columns push PR-AUC to 0.98."),
            ("Thresholds pay", "Picking the alarm threshold from the real costs cut Scania's bill by two thirds, "
             "and more the costlier a miss is."),
            ("Physics wins", "The top signals are physical: compressor venting and starts, force and "
             "vibration (99% of the wear model's attention)."),
            ("Few failures? Go unsupervised", "With 4 failures, anomaly detection beat supervised learning. "
             "No model gave hours of warning, and we say so."),
        ]
        for colw, (h_, t_) in zip([f1, f2, f3, f4], cards):
            colw.markdown(f"<div class='fm-card'><div class='fm-h' style='font-size:1.02rem'>{h_}</div>"
                          f"<div class='fm-p'>{t_}</div></div>", unsafe_allow_html=True)
        st.caption("Data: Scania APS (UCI #421, GPL v3), MetroPT-3 (UCI #791, CC BY 4.0), PHM 2010 data "
                   "challenge (PHM Society). Code and full results: realdata/ in the GitHub repository.")


# ══════════════════════════════════════════════════════════════════════════
# BATCH
# ══════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("Upload a CSV of cycles and get a worklist ranked by risk, the root "
                "cause behind each alarm, and a check that the data still looks like "
                "what the model learned from. Needs the six sensor columns; the AI4I "
                "file works as-is.")
    up = st.file_uploader("CSV", type="csv", label_visibility="collapsed")
    use_sample = st.toggle("Or use the AI4I 2020 dataset (10,000 cycles)", key="use_sample")

    if up or use_sample:
        bdf = pd.read_csv(up) if up else pd.read_csv("data/ai4i2020.csv")
        if "Type" in bdf.columns and "Type_encoded" not in bdf.columns:
            bdf["Type_encoded"] = bdf["Type"].map({"L": 0, "M": 1, "H": 2})

        need = plant.BASE
        missing = [c for c in need if c not in bdf.columns]

        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            bdf = bdf.dropna(subset=need).head(50000)
            sc = score_many(bdf)
            labels = load()["kb"]["modes"]
            res = pd.DataFrame({
                "Row": np.arange(1, len(sc) + 1),
                "Risk": sc["risk"],
                "Action": sc["tier"],
                "Likely mode": [labels[m]["label"] if isinstance(m, str) else "—"
                                for m in sc["top_mode"]],
                "Root cause": [", ".join(plant.SHORT[k] for k in rc.split(", "))
                               if rc else "—" for rc in sc["root_cause"]],
                "Torque": sc["Torque [Nm]"],
                "Speed": sc["Rotational speed [rpm]"],
                "Tool wear": sc["Tool wear [min]"],
            }).sort_values("Risk", ascending=False)

            a, b, c2, d2 = st.columns(4)
            a.metric("Cycles scored", f"{len(res):,}")
            b.metric("Need attention this shift",
                     int((res["Action"] == "Intervene this shift").sum()))
            c2.metric("Inspect at changeover",
                      int((res["Action"] == "Inspect at changeover").sum()))
            drift = plant.drift_report(load()["train"][plant.BASE], bdf[need].astype(float))
            verdict = plant.drift_verdict(drift)
            d2.metric("Data drift", verdict.split(":")[0])

            st.dataframe(
                res.head(500).style.format({"Risk": "{:.1%}", "Torque": "{:.1f}",
                                            "Speed": "{:.0f}", "Tool wear": "{:.0f}"}),
                width="stretch", height=380, hide_index=True)
            if len(res) > 500:
                st.caption(f"Showing the 500 highest-risk of {len(res):,} cycles.")

            r1, r2 = st.columns([1.1, 1])
            with r1:
                st.markdown('<div class="fm-lab">Root causes behind the alarms</div>',
                            unsafe_allow_html=True)
                alarm = load()["kb"]["policy"]["tiers"][1]["max_risk"]
                keys = [k for rc in sc.loc[sc["risk"] >= alarm, "root_cause"]
                        for k in (rc.split(", ") if rc else ["none"])]
                if keys:
                    cnt = pd.Series(keys).value_counts()
                    names = {**plant.SHORT, "none": "No limit broken yet"}
                    kinds = {k: plant.CAUSES[k][1] for k in plant.CAUSES}
                    kinds["none"] = "—"
                    t = pd.DataFrame({"Cause": [names[k] for k in cnt.index],
                                      "Type": [kinds[k] for k in cnt.index],
                                      "Alarms": cnt.values})
                    t["Share"] = t["Alarms"] / t["Alarms"].sum()
                    chart(alt.Chart(t).mark_bar(cornerRadiusEnd=5, height=18).encode(
                        y=alt.Y("Cause:N", sort="-x", title=None),
                        x=alt.X("Alarms:Q", title="Alarms"),
                        color=alt.Color("Type:N", scale=alt.Scale(
                            domain=["Operating setting", "Component condition", "—"],
                            range=[ui.BLUE, ui.AMBER, "#CBD5E1"]), legend=alt.Legend(title=None)),
                        tooltip=["Cause:N", "Type:N", "Alarms:Q", alt.Tooltip("Share:Q", format=".0%")]), 260)
                    setting = t.loc[t["Type"] == "Operating setting", "Alarms"].sum() / t["Alarms"].sum()
                    st.caption(f"{setting:.0%} of alarm causes are operating settings that "
                               "should have been changed, not worn parts.")
                else:
                    st.caption("No alarms in this data.")
            with r2:
                st.markdown('<div class="fm-lab">Does this data look like the training data?</div>',
                            unsafe_allow_html=True)
                dv = drift.copy()
                dv["reading"] = [READING_LABELS[c] for c in dv["reading"]]
                st.dataframe(dv.rename(columns={"reading": "Reading", "psi": "PSI", "state": "State"})
                             .style.format({"PSI": "{:.3f}"}), width="stretch", hide_index=True)
                st.caption(verdict + " PSI under 0.1 is stable, 0.1 to 0.25 a moderate "
                           "shift, above 0.25 a major one.")


# ══════════════════════════════════════════════════════════════════════════
# RELIABILITY
# ══════════════════════════════════════════════════════════════════════════
with tab_rel:
    B, E = LIFE["beta"], LIFE["eta"]
    tools = LIFE["tools"]
    oc = tools["outcome"].value_counts()
    st.markdown("The rows are in production order and tool wear resets at every "
                "tool change, so the data holds **120 real tool lifetimes**: "
                f"{oc.get('failed', 0)} ended in failure, {oc.get('planned change', 0)} "
                "were changed before failing, and 1 is still running.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Weibull shape β", f"{B:.1f}", help="Above 1 means wear-out: risk rises with age")
    m2.metric("B10 life", f"{rel.b_life(0.10, B, E):.0f} min", help="10% of tools have failed by this age")
    m3.metric("Mean tool life", f"{rel.mean_life(B, E):.0f} min")
    cp = st.session_state.get("rel_cp", 1500)
    ar = rel.age_replacement(B, E, cp, 12000)
    m4.metric("Best age to change", f"{ar['T_opt']:.0f} min")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, key="card_8"):
            st.markdown('<div class="fm-lab">Tool survival curve</div>', unsafe_allow_html=True)
            x = np.arange(150, 261, 1.0)
            km = np.interp(x, LIFE["km_t"], LIFE["km_s"], right=0)
            sv = pd.DataFrame({"age": np.r_[x, x], "s": np.r_[km, rel.R(x, B, E)],
                               "curve": ["Observed (Kaplan-Meier)"] * len(x) + ["Weibull fit"] * len(x)})
            chart(alt.Chart(sv).mark_line(strokeWidth=2.6, interpolate="step-after").encode(
                x=alt.X("age:Q", title="Tool age (wear minutes)"),
                y=alt.Y("s:Q", title="Chance still working", axis=alt.Axis(format="%")),
                color=alt.Color("curve:N", scale=alt.Scale(range=[ui.NAVY, ui.TEAL]), legend=alt.Legend(title=None)),
                strokeDash=alt.condition(alt.datum.curve == "Weibull fit", alt.value([6, 3]), alt.value([1, 0])),
                tooltip=["curve:N", "age:Q", alt.Tooltip("s:Q", format=".1%")]), 260)
    with c2:
        with st.container(border=True, key="card_9"):
            st.markdown('<div class="fm-lab">Chance of failure per cycle by tool age</div>',
                        unsafe_allow_html=True)
            by = LIFE["by_age"]
            bdf = pd.DataFrame({"band": by.index.astype(int), "p": by["Machine failure"].values})
            chart(alt.Chart(bdf).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("band:O", title="Tool age, start of 20-minute band (min)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("p:Q", title="Failure chance per cycle", axis=alt.Axis(format="%")),
                color=alt.Color("p:Q", scale=alt.Scale(range=["#99F6E4", ui.RED]), legend=None),
                tooltip=[alt.Tooltip("band:O", title="from (min)"), alt.Tooltip("p:Q", format=".2%")]), 260)

    st.markdown('<div class="fm-lab" style="margin-top:.6rem">When to change the tool</div>',
                unsafe_allow_html=True)
    a1, a2 = st.columns([1, 1.6])
    with a1:
        st.slider("Cost of a planned tool change ($)", 100, 5000, 1500, 100, key="rel_cp")
        st.caption("A failure is priced at \\$12,000, as in the cost model.")
        rtf = rel.age_replacement(B, E, cp, 12000, grid=np.array([400.0]))
        st.markdown(f"Change at **{ar['T_opt']:.0f} min**: only "
                    f"**{ar['p_fail_opt']:.1%}** of tools fail first, and cost per minute "
                    f"of tool use drops from **\\${rtf['cost_opt']:.2f}** (run to failure) "
                    f"to **\\${ar['cost_opt']:.2f}**.")
        age = st.slider("Check a tool at age (min)", 0, 250, 200, 5, key="rel_age")
        st.markdown(f"Chance it lasts another 10 min: "
                    f"**{rel.conditional_survival(max(age, 1), 10, B, E):.0%}**; "
                    f"another 20 min: **{rel.conditional_survival(max(age, 1), 20, B, E):.0%}**")
    with a2:
        cr = pd.DataFrame({"age": ar["grid"], "cost": ar["cost_rate"]})
        cline = alt.Chart(cr).mark_line(color=ui.TEAL, strokeWidth=3).encode(
            x=alt.X("age:Q", title="Planned change age (minutes)"),
            y=alt.Y("cost:Q", title="$ per minute of tool use", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("age:Q", format=".0f"), alt.Tooltip("cost:Q", format="$.2f")])
        opt = alt.Chart(pd.DataFrame({"age": [ar["T_opt"]], "cost": [ar["cost_opt"]]})).mark_point(
            size=200, filled=True, color=ui.RED, stroke="white", strokeWidth=2).encode(x="age:Q", y="cost:Q")
        otext = alt.Chart(pd.DataFrame({"age": [ar["T_opt"]], "cost": [ar["cost_opt"]],
                                        "t": [f"best: {ar['T_opt']:.0f} min"]})).mark_text(
            dy=-16, fontWeight="bold", color=ui.RED).encode(x="age:Q", y="cost:Q", text="t:N")
        chart(cline + opt + otext, 260)

    st.markdown('<div class="fm-lab" style="margin-top:.6rem">Reliability block diagram</div>',
                unsafe_allow_html=True)
    mission = st.slider("Mission length (cycles)", 1, 50, 10, key="rel_mission")
    bd = rel.block_diagram(LIFE["rates"], mission)
    blocks = []
    for bk in bd["blocks"]:
        weak = bk["component"] == bd["weakest"]
        blocks.append(
            f'<div style="flex:1;border:1.6px solid {"#C1362F" if weak else "#2C6FAF"};'
            f'background:{"rgba(194,87,24,.10)" if weak else "rgba(44,111,175,.07)"};'
            f'border-radius:5px;padding:10px 6px;text-align:center">'
            f'<div style="font-weight:700;font-size:.85rem">{bk["component"]}</div>'
            f'<div style="font-family:ui-monospace,monospace;font-size:.8rem;margin-top:6px">'
            f'R = {bk["R"]:.3f}</div><div style="font-size:.7rem;opacity:.7">{bk["mode"]}</div></div>')
    st.markdown('<div style="display:flex;align-items:center;gap:8px">'
                + '<div style="opacity:.6">→</div>'.join(blocks) + '</div>'
                + '<div style="height:.8rem"></div>', unsafe_allow_html=True)
    st.markdown(f"Series system: the machine runs only if every block works. "
                f"**R(system, {mission} cycles) = {bd['R_system']:.3f}**. Weakest block: "
                f"**{bd['weakest']}**.")

    st.markdown('<div class="fm-lab" style="margin-top:.6rem">How failures depend on each other</div>',
                unsafe_allow_html=True)
    d1, d2 = st.columns([1.2, 1])
    with d1:
        co = LIFE["co"].copy()
        co.index = [rel.MODE_LABEL[m] for m in co.index]
        co.columns = [m for m in co.columns]
        st.dataframe(co.style.format("{:.0%}"), width="stretch")
        st.caption("Row = failure that happened; column = chance the other failure "
                   "happened on the same cycle.")
    with d2:
        st.markdown("**Shared readings couple the parts**")
        for m in ["TWF", "OSF", "PWF", "HDF"]:
            st.markdown(f"- {rel.COMPONENT[m]}: {', '.join(rel.DRIVERS[m])}")
        st.caption("Torque links the spindle and the drive; tool wear links the "
                   "cutting tool and the spindle; speed links the drive and cooling.")


# ══════════════════════════════════════════════════════════════════════════
# DEMAND & SPARES
# ══════════════════════════════════════════════════════════════════════════
BEST_AGE = int(round(rel.age_replacement(LIFE["beta"], LIFE["eta"], 1500, 12000)["T_opt"]))
MIXES = {"As in the data (60% L, 30% M, 10% H)": None,
         "More L grade (80 / 15 / 5)": (80, 15, 5),
         "More H grade (30 / 40 / 30)": (30, 40, 30)}


@st.cache_data
def run_scenario(load_pct, speed_pct, mix, ambient_k, gap_k, change_age, cycles):
    """Re-run the 10,000 real cycles as they would look under a changed way
    of working, then count failures, alarms, cost and drift."""
    base = plant.prepare(LIFE["df"])
    xs = plant.apply_scenario(base, load_pct, speed_pct, mix, ambient_k, gap_k, change_age)
    s = plant.scenario_summary(xs, score_many(xs)["risk"].to_numpy(),
                               LIFE["beta"], LIFE["eta"], cycles_per_year=cycles)
    drift = plant.drift_report(load()["train"][plant.BASE], xs)
    mean_step = base["Type_encoded"].map(plant.WEAR_STEP).mean()
    life = change_age or rel.mean_life(LIFE["beta"], LIFE["eta"])
    spares = plant.spare_parts(s["by_mode"], cycles / (life / mean_step))
    return s, drift, spares


with tab_dem:
    st.markdown("What happens when the way the machine is used changes? Each setting "
                "below re-runs the 10,000 real cycles as they would look under the change. "
                "Failures come from the dataset's documented failure rules; alarms come "
                "from the trained model, so you can see whether it still catches them.")
    s1, s2 = st.columns([1, 2.1])
    with s1:
        cycles = st.slider("Demand (cycles a year)", 5000, 20000, 10000, 1000, key="dm_cycles")
        load_pct = st.slider("Load (torque) change (%)", -20, 30, 0, 5, key="dm_load")
        speed_pct = st.slider("Speed change (%)", -15, 15, 0, 5, key="dm_speed")
        mix = MIXES[st.selectbox("Product mix", list(MIXES), key="dm_mix")]
        ambient = st.slider("Hotter shop: air temperature (+K)", 0.0, 5.0, 0.0, 0.5, key="dm_air")
        gap = st.slider("Cooling keeps up less: gap change (K)", -2.0, 0.0, 0.0, 0.5, key="dm_gap")
        change = st.toggle(f"Change tools at {BEST_AGE} min", key="dm_change")
    S0, _, sp0 = run_scenario(0, 0, None, 0.0, 0.0, None, cycles)
    S1, drift, sp1 = run_scenario(load_pct, speed_pct, mix, ambient, gap,
                                  BEST_AGE if change else None, cycles)
    with s2:
        m1, m2, m3, m4 = st.columns(4)
        df_ = S1["failures"] - S0["failures"]
        dc_ = S1["predictive_cost"] - S0["predictive_cost"]
        m1.metric("Failures a year", f"{S1['failures']:,.0f}",
                  f"{df_:+,.0f} vs today" if abs(df_) >= 1 else None, delta_color="inverse")
        m2.metric("Caught by model", f"{S1['recall']:.0%}")
        m3.metric("Cost, run to failure", f"${S1['reactive_cost'] / 1e6:,.2f}M")
        m4.metric("Cost, predictive", f"${S1['predictive_cost'] / 1e6:,.2f}M",
                  f"{'+' if dc_ >= 0 else '-'}${abs(dc_) / 1e6:,.2f}M vs today"
                  if abs(dc_) >= 5000 else None, delta_color="inverse")
        bm = pd.DataFrame({"Today": S0["by_mode"], "This scenario": S1["by_mode"]})
        bm.index = [rel.MODE_LABEL[m] for m in bm.index]
        # Horizontal bars keep the mode names readable. In a horizontal
        # chart x_label names the category axis and y_label the value axis.
        bml = bm.reset_index(names="mode").melt(id_vars="mode", var_name="when", value_name="n")
        chart(alt.Chart(bml).mark_bar(cornerRadiusEnd=4, height=14).encode(
            y=alt.Y("mode:N", title=None), yOffset="when:N",
            x=alt.X("n:Q", title="Expected failures a year"),
            color=alt.Color("when:N", scale=alt.Scale(domain=["Today", "This scenario"],
                                                       range=["#CBD5E1", ui.RED]), legend=alt.Legend(title=None)),
            tooltip=["mode:N", "when:N", alt.Tooltip("n:Q", format=",.0f")]), 260)
        verdict = plant.drift_verdict(drift)
        worst = drift.loc[drift["psi"].idxmax()]
        (st.error if worst["psi"] >= .25 else st.warning if worst["psi"] >= .1 else st.success)(
            f"**Drift check.** {verdict} Largest shift: {READING_LABELS[worst['reading']]} "
            f"(PSI {worst['psi']:.2f}).")
    st.caption("Costs: \\$12,000 per missed failure, \\$1,500 per planned fix, \\$400 per "
               "false alarm, as in the cost model. A cycle can fail in more than one mode.")

    st.markdown('<div class="fm-lab" style="margin-top:.8rem">Spare parts to keep in stock '
                '(Pareto / ABC)</div>', unsafe_allow_html=True)
    a_share = sp1.loc[sp1["class"] == "A", "share"].sum()
    st.markdown(f"**{(sp1['class'] == 'A').sum()} of {len(sp1)} parts** (class A) carry "
                f"**{a_share:.0%}** of the yearly spend on spares. These are the critical "
                "few to stock and track closely; class C can be ordered as needed.")
    show = sp1[["class", "part", "annual_qty", "unit_cost", "annual_value", "share",
                "lead_days", "reorder_point"]].rename(columns={
        "class": "Class", "part": "Part", "annual_qty": "Used a year", "unit_cost": "Unit cost",
        "annual_value": "Spend a year", "share": "Share", "lead_days": "Lead time (days)",
        "reorder_point": "Reorder at"})
    st.dataframe(show.style.format({"Used a year": "{:.1f}", "Unit cost": "${:,.0f}",
                                    "Spend a year": "${:,.0f}", "Share": "{:.0%}"}),
                 width="stretch", hide_index=True)
    st.caption("Use per year comes from the predicted failures by mode and the planned tool "
               "changes. Reorder at = stock level that covers lead-time demand 95% of the "
               "time. Part prices, lead times and parts per repair are assumptions.")


# ══════════════════════════════════════════════════════════════════════════
# PRODUCTION LINE
# ══════════════════════════════════════════════════════════════════════════
@st.cache_data
def line_study():
    base = plant.prepare(LIFE["df"])
    plans, detail = plant.line_plans(base, LIFE["beta"], LIFE["eta"], reps=6)
    stations = plant.station_profiles(base, LIFE["beta"], LIFE["eta"])
    stations_tc = plant.station_profiles(base, LIFE["beta"], LIFE["eta"], change_age=BEST_AGE)
    return plans, detail["Run to failure (today)"]["stats"], stations, stations_tc


@st.cache_data
def line_custom(predictive, tool_change, buffer, standby, repair):
    plans, _, stations, stations_tc = line_study()
    return plant.simulate_line(stations_tc if tool_change else stations, buffer=buffer,
                               recall=0.912 if predictive else 0.0,
                               false_alarm=(73 / 2000) / plant.PARTS_PER_RUN if predictive else 0.0,
                               standby=standby, repair_unplanned=repair, reps=6)


with tab_line:
    plans, stats0, stations, stations_tc = line_study()
    st.markdown("A four-station line in series, with a buffer of 5 parts between stations. "
                "Each station runs one quarter of the real cycles, split by torque, so it "
                "inherits a measured failure rate. A failure stops the station for 2 hours; "
                "a failure the model catches early becomes a 30-minute planned stop.")
    t1, t2 = st.columns([1, 1.25])
    with t1:
        st.markdown('<div class="fm-lab">Stations</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{
            "Station": s_["name"], "Torque": s_["torque_range"],
            "Cycle (min)": s_["cycle_min"], "Failure chance per run": s_["p_fail_cycle"]}
            for s_ in stations]).style.format({"Failure chance per run": "{:.2%}",
                                               "Cycle (min)": "{:.1f}"}),
            width="stretch", hide_index=True)
        neck = plans.loc[0, "bottleneck"]
        st.markdown(f"Bottleneck today: **{neck}**. It is busy or under repair more of the "
                    "time than any other station, so every station after it waits for parts.")
    with t2:
        st.markdown('<div class="fm-lab">Where time goes today</div>', unsafe_allow_html=True)
        ut = stats0.set_index("station")[["busy", "down", "starved", "blocked"]] * 100
        ut.columns = ["Working", "Down", "Starved", "Blocked"]
        utl = ut.reset_index().melt(id_vars="station", var_name="state", value_name="pct")
        utl["ord"] = utl["state"].map({"Working": 0, "Down": 1, "Starved": 2, "Blocked": 3})
        chart(alt.Chart(utl).mark_bar(height=26).encode(
            y=alt.Y("station:N", title=None), x=alt.X("pct:Q", title="Share of time (%)", stack="normalize",
                                                       axis=alt.Axis(format="%")),
            color=alt.Color("state:N", scale=alt.Scale(domain=["Working", "Down", "Starved", "Blocked"],
                                                        range=[ui.TEAL, ui.RED, "#CBD5E1", ui.AMBER]),
                            legend=alt.Legend(title=None)),
            order=alt.Order("ord:Q"),
            tooltip=["station:N", "state:N", alt.Tooltip("pct:Q", format=".1f")]), 250)

    st.markdown('<div class="fm-lab" style="margin-top:.6rem">Backup plans, each added on '
                'top of the previous one</div>', unsafe_allow_html=True)
    pv = plans.rename(columns={"plan": "Plan", "parts_per_hour": "Parts per hour",
                               "gain_vs_today": "vs today", "bottleneck": "Bottleneck"})
    st.dataframe(pv[["Plan", "Parts per hour", "vs today", "Bottleneck"]]
                 .style.format({"Parts per hour": "{:.1f}", "vs today": "{:+.0%}"}),
                 width="stretch", hide_index=True)
    st.caption(f"A standby machine at the bottleneck gives the largest gain, and the "
               f"bottleneck then moves to {plans['bottleneck'].iloc[-1]}: that is where the "
               "next backup plan should go. Starved = waiting for parts from upstream; "
               "blocked = the buffer downstream is full. Each recorded cycle is treated as "
               "a run of 25 parts; the layout, cycle times and repair times are assumptions.")

    st.markdown('<div class="fm-lab" style="margin-top:.6rem">Try your own plan</div>',
                unsafe_allow_html=True)
    with st.form("line_form"):
        f1, f2, f3 = st.columns(3)
        pm = f1.toggle("Predictive maintenance", value=True)
        tc = f1.toggle(f"Change tools at {BEST_AGE} min", value=False)
        buf = f2.slider("Buffer between stations (parts)", 1, 30, 5)
        rep = f2.slider("Repair time after a failure (min)", 60, 240, 120, 30)
        sb = f3.selectbox("Standby machine at", ["None"] + [s_["name"] for s_ in stations])
        go = f3.form_submit_button("Run the line")
    r = line_custom(pm, tc, buf, None if sb == "None" else sb, rep)
    today = plans.loc[0, "parts_per_hour"]
    g1, g2, g3 = st.columns(3)
    g1.metric("Line output", f"{r['throughput']:.1f} parts/h",
              f"{r['throughput'] / today - 1:+.0%} vs today")
    g2.metric("Bottleneck", r["bottleneck"])
    g3.metric("Bottleneck down for repair",
              f"{r['stats'].set_index('station').loc[r['bottleneck'], 'down']:.0%} of the time")


# ══════════════════════════════════════════════════════════════════════════
# ABOUT
# ══════════════════════════════════════════════════════════════════════════
with tab_about:
    A = load()
    perf = pd.read_csv("models/mode_performance.csv")

    st.markdown("""
#### The five layers

1. **Input** — the readings on the left, a CSV, or an example case.
2. **Predict** — gradient boosting gives overall risk; four separate
   classifiers give the mode.
3. **Explain** — feature attribution says which readings drove it; the
   mode maps to a physical component.
4. **Ground** — the matching maintenance procedures are retrieved from the
   knowledge base.
5. **Generate** — the assistant writes the work order from *only* those
   passages, and the cost model sets the urgency tier.

#### Why the assistant can be trusted

It receives the prediction, the factors and the retrieved passages, and is
instructed to use nothing else. It cannot state a threshold that does not
appear in the knowledge base. The work order names the entries it drew on,
and the full prompt is visible under the work order on the first tab.

#### From one machine to the plant

- **Root cause.** Each alarm is traced to the documented rule it breaks and
  sorted into an operating setting that should have adapted (speed, load)
  or a component that has worn (tool, spindle). The work order says which.
- **Demand & spares.** Changes in load, speed, product mix, shop
  temperature or volume re-run the real cycles, show the failures and cost
  that follow, and warn when the data has drifted far enough that the
  model should be retrained. Predicted failures set the yearly demand for
  each spare part, ranked by ABC class.
- **Production line.** A simulated four-station line finds the bottleneck
  and compares backup plans: predictive maintenance, planned tool changes,
  larger buffers and a standby machine.
""")

    st.markdown("#### Failure mode models")
    st.dataframe(
        perf[["code", "label", "positives", "recall", "precision", "pr_auc"]]
        .style.format({"recall": "{:.3f}", "precision": "{:.3f}",
                       "pr_auc": "{:.3f}"}),
        width="stretch", hide_index=True)

    st.markdown("""
The three deterministic modes are recovered almost exactly, because the
engineered features encode the quantities their rules are written in — a
temperature difference, a power, a wear-torque product.

**Tool wear failure scores poorly on purpose.** The dataset fires it at a
*randomly chosen* wear time between 200 and 240 minutes, so two identical
rows can disagree. Foreman therefore reports the wear clock directly
instead of a model probability for that mode. Random failures (RNF) are
excluded entirely for the same reason — they are noise by construction,
and they put a real ceiling on achievable recall.
""")

    st.markdown("#### Knowledge base")
    st.caption(A["kb"]["_about"]["authorship"])
    for code, e in A["kb"]["modes"].items():
        with st.expander(f"{code} — {e['label']}"):
            st.markdown(f"**Component:** {e['component']}")
            st.markdown(f"**Documented trigger:** {e['trigger_rule']}")
            st.caption(f"Source: {e['rule_source']}")
            st.markdown("**Inspection:**")
            for i, s in enumerate(e["inspection"], 1):
                st.markdown(f"{i}. {s}")
            st.markdown(f"**Safety:** {e['safety']}")
            st.caption("Procedure sources: " + "; ".join(e["sources"]))

st.markdown('<div class="fm-foot">Foreman · AI-Enabled Predictive Maintenance Using Explainable Machine '
            'Learning · Khush Hemant Patel · Supervisor Dr. Behin Elahi · ISE 298, San José State University'
            '</div>', unsafe_allow_html=True)
