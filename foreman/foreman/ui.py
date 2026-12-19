"""
ui.py — the look of Foreman
===========================
One place for the page styling, the hero banner, cards, the risk gauge and
the chart theme, so app.py only has to say what goes where.
"""
from __future__ import annotations

import html as _h
import altair as alt

# ── palette (same family as the report figures) ───────────────────────────
NAVY = "#0B1F33"
INK = "#0F172A"
MUTED = "#5B6B7A"
TEAL = "#0F9D8F"
TEAL_D = "#0B7A70"
BLUE = "#2C6FAF"
AMBER = "#D97706"
RED = "#C1362F"
GREY = "#94A3B8"
GRID = "#E9EEF4"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, label, textarea {
  font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important;
}
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1320px; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { letter-spacing: -.02em; color: #0F172A; }

/* ── hero ── */
.fm-hero { position: relative; overflow: hidden; border-radius: 22px;
  padding: 30px 34px 26px; margin-bottom: 18px; color: #fff;
  background:
    radial-gradient(900px 300px at 85% -40%, rgba(20,184,166,.55), transparent 60%),
    radial-gradient(600px 260px at -10% 120%, rgba(44,111,175,.55), transparent 60%),
    linear-gradient(135deg, #0B1F33 0%, #0F2E4A 55%, #0B3B4F 100%);
  box-shadow: 0 20px 45px -25px rgba(11,31,51,.65); }
.fm-hero:before { content:""; position:absolute; inset:0; opacity:.16;
  background-image: linear-gradient(rgba(255,255,255,.35) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.35) 1px, transparent 1px);
  background-size: 34px 34px; mask-image: linear-gradient(180deg, #000 0%, transparent 85%); }
.fm-hero * { position: relative; }
.fm-hero-top { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; }
.fm-brand { display:flex; align-items:center; gap:14px; }
.fm-logo { width:50px; height:50px; border-radius:14px; display:grid; place-items:center;
  background: linear-gradient(135deg, #14B8A6, #2C6FAF); box-shadow: 0 8px 20px -6px rgba(20,184,166,.7); }
.fm-name { font-size: 2.15rem; font-weight: 800; line-height: 1; letter-spacing:-.03em; }
.fm-tag { color: rgba(255,255,255,.78); font-size: .98rem; margin-top: 6px; max-width: 640px; }
.fm-pill { display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px;
  background: rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.18);
  font-size:.78rem; color:#E2F3F1; white-space:nowrap; }
.fm-dot { width:8px; height:8px; border-radius:50%; background:#34D399; box-shadow:0 0 0 0 rgba(52,211,153,.7);
  animation: fm-pulse 2s infinite; }
@keyframes fm-pulse { 0%{box-shadow:0 0 0 0 rgba(52,211,153,.7)} 70%{box-shadow:0 0 0 10px rgba(52,211,153,0)}
  100%{box-shadow:0 0 0 0 rgba(52,211,153,0)} }
.fm-kpis { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:12px; margin-top:22px; }
.fm-kpi { background: rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.14);
  border-radius:14px; padding:13px 15px; backdrop-filter: blur(6px);
  animation: fm-up .6s ease both; }
.fm-kpi:nth-child(2){animation-delay:.08s} .fm-kpi:nth-child(3){animation-delay:.16s} .fm-kpi:nth-child(4){animation-delay:.24s}
.fm-kpi-v { font-size:1.65rem; font-weight:800; letter-spacing:-.02em;
  background: linear-gradient(90deg,#fff,#99F6E4); -webkit-background-clip:text; background-clip:text; color:transparent; }
.fm-kpi-l { font-size:.76rem; color: rgba(255,255,255,.72); margin-top:2px; line-height:1.3; }
@media (max-width: 900px){ .fm-kpis{ grid-template-columns: repeat(2, minmax(0,1fr)); } }
@keyframes fm-up { from { opacity:0; transform: translateY(8px);} to {opacity:1; transform:none;} }

/* ── tabs as pills ── */
div[data-testid="stTabs"] [role="tablist"] { gap: 6px; background:#fff; padding:6px; border-radius:14px;
  border:1px solid #E6EBF1; box-shadow:0 1px 2px rgba(16,24,40,.04); }
div[data-testid="stTab"] { border-radius: 10px; padding: 8px 10px !important; height:auto !important;
  transition: background .2s ease; }
div[data-testid="stTab"]:hover { background:#F1F5F9; }
div[data-testid="stTab"] p { font-weight: 600 !important; font-size: .86rem !important; color:#475569; }
div[data-testid="stTab"][aria-selected="true"] { background: linear-gradient(135deg,#0B1F33,#12425F) !important;
  box-shadow: 0 6px 14px -8px rgba(11,31,51,.8); }
div[data-testid="stTab"][aria-selected="true"] p, div[data-testid="stTab"][aria-selected="true"] span { color:#fff !important; }
div[data-testid="stTabs"] [role="tablist"] ~ div:not([role]) { display:none; }

/* ── cards, metrics, containers ── */
div[class*="st-key-card"] { background:#fff; border-radius:16px !important; border-color:#E6EBF1 !important;
  box-shadow:0 1px 2px rgba(16,24,40,.04), 0 14px 30px -22px rgba(16,24,40,.30); animation: fm-up .5s ease both; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #E6EBF1; border-radius:14px;
  padding:14px 16px; box-shadow:0 1px 2px rgba(16,24,40,.04), 0 10px 24px -18px rgba(16,24,40,.25); }
div[data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 800; letter-spacing:-.02em; color:#0F172A; }
div[data-testid="stMetricLabel"] p { font-weight:600; color:#5B6B7A; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow:hidden; }
div[data-testid="stExpander"] details { border-radius: 12px; }

.fm-card { background:#fff; border:1px solid #E6EBF1; border-radius:16px; padding:18px 20px;
  box-shadow:0 1px 2px rgba(16,24,40,.04), 0 14px 30px -22px rgba(16,24,40,.30); height:100%;
  animation: fm-up .5s ease both; }
.fm-eyebrow { font-size:.7rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:#0F9D8F; }
.fm-h { font-size:1.28rem; font-weight:800; letter-spacing:-.02em; color:#0F172A; margin:.15rem 0 .2rem; }
.fm-p { color:#5B6B7A; font-size:.93rem; line-height:1.55; }
.fm-sec { margin: 26px 0 10px; }
.fm-lab { font-size:.7rem; font-weight:700; letter-spacing:.11em; text-transform:uppercase;
  color:#0F9D8F; margin-bottom:.55rem; }
.fm-src { font-size:.76rem; color:#6B7B8A; margin-top:.55rem; line-height:1.5; }

/* ── tier chip ── */
.fm-tier { display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px;
  font-weight:700; font-size:.92rem; }

/* ── bars (failure modes, why) ── */
.fm-bar-row { display:flex; align-items:center; gap:10px; margin-bottom:8px; font-size:.82rem; }
.fm-bar-name { width:170px; flex-shrink:0; text-align:right; color:#475569; font-weight:500; }
.fm-bar-track { flex:1; height:12px; position:relative; background:#EEF2F6; border-radius:999px; overflow:hidden; }
.fm-bar-fill { position:absolute; top:0; height:100%; border-radius:999px; transition: width .6s ease; }
.fm-bar-val { width:112px; flex-shrink:0; white-space:nowrap; font-family:'JetBrains Mono', monospace;
  font-size:.74rem; color:#5B6B7A; }
.fm-flag { font-size:.83rem; padding:9px 12px; border-radius:10px; margin-bottom:7px;
  background: linear-gradient(90deg, rgba(217,119,6,.12), rgba(217,119,6,.03)); border-left:3px solid #D97706; }
.fm-rc { font-size:.85rem; padding:10px 12px; border-radius:10px; margin-bottom:7px;
  border-left:3px solid #2C6FAF; background: linear-gradient(90deg, rgba(44,111,175,.10), rgba(44,111,175,.02)); }
.fm-rc-k { font-size:.66rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; opacity:.85; }

/* ── work order ticket ── */
.fm-ticket { border-radius:16px; overflow:hidden; border:1px solid #E6EBF1; background:#fff;
  box-shadow:0 14px 30px -22px rgba(16,24,40,.35); }
.fm-ticket-head { display:flex; justify-content:space-between; align-items:center; padding:12px 18px;
  background: linear-gradient(135deg,#0B1F33,#12425F); color:#fff; font-size:.8rem; }
.fm-ticket-head b { letter-spacing:.12em; font-size:.74rem; }
.fm-ticket-stripe { height:4px; }
.fm-wo { font-family:'JetBrains Mono', ui-monospace, monospace; font-size:.79rem; line-height:1.65;
  padding:16px 20px; color:#1E293B; background:
  repeating-linear-gradient(180deg, transparent 0, transparent 25px, rgba(15,157,143,.05) 25px, rgba(15,157,143,.05) 26px); }
.fm-wo-h { font-weight:700; color:#0F9D8F; letter-spacing:.06em; margin-top:.15rem; }
.fm-wo-gap { height:.65rem; }

/* ── real-world cards ── */
.fm-ds { border-radius:18px; padding:18px 20px; color:#fff; height:100%; position:relative; overflow:hidden;
  box-shadow:0 18px 36px -24px rgba(11,31,51,.7); animation: fm-up .55s ease both; }
.fm-ds .big { font-size:2.1rem; font-weight:800; letter-spacing:-.03em; line-height:1.05; margin-top:10px; }
.fm-ds .lbl { font-size:.82rem; opacity:.85; margin-top:4px; line-height:1.4; }
.fm-ds .ttl { font-size:.74rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; opacity:.85; padding-right:64px; }
.fm-ds .meta { font-size:.75rem; opacity:.72; margin-top:12px; border-top:1px solid rgba(255,255,255,.18); padding-top:9px; }
.fm-ds svg.ico { position:absolute; right:14px; top:14px; opacity:.25; }
@media (max-width: 1350px) { .fm-ds svg.ico { display:none; } .fm-ds .ttl { padding-right:0 !important; }
  .fm-ds .big { font-size:1.8rem; } }
.fm-stat { display:flex; gap:10px; flex-wrap:wrap; margin-top:.4rem; }
.fm-chip { display:inline-flex; align-items:center; gap:6px; padding:5px 11px; border-radius:999px;
  font-size:.78rem; font-weight:600; background:#F1F5F9; color:#334155; border:1px solid #E2E8F0; }
.fm-chip.good { background:#ECFDF5; color:#047857; border-color:#A7F3D0; }
.fm-chip.bad { background:#FEF2F2; color:#B91C1C; border-color:#FECACA; }
.fm-chip.warn { background:#FFFBEB; color:#B45309; border-color:#FDE68A; }
.fm-big-num { font-size:2.4rem; font-weight:800; letter-spacing:-.03em; color:#0F172A; line-height:1; }
.fm-callout { border-radius:14px; padding:14px 16px; background: linear-gradient(135deg, #ECFEFF, #F0FDFA);
  border:1px solid #CCFBF1; color:#134E4A; font-size:.9rem; line-height:1.55; }
.fm-callout.warn { background: linear-gradient(135deg,#FFFBEB,#FFF7ED); border-color:#FDE68A; color:#78350F; }
.fm-foot { text-align:center; color:#94A3B8; font-size:.78rem; margin-top:38px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#FFFFFF 0%, #F4F8FB 100%);
  border-right:1px solid #E6EBF1; }
.fm-side-h { font-weight:800; font-size:1.05rem; color:#0F172A; display:flex; align-items:center; gap:8px; }
</style>
"""

LOGO = ("<svg width='28' height='28' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><path d='M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 "
        "1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94"
        "l-3.76 3.76z'/></svg>")

ICONS = {
    "truck": "<path d='M1 3h15v13H1z'/><path d='M16 8h4l3 3v5h-7V8z'/><circle cx='5.5' cy='18.5' r='2.5'/>"
             "<circle cx='18.5' cy='18.5' r='2.5'/>",
    "train": "<rect x='4' y='3' width='16' height='16' rx='2'/><path d='M4 11h16'/><path d='M12 3v8'/>"
             "<path d='m8 19-2 3'/><path d='m18 22-2-3'/><circle cx='8' cy='15' r='1'/><circle cx='16' cy='15' r='1'/>",
    "mill": "<circle cx='12' cy='12' r='3'/><path d='M12 1v4M12 19v4M4.2 4.2l2.8 2.8M17 17l2.8 2.8M1 12h4M19 12h4"
            "M4.2 19.8 7 17M17 7l2.8-2.8'/>",
    "chip": "<rect x='4' y='4' width='16' height='16' rx='2'/><rect x='9' y='9' width='6' height='6'/>"
            "<path d='M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3'/>",
}


def icon(name: str, size: int = 64) -> str:
    return (f"<svg class='ico' width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' "
            f"stroke='white' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'>"
            f"{ICONS[name]}</svg>")


def hero(kpis: list[tuple[str, str]], assistant: str) -> str:
    cards = "".join(f"<div class='fm-kpi'><div class='fm-kpi-v'>{v}</div>"
                    f"<div class='fm-kpi-l'>{_h.escape(l)}</div></div>" for v, l in kpis)
    return f"""
<div class="fm-hero">
  <div class="fm-hero-top">
    <div class="fm-brand"><div class="fm-logo">{LOGO}</div>
      <div><div class="fm-name">Foreman</div>
      <div class="fm-tag">Predicts machine failure, explains why, finds the root cause and writes the
      work order. Now checked on three real machines.</div></div></div>
    <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-end;margin-left:auto">
      <span class="fm-pill"><span class="fm-dot"></span>Model live · {_h.escape(assistant)}</span>
      <span class="fm-pill">ISE 298 · San José State University</span>
    </div>
  </div>
  <div class="fm-kpis">{cards}</div>
</div>"""


def section(eyebrow: str, title: str, text: str = "") -> str:
    t = f"<div class='fm-p'>{text}</div>" if text else ""
    return (f"<div class='fm-sec'><div class='fm-eyebrow'>{_h.escape(eyebrow)}</div>"
            f"<div class='fm-h'>{_h.escape(title)}</div>{t}</div>")


def ds_card(title: str, big: str, label: str, meta: str, grad: str, ico: str) -> str:
    return (f"<div class='fm-ds' style='background:{grad}'>{icon(ico)}<div class='ttl'>{title}</div>"
            f"<div class='big'>{big}</div><div class='lbl'>{label}</div><div class='meta'>{meta}</div></div>")


def chip(text: str, kind: str = "") -> str:
    return f"<span class='fm-chip {kind}'>{text}</span>"


def gauge(risk: float, alarm: float) -> str:
    """Half-ring gauge, 0-100 %, with the alarm threshold marked."""
    import math
    r, cx, cy = 78, 100, 96
    def pt(f):  # f in [0,1] along the half circle, left to right
        a = math.pi * (1 - f)
        return cx + r * math.cos(a), cy - r * math.sin(a)
    x0, y0 = pt(0); x1, y1 = pt(1)
    xe, ye = pt(min(max(risk, 0.002), 1))
    large = 0
    col = TEAL if risk < .15 else (AMBER if risk < alarm else RED)
    ax, ay = pt(alarm)
    ax2, ay2 = cx + (r + 14) * math.cos(math.pi * (1 - alarm)), cy - (r + 14) * math.sin(math.pi * (1 - alarm))
    length = math.pi * r
    return f"""
<svg viewBox="0 -14 200 136" width="100%" style="max-width:260px;display:block;margin:auto">
  <defs><linearGradient id="g1" x1="0" x2="1"><stop offset="0" stop-color="{TEAL}"/>
  <stop offset=".5" stop-color="{AMBER}"/><stop offset="1" stop-color="{RED}"/></linearGradient></defs>
  <path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" fill="none" stroke="#EEF2F6" stroke-width="16" stroke-linecap="round"/>
  <path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 {large} 1 {xe:.1f},{ye:.1f}" fill="none" stroke="url(#g1)" stroke-width="16"
        stroke-linecap="round" stroke-dasharray="{length:.1f}" stroke-dashoffset="{length:.1f}">
    <animate attributeName="stroke-dashoffset" from="{length:.1f}" to="0" dur="0.9s" fill="freeze"/></path>
  <line x1="{ax:.1f}" y1="{ay:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" stroke="{NAVY}" stroke-width="2"/>
  <text x="{ax2:.1f}" y="{ay2 - 4:.1f}" font-size="8" text-anchor="middle" fill="{MUTED}">alarm {alarm:.0%}</text>
  <text x="{cx}" y="{cy - 8}" font-size="34" font-weight="800" text-anchor="middle" fill="{col}"
        font-family="Inter, sans-serif">{risk:.0%}</text>
  <text x="{cx}" y="{cy + 12}" font-size="9" text-anchor="middle" fill="{MUTED}" letter-spacing="1.5">FAILURE RISK</text>
</svg>"""


# ── Altair theme ──────────────────────────────────────────────────────────
def _theme():
    return {"config": {
        "font": "Inter",
        "view": {"stroke": None},
        "background": "transparent",
        "axis": {"labelColor": MUTED, "titleColor": "#334155", "gridColor": GRID, "domainColor": "#CBD5E1",
                 "tickColor": "#CBD5E1", "labelFontSize": 11, "titleFontSize": 11.5, "titleFontWeight": 600,
                 "labelPadding": 6, "titlePadding": 10},
        "legend": {"labelColor": "#334155", "titleColor": "#334155", "orient": "top", "labelFontSize": 11,
                   "titleFontSize": 11, "symbolType": "circle"},
        "title": {"color": INK, "fontSize": 13, "fontWeight": 700, "anchor": "start"},
        "range": {"category": [TEAL, BLUE, AMBER, RED, "#8B5CF6", GREY]},
    }}


try:
    alt.themes.register("foreman", _theme)
    alt.themes.enable("foreman")
except Exception:  # newer Altair: alt.theme
    try:
        @alt.theme.register("foreman", enable=True)
        def _t():
            return alt.theme.ThemeConfig(_theme())
    except Exception:
        pass
