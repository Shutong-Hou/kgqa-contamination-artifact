#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: money figure (audit verdicts + headline numbers + slim pipeline strip).

Panel (a): three-regime correction effects Delta tau (LC vs. raw Hits@1 on clean
truth) with 95% CIs, read directly from audited result JSONs (same values and
CIs as Table 4: seed-42 bootstrap CI for WebQSP and MetaQA, ci_widest for the CWQ
matched-pool LLM panel).
Panel (b): headline numbers -- MetaQA zero-training lookup (27.0 on the published
sample = half of the published 0.556 pipeline score), GNN-RAG recomputation (87.9 -> 59.2,
52.0 floor), and the RWKV7 three-arm collapse (from bullet3_did_summary.json).
Panel (c): slim pipeline strip.

Typography and palette match Fig. 2/3 (Linux Libertine, muted palette). A
render-time geometry QA verifies that every text box stays inside its card and
that no two text boxes overlap.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

# --- paper-matched typography -------------------------------------------------
_FONT_DIR = Path(r"C:\Users\Administrator\AppData\Local\Programs\MiKTeX\fonts"
                 r"\opentype\public\libertine")
for _f in ("LinLibertine_R.otf", "LinLibertine_RB.otf", "LinLibertine_RI.otf"):
    _p = _FONT_DIR / _f
    if _p.exists():
        fm.fontManager.addfont(str(_p))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

WORK = Path(__file__).resolve().parents[1]
RES = WORK / "results"
OUT_PDF = WORK / "paper" / "fig_pipeline.pdf"
OUT_SVG = WORK / "paper" / "fig_pipeline.svg"
OUT_PNG = WORK / "fig_pipeline_preview.png"

# --- audited numbers (no new numbers; same rounding as Table 4 / main text) ----
J = json.loads((RES / "e4_judgement.json").read_text(encoding="utf-8"))
A = json.loads((RES / "e4_audit.json").read_text(encoding="utf-8"))
M = json.loads((RES / "e4_metaqa_delta_ci.json").read_text(encoding="utf-8"))
MP = json.loads((RES / "e4_matched_pool.json").read_text(encoding="utf-8"))
B3 = json.loads((RES / "bullet3_did_summary.json").read_text(encoding="utf-8"))

d_w = J["datasets"]["webqsp"]["tau_b_canonical"]["delta"]
ci_w = A["datasets"]["webqsp"]["delta_tau_boot"]["42"]["ci"]
d_c = MP["panels"]["llm6"]["delta_tau"]
ci_c = MP["bootstrap"]["llm6"]["ci_widest"]
d_m = M["tau_B"] - M["tau_A"]
ci_m = M["seeds"]["42"]["ci"]

vA = B3["arms"]["A_leaked_panel"]["did_mean"] * 100
vB2 = B3["arms"]["decontamv"]["did_mean"] * 100
vC = B3["arms"]["randomdrop"]["did_mean"] * 100

def fnum(x, nd=2, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "\u2212")


# --- palette (matches make_paper_figs.py / previous Fig. 1) --------------------
INK = "#1c2733"
BODY = "#3d4a5c"
MUTED = "#5b687e"
LINE = "#d7dee8"
BLUE = "#2f6db3"; BLUE_BG = "#eef4fb"; BLUE_BD = "#c4d8ef"
RED = "#b03a2e";  RED_BG = "#fdf1ef";  RED_BD = "#f0c8c2"
GREEN = "#1e8456"; GREEN_BG = "#ecf7f1"; GREEN_BD = "#bfe2d0"
AMBER = "#9a6a08"; AMBER_BG = "#fdf7e8"; AMBER_BD = "#ecd9a6"
GRAY = "#5d6d7e"; GRAY_BG = "#f4f6f8"; GRAY_BD = "#d5dce4"

fig, ax = plt.subplots(figsize=(3.5, 3.86))
ax.set_xlim(0, 100)
ax.set_ylim(0, 108)
ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)

_RECTS = []


def card(x, y, w, h, fc, ec, lw=0.9, radius=1.4):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={radius}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    _RECTS.append((x, y, w, h, fc))
    return p


def text(x, y, s, size=6.5, color=BODY, weight="normal", ha="left",
         va="center", style="normal", zorder=6):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha,
                   va=va, fontstyle=style, zorder=zorder, linespacing=1.25)


# =============================================================================
# Panel (a) — three-regime verdict bars (y = 70.5 .. 107.5)
# =============================================================================
card(3, 70.5, 94, 37.0, "#fbfcfe", LINE)
text(6.0, 104.3, "(a) Correction effect \u0394\u03c4 (95% CI)", 7.3, INK, "bold")
text(94.0, 104.3, "clean-truth ranking", 5.8, MUTED, ha="right", style="italic")

# bar x-mapping: Delta in [-0.50, +0.60] -> x in [25, 78]
X_LO, X_HI = 25.0, 78.0
D_LO, D_HI = -0.50, 0.60


def xmap(d):
    return X_LO + (d - D_LO) / (D_HI - D_LO) * (X_HI - X_LO)


x0 = xmap(0.0)
ax.plot([x0, x0], [75.0, 100.4], color=MUTED, lw=0.7, ls="--", zorder=3)
text(x0, 100.5, "0", 5.6, MUTED, ha="center", va="bottom")

rows = [
    (95.2, "WebQSP", "hurts", d_w, ci_w, RED),
    (86.3, "CWQ\u2020", "helps", d_c, ci_c, GREEN),
    (77.4, "MetaQA", "no lever", d_m, ci_m, GRAY),
]
for yc, name, verdict, d, ci, col in rows:
    # light track
    ax.add_patch(Rectangle((X_LO, yc - 1.6), X_HI - X_LO, 3.2,
                           facecolor="#eef2f6", edgecolor="none", zorder=1))
    xa, xb = sorted([x0, xmap(d)])
    ax.add_patch(Rectangle((xa, yc - 1.6), max(xb - xa, 0.9), 3.2,
                           facecolor=col, edgecolor="none", alpha=0.92, zorder=2))
    # CI whisker + caps
    lo_x, hi_x = xmap(ci[0]), xmap(ci[1])
    ax.plot([lo_x, hi_x], [yc, yc], color=INK, lw=0.95, zorder=4)
    for cx in (lo_x, hi_x):
        ax.plot([cx, cx], [yc - 2.0, yc + 2.0], color=INK, lw=0.95, zorder=4)
    text(5.5, yc + 1.7, name, 6.6, INK, "bold", va="center")
    text(5.5, yc - 2.2, verdict, 5.8, col, "bold", va="center")
    text(95.2, yc + 1.7, fnum(d, 2, sign=True), 7.0, col, "bold", ha="right")
    text(95.2, yc - 2.2, f"[{fnum(ci[0],3,True)},{fnum(ci[1],3,True)}]",
         5.5, MUTED, ha="right")

text(50, 72.6, "\u2020CWQ matched-pool LLM panel; MetaQA: 407 clean, underpowered",
     5.7, MUTED, style="italic", ha="center")

# =============================================================================
# Panel (b) — two headline cards + three-arm collapse strip (y = 28.5 .. 67.5)
# =============================================================================
card(3, 45.5, 45.5, 22.0, RED_BG, RED_BD)
text(25.75, 63.8, "MetaQA lookup", 6.5, RED, "bold", ha="center")
text(25.75, 57.8, "27.0 Hits@1", 8.4, RED, "bold", ha="center")
text(25.75, 52.6, "half of published 0.556", 5.8, INK, "bold", ha="center")
text(25.75, 48.2, "published s2000 sample", 5.7, MUTED, ha="center")

card(51.5, 45.5, 45.5, 22.0, BLUE_BG, BLUE_BD)
text(74.25, 63.8, "GNN-RAG recomputed", 6.5, BLUE, "bold", ha="center")
text(74.25, 57.8, "87.9 \u2192 59.2", 8.4, BLUE, "bold", ha="center")
text(74.25, 52.6, "52.0 random-pool floor", 5.8, INK, "bold", ha="center")
text(74.25, 48.2, "88% of recomputed score", 5.7, MUTED, ha="center")

card(3, 28.5, 94, 14.5, AMBER_BG, AMBER_BD)
text(50, 39.6, "Three-arm DID (pt, WebQSP RWKV7 5 seeds)", 6.1, INK, "bold", ha="center")
text(50, 33.0,
     f"{vA:.1f} \u2192 {vB2:.1f} (B2) \u00b7 C {vC:.1f} \u00b7 B \u2264 0",
     6.4, RED, "bold", ha="center")

# =============================================================================
# Panel (c) — slim pipeline strip (y = 2.5 .. 23.5)
# =============================================================================
card(3, 2.5, 94, 21.0, "#fbfcfe", LINE)
text(50, 17.4, "(c) Dumps \u2192 Hits@1 = Mem + c\u00b7LC \u2192 2 channels \u2192 boundary",
     6.0, INK, "bold", ha="center")
text(50, 12.0, "CLEAR: C1 coverage \u00b7 C2 clean residue \u00b7 C3 order (K=3)",
     5.9, AMBER, "bold", ha="center")
text(50, 6.8, "recomputable from per-question dumps \u00b7 zero retraining",
     5.7, MUTED, style="italic", ha="center")


# --- render-time geometry QA --------------------------------------------------
def qa_geometry():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    boxes = []
    issues = []
    for t in ax.texts:
        bb = t.get_window_extent(renderer).transformed(inv)
        hh, ww = bb.y1 - bb.y0, bb.x1 - bb.x0
        ink = (bb.x0 + 0.02 * ww, bb.y0 + 0.15 * hh, bb.x1 - 0.02 * ww, bb.y1 - 0.15 * hh)
        boxes.append((t.get_text(), ink))
        cx, cy = 0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)
        cands = [r for r in _RECTS
                 if r[0] <= cx <= r[0] + r[2] and r[1] <= cy <= r[1] + r[3]]
        if not cands:
            issues.append(f"text outside every card: {t.get_text()!r}")
            continue
        x0c, y0c, w, h, _ = min(cands, key=lambda r: r[2] * r[3])
        pad = 0.25
        if (ink[0] < x0c + pad or ink[2] > x0c + w - pad
                or ink[1] < y0c + pad or ink[3] > y0c + h - pad):
            issues.append(f"text overflows card: {t.get_text()!r} ink=({ink[0]:.2f},{ink[2]:.2f})")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.05 and oy > 0.05:
                issues.append(f"text overlap: {boxes[i][0]!r} vs {boxes[j][0]!r}")
    print(f"QA: {len(boxes)} text boxes, {len(issues)} issues")
    for msg in issues:
        print("  -", msg)
    return issues


issues = qa_geometry()
fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.03)
print("wrote", OUT_PDF)
if issues:
    raise SystemExit(1)
