#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: audit verdicts at a glance (forest plot + headline audits + pipeline).

Panel (a): forest plot of the correction effect Delta tau (LC-Score ranking minus
raw Hits@1 ranking, against clean-selection truth) with 95% CIs; values and CIs
are read from the audited result JSONs (same as main-text Table 4: seed-42
bootstrap for WebQSP and MetaQA, ci_widest for the CWQ matched-pool LLM panel).
Panel (b): headline audits drawn as small bar charts -- MetaQA-3hop published
sample (Mem 27.0 of 55.6 = published 0.556), GNN-RAG WebQSP recomputation
(87.9 published -> 59.2 recomputed, 52.0 random-pool floor), RWKV7 three-arm
DID (A 26.5, C 23.4, B2 5.5, B -0.95 pt; bullet3_did_summary.json).
Panel (c): audit -> CLEAR pipeline strip.

Typography and palette match Fig. 2/3 (Linux Libertine O; muted red / blue /
green / purple). A render-time geometry QA checks that no two text boxes
overlap and that every text box stays inside the canvas.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.transforms import blended_transform_factory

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
    "axes.unicode_minus": True,
})

WORK = Path(__file__).resolve().parents[1]
RES = WORK / "results"
PAPER = WORK / "paper"
OUT_PDF = PAPER / "fig_pipeline.pdf"
OUT_SVG = PAPER / "fig_pipeline.svg"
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
vC = B3["arms"]["randomdrop"]["did_mean"] * 100
vB2 = B3["arms"]["decontamv"]["did_mean"] * 100
vB = B3["arms"]["decontam"]["did_mean"] * 100

# Reported constants quoted in the main text (Table 1 and Sec. 7);
# GNN-RAG recompute from results/e3_gnnrag_webqsp.csv (hits1 0.5915, floor 0.5203).
MQ_LOOKUP = 27.0   # MetaQA-3hop published-sample lookup (Mem 0.270)
MQ_PUB = 55.6      # published 0.556 pipeline score (Hits@1 points, x100)
MQ_PUB_FRAC = 0.556
MQ_SEL = MQ_PUB - MQ_LOOKUP
GN_PUB = 87.9
GN_RECOMP = 59.2
GN_FLOOR = 52.0

# rounding guards against the main text
assert round(d_w, 2) == -0.34 and round(ci_w[0], 3) == -0.411 and round(ci_w[1], 3) == -0.098
assert round(d_c, 2) == 0.53 and round(ci_c[0], 3) == 0.267 and round(ci_c[1], 3) == 0.533
assert round(d_m, 2) == -0.05 and round(ci_m[0], 3) == -0.121 and round(ci_m[1], 3) == 0.025
assert round(vA, 1) == 26.5 and round(vC, 1) == 23.4 and round(vB2, 1) == 5.5 and round(vB, 2) == -0.95


def fnum(x, nd=2, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "\u2212")


# --- palette (matches make_paper_figs.py) --------------------------------------
INK = "#1c2733"
BODY = "#3d4a5c"
MUTED = "#5b687e"
GRID = "#dfe5ec"
SPINE = "#b8c2cf"
RED = "#b03a2e"
BLUE = "#2f6db3"
GREEN = "#1e8456"
PURPLE = "#7d3c98"
FLOOR = "#d3dae3"

FIG_W, FIG_H = 3.5, 3.86
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")


def ftext(x, y, s, **kw):
    """Text placed in inches from the top-left corner of the canvas."""
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    return fig.text(x / FIG_W, 1 - y / FIG_H, s, **kw)


def axes_in(left, top, w, h):
    return fig.add_axes([left / FIG_W, 1 - (top + h) / FIG_H, w / FIG_W, h / FIG_H])


# =============================================================================
# Panel (a) -- correction verdict: forest plot of Delta tau (95% CI)
# =============================================================================
ftext(0.04, 0.115, "(a) Correction verdict", fontsize=7.2, color=INK, fontweight="bold")
ftext(3.46, 0.115, "clean-selection truth", fontsize=5.9, color=MUTED,
      style="italic", ha="right")

axa = axes_in(0.68, 0.235, 1.86, 0.88)
axa.set_xlim(-0.50, 0.60)
axa.set_ylim(-0.74, 2.72)
axa.set_axisbelow(True)
for gx in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
    axa.axvline(gx, color=GRID, lw=0.6, zorder=0)
axa.axvline(0.0, color=MUTED, lw=0.75, ls=(0, (4, 2.4)), zorder=1)
for s in ("top", "right", "left"):
    axa.spines[s].set_visible(False)
axa.spines["bottom"].set_color(SPINE)
axa.spines["bottom"].set_linewidth(0.8)
axa.set_yticks([])
axa.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
axa.set_xticklabels(["\u22120.4", "\u22120.2", "0", "0.2", "0.4", "0.6"],
                    fontsize=5.9, color=BODY)
axa.tick_params(axis="x", length=2.4, width=0.7, color=SPINE, pad=1.4)
axa.set_xlabel("\u0394\u03c4 = \u03c4(LC-Score) \u2212 \u03c4(Hits@1)",
               fontsize=6.2, color=BODY, labelpad=1.5)

blend_a = blended_transform_factory(axa.transAxes, axa.transData)
rows = [
    (2.0, "WebQSP", "hurts", d_w, ci_w, RED),
    (1.0, "CWQ\u2020", "helps", d_c, ci_c, GREEN),
    (0.0, "MetaQA", "no leverage", d_m, ci_m, PURPLE),
]
for y, name, verdict, d, ci, col in rows:
    axa.errorbar([d], [y], xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", ms=4.2,
                 mfc=col, mec="white", mew=0.55, ecolor=col, elinewidth=1.25,
                 capsize=1.9, capthick=1.25, zorder=5)
    axa.text(-0.03, y + 0.20, name, transform=blend_a, ha="right", va="center",
             fontsize=6.9, color=INK, fontweight="bold")
    axa.text(-0.03, y - 0.27, verdict, transform=blend_a, ha="right", va="center",
             fontsize=5.8, color=col, style="italic")
    axa.text(1.03, y + 0.20, fnum(d, 2, True), transform=blend_a, ha="left",
             va="center", fontsize=7.0, color=col, fontweight="bold")
    axa.text(1.03, y - 0.27, f"[{fnum(ci[0], 3, True)}, {fnum(ci[1], 3, True)}]",
             transform=blend_a, ha="left", va="center", fontsize=5.4, color=MUTED)

ftext(0.04, 1.415, "\u2020 CWQ matched-pool LLM panel; MetaQA: 407 clean questions, underpowered.",
      fontsize=5.3, color=MUTED, style="italic")

# =============================================================================
# Panel (b) -- headline audits
# =============================================================================
ftext(0.04, 1.495, "(b) Headline audits", fontsize=7.2, color=INK, fontweight="bold")

# ---- row 1: MetaQA-3hop published sample, Hits@1 = Mem + c*LC -----------------
ftext(0.04, 1.675, "MetaQA-3hop", fontsize=6.5, color=INK, fontweight="bold")
ftext(0.04, 1.770, "published sample", fontsize=5.5, color=MUTED)

ax1 = axes_in(1.09, 1.56, 2.33, 0.24)
ax1.set_xlim(0, 78)
ax1.set_ylim(0, 1)
ax1.axis("off")
ax1.barh(0.34, MQ_LOOKUP, left=0, height=0.46, color=RED, edgecolor="none", zorder=2)
ax1.barh(0.34, MQ_SEL, left=MQ_LOOKUP, height=0.46, color=BLUE, edgecolor="none", zorder=2)
ax1.text(MQ_LOOKUP / 2, 0.34, f"Mem {MQ_LOOKUP:.1f}", ha="center", va="center",
         fontsize=5.6, color="white", fontweight="bold", zorder=4)
ax1.text(MQ_LOOKUP + MQ_SEL / 2, 0.34, f"c\u00b7LC {MQ_SEL:.1f}", ha="center", va="center",
         fontsize=5.6, color="white", fontweight="bold", zorder=4)
ax1.text(MQ_PUB + 1.4, 0.34, f"{MQ_PUB:.1f} = {MQ_PUB_FRAC:.3f}", ha="left", va="center",
         fontsize=5.9, color=INK, fontweight="bold", zorder=4)

# ---- row 2: GNN-RAG WebQSP recomputation --------------------------------------
ftext(0.04, 2.100, "GNN-RAG (WebQSP)", fontsize=6.5, color=INK, fontweight="bold")
ftext(0.04, 2.195, "recomputed from pools", fontsize=5.5, color=MUTED)

ax2 = axes_in(1.09, 1.86, 2.33, 0.40)
ax2.set_xlim(0, 96)
ax2.set_ylim(0, 1.02)
ax2.axis("off")
yb = 0.42
ax2.barh(yb, GN_FLOOR, left=0, height=0.46, color=FLOOR, edgecolor="none", zorder=2)
ax2.barh(yb, GN_RECOMP - GN_FLOOR, left=GN_FLOOR, height=0.46, color=BLUE,
         edgecolor="none", zorder=2)
ax2.barh(yb, GN_PUB - GN_RECOMP, left=GN_RECOMP, height=0.46, facecolor="white",
         edgecolor=MUTED, lw=0.7, linestyle=(0, (3.0, 2.2)), zorder=2)
ax2.text(GN_FLOOR / 2, yb, f"floor {GN_FLOOR:.1f}", ha="center", va="center",
         fontsize=5.6, color="#33404f", zorder=4)
ax2.text(GN_RECOMP, 0.80, f"{GN_RECOMP:.1f}", ha="center", va="center",
         fontsize=5.9, color=INK, fontweight="bold", zorder=4)
ax2.text(GN_PUB, 0.80, f"{GN_PUB:.1f} published", ha="right", va="center",
         fontsize=5.7, color=BODY, zorder=4)


# ---- row 3: RWKV7 three-arm DID (pt) ------------------------------------------
ftext(0.04, 2.540, "RWKV7 three-arm", fontsize=6.5, color=INK, fontweight="bold")
ftext(0.04, 2.635, "DID (pt), 5 seeds", fontsize=5.5, color=MUTED)

ax3 = axes_in(1.09, 2.330, 2.33, 0.560)
ax3.set_xlim(-0.60, 3.60)
ax3.set_ylim(-3.2, 31.5)
ax3.set_axisbelow(True)
for gy in (0, 10, 20, 30):
    ax3.axhline(gy, color=GRID, lw=0.6, zorder=0)
ax3.axhline(0, color=SPINE, lw=0.8, zorder=1)
ax3.axhspan(0, 3, color="#e8f1ec", zorder=0.5)
ax3.axhline(3, color=GREEN, lw=0.7, ls=(0, (3.5, 2.2)), zorder=1)
for s in ("top", "right", "left", "bottom"):
    ax3.spines[s].set_visible(False)
ax3.set_yticks([0, 10, 20, 30])
ax3.set_yticklabels(["0", "10", "20", "30"], fontsize=5.4, color=MUTED)
ax3.tick_params(axis="y", length=2.0, width=0.6, color=SPINE, pad=1.2)

arm_vals = [("A", "leaked", vA, RED, f"{vA:.1f}"),
            ("C", "random", vC, RED, f"{vC:.1f}"),
            ("B2", "decon-v", vB2, GREEN, f"{vB2:.1f}"),
            ("B", "decon", vB, GREEN, fnum(vB, 2))]
for i, (lab, sub, v, col, vtxt) in enumerate(arm_vals):
    ax3.bar(i, v, width=0.52, color=col, edgecolor="none", zorder=3)
    ytxt = max(v, 0.0) + 1.0 if v >= 0 else 4.4
    ax3.text(i, ytxt, vtxt, ha="center", va="bottom", fontsize=6.0, color=INK,
             fontweight="bold", zorder=5)
ax3.set_xticks(range(len(arm_vals)))
ax3.set_xticklabels([f"{lab}\n{sub}" for lab, sub, *_ in arm_vals],
                    fontsize=5.3, color=BODY, linespacing=1.05)
ax3.tick_params(axis="x", length=0, pad=1.8)

# =============================================================================
# Panel (c) -- audit -> CLEAR pipeline strip
# =============================================================================
ftext(0.04, 3.105, "(c) Audit pipeline", fontsize=7.2, color=INK, fontweight="bold")

node_labels = ["per-question\ndumps", "Hits@1 =\nMem + c\u00b7LC", "two\nchannels",
               "correction\nboundary", "CLEAR\nC1\u2013C3"]
node_w = [0.56, 0.64, 0.50, 0.60, 0.50]
gap = (3.42 - sum(node_w)) / (len(node_w) - 1)
x = 0.04
by_top, bh = 3.200, 0.36
for i, (lab, w) in enumerate(zip(node_labels, node_w)):
    fig.add_artist(Rectangle((x / FIG_W, 1 - (by_top + bh) / FIG_H), w / FIG_W, bh / FIG_H,
                             transform=fig.transFigure, facecolor="white",
                             edgecolor=SPINE, linewidth=0.6, zorder=2))
    fig.text((x + w / 2) / FIG_W, 1 - (by_top + bh / 2) / FIG_H, lab,
             ha="center", va="center", fontsize=5.5, color=INK, linespacing=1.15, zorder=4)
    if i < len(node_labels) - 1:
        arrow = FancyArrowPatch(((x + w) / FIG_W, 1 - (by_top + bh / 2) / FIG_H),
                                ((x + w + gap) / FIG_W, 1 - (by_top + bh / 2) / FIG_H),
                                transform=fig.transFigure, arrowstyle="-|>",
                                mutation_scale=5.5, lw=0.55, color=MUTED, zorder=3,
                                shrinkA=0.5, shrinkB=0.5)
        fig.add_artist(arrow)
    x += w + gap

ftext(1.75, 3.690, "C1 coverage, C2 clean residue, C3 order averaging (K=3); zero retraining",
      fontsize=5.4, color=MUTED, style="italic", ha="center")

# =============================================================================
# Render-time geometry QA: text boxes inside canvas and non-overlapping
# =============================================================================
def qa_geometry():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts.extend(ax.texts)
    boxes = []
    issues = []
    for t in texts:
        bb = t.get_window_extent(renderer)
        x0, x1 = bb.x0 / fig.dpi, bb.x1 / fig.dpi
        y0, y1 = (FIG_H - bb.y1 / fig.dpi), (FIG_H - bb.y0 / fig.dpi)
        h, w = y1 - y0, x1 - x0
        ink = (x0 + 0.015 * w, y0 + 0.14 * h, x1 - 0.015 * w, y1 - 0.14 * h)
        boxes.append((t.get_text(), ink))
        if ink[0] < 0.005 or ink[2] > FIG_W - 0.005 or ink[1] < 0.005 or ink[3] > FIG_H - 0.005:
            issues.append(f"text outside canvas: {t.get_text()!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.01 and oy > 0.01:
                issues.append(f"text overlap: {boxes[i][0]!r} vs {boxes[j][0]!r}")
    print(f"QA: {len(boxes)} text boxes, {len(issues)} issues")
    for msg in issues:
        print("  -", msg)
    return issues


issues = qa_geometry()
fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT_PDF)
if issues:
    raise SystemExit(1)
