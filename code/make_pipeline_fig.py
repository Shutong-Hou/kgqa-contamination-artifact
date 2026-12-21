#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: audit + CLEAR pipeline (single-column, publication-grade vector).

Design: four numbered stage cards on a vertical flow; stage 2 splits into the
two measurement channels and stage 3 summarizes the three benchmark regimes.
All geometry is explicit, with uniform card/header padding, and a render-time
geometry check verifies that every text box stays inside its card and that no
two text boxes overlap. Typography matches the ACM paper (Linux Libertine);
all glyphs are plain text (no mathtext scripts), so every rendered glyph is at
least 5.7 pt at the standalone size and >= 5.4 pt at \\columnwidth.
Exports PDF (editable TrueType), editable-text SVG, and a 600-dpi PNG for QA.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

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
OUT_PDF = WORK / "paper" / "fig_pipeline.pdf"
OUT_SVG = WORK / "paper" / "fig_pipeline.svg"
OUT_PNG = Path(r"C:\temp\fig_pipeline_preview.png")

# --- palette (muted, color-blind-safe, harmonized with Fig. 2/3) --------------
INK = "#1c2733"
BODY = "#3d4a5c"
MUTED = "#5b687e"
LINE = "#d7dee8"
ARROW = "#8a99ad"

BLUE = "#2f6db3"; BLUE_BG = "#eef4fb"; BLUE_BD = "#c4d8ef"
RED = "#b03a2e";  RED_BG = "#fdf1ef";  RED_BD = "#f0c8c2"
GREEN = "#1e8456"; GREEN_BG = "#ecf7f1"; GREEN_BD = "#bfe2d0"
PURPLE = "#7d3c98"; PURPLE_BG = "#f5effa"; PURPLE_BD = "#ddc8ea"
AMBER = "#9a6a08"; AMBER_BG = "#fdf7e8"; AMBER_BD = "#ecd9a6"

# vertical layout (y-units; 106 units = 3.72 in, 1 unit = 2.527 pt)
S1_Y0, S1_Y1 = 87.9, 104.0
S2_Y0, S2_Y1 = 55.0, 84.9
S3_Y0, S3_Y1 = 30.2, 52.0
S4_Y0, S4_Y1 = 2.0, 27.2

fig, ax = plt.subplots(figsize=(3.5, 3.72))
ax.set_xlim(0, 100)
ax.set_ylim(0, 106)
ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)

_RECTS = []   # (x, y, w, h, fc) for every card/pill, used by the geometry QA
_CHIPS = []   # (cx, cy, r)


def card(x, y, w, h, fc, ec, lw=0.9, radius=1.4):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={radius}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    _RECTS.append((x, y, w, h, fc))
    return p


def accent_bar(x, y, h, color, w=1.15):
    ax.add_patch(Rectangle((x, y + 1.4), w, h - 2.8, facecolor=color,
                            edgecolor="none", zorder=3))


def chip(cx, cy, n, color, r=3.05):
    ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="white",
                        linewidth=1.1, zorder=4))
    ax.text(cx, cy - 0.05, str(n), ha="center", va="center", color="white",
            fontsize=7.4, fontweight="bold", zorder=5)
    _CHIPS.append((cx, cy, r))


def connector(y_top, y_bot, x=50.0):
    ax.add_patch(FancyArrowPatch((x, y_top), (x, y_bot),
                                 arrowstyle="-|>", mutation_scale=10.5,
                                 linewidth=1.15, color=ARROW, zorder=1))


def text(x, y, s, size=6.7, color=BODY, weight="normal", ha="left",
         va="center", style="normal", zorder=6):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha,
            va=va, fontstyle=style, zorder=zorder, linespacing=1.3)


# =============================================================================
# Stage 1 — inputs + exact identity  (87.5 .. 104.0)
# =============================================================================
card(4, S1_Y0, 92, S1_Y1 - S1_Y0, BLUE_BG, BLUE_BD)
accent_bar(4, S1_Y0, S1_Y1 - S1_Y0, BLUE)
chip(10.6, 99.45, 1, BLUE)
text(16.2, 99.5, "Inputs & exact decomposition", 7.7, INK, "bold")
text(16.2, 95.9, "Per-question dumps (Q, G, C, M) + train frequency map",
     6.6, BODY)
# formula pill: the pill carries the emphasis; plain Libertine bold keeps one
# uniform weight and avoids STIX/Libertine mixing
card(20.5, 89.1, 59, 4.2, "white", BLUE_BD, lw=0.8, radius=1.0)
text(50, 91.2, "Hits@1 = Mem + c · LC-Score",
     7.3, BLUE, "bold", ha="center")

connector(S1_Y0, S2_Y1)

# =============================================================================
# Stage 2 — two channels  (54.8 .. 84.7)
# =============================================================================
card(4, S2_Y0, 92, S2_Y1 - S2_Y0, "#fbfcfe", LINE, lw=0.9)
chip(10.6, 80.35, 2, "#34495e")
text(16.2, 80.4, "Two parallel measurement channels", 7.7, INK, "bold")

# left channel
card(6.5, 56.8, 42.5, 19.8, RED_BG, RED_BD, lw=0.85)
accent_bar(6.5, 56.8, 19.8, RED, w=1.0)
text(9.2, 74.3, "Channel 1: split memory", 6.9, RED, "bold")
text(9.2, 71.0, "train-frequency Mem lookup;", 6.35)
text(9.2, 67.9, "quasi-causal three-arm", 6.35)
text(9.2, 64.8, "decontamination control", 6.35)
text(9.2, 61.7, "(WebQSP, five seeds)", 6.35, MUTED, style="italic")
text(9.2, 58.6, "ΔBC = 27.42 pt", 6.5, RED, "bold")

# right channel
card(51.0, 56.8, 42.5, 19.8, GREEN_BG, GREEN_BD, lw=0.85)
accent_bar(51.0, 56.8, 19.8, GREEN, w=1.0)
text(53.7, 74.3, "Channel 2: familiarity", 6.9, GREEN, "bold")
text(53.7, 71.0, "zero-training LLM-DID", 6.35)
text(53.7, 67.9, "(WebQSP / CWQ);", 6.35)
text(53.7, 64.8, "order-shuffle ablation", 6.35)
text(53.7, 61.7, "bounds the position prior", 6.35)
text(53.7, 58.6, "33–65% position share", 6.5, GREEN, "bold")

connector(S2_Y0, S3_Y1)

# =============================================================================
# Stage 3 — boundary of correction  (30.3 .. 51.6)
# =============================================================================
card(4, S3_Y0, 92, S3_Y1 - S3_Y0, PURPLE_BG, PURPLE_BD)
accent_bar(4, S3_Y0, S3_Y1 - S3_Y0, PURPLE)
chip(10.6, 47.45, 3, PURPLE)
text(16.2, 47.5, "Boundary of correction", 7.7, INK, "bold")
text(16.2, 43.9,
     "Δτ = τ(LC-Score) − τ(Hits@1) on clean truth", 6.3, BODY)

# three outcome pills: one per benchmark regime; every pill carries the
# signed effect so the three verdicts are directly comparable
_outcomes = [
    (16.2, RED, RED_BG, RED_BD, "WebQSP", "worsens · Δτ = −0.34"),
    (42.7, GREEN, GREEN_BG, GREEN_BD, "CWQ", "helps · Δτ = +0.53"),
    (69.2, "#5d6d7e", "#f4f6f8", "#d5dce4", "MetaQA", "neutral · Δτ = −0.05"),
]
for _x, _col, _bg, _bd, _name, _verdict in _outcomes:
    card(_x, 34.1, 24.3, 6.7, _bg, _bd, lw=0.85, radius=1.0)
    text(_x + 12.15, 38.5, _name, 6.35, _col, "bold", ha="center")
    text(_x + 12.15, 35.6, _verdict, 6.0, _col, ha="center")

text(50, 31.9,
     "CWQ: matched-pool LLM panel; MetaQA: n = 407 clean questions, underpowered",
     5.7, MUTED, style="italic", ha="center")

connector(S3_Y0, S4_Y1)

# =============================================================================
# Stage 4 — CLEAR protocol  (2.0 .. 27.1)
# =============================================================================
card(4, S4_Y0, 92, S4_Y1 - S4_Y0, AMBER_BG, AMBER_BD)
accent_bar(4, S4_Y0, S4_Y1 - S4_Y0, AMBER)
chip(10.6, 22.65, 4, AMBER)
text(16.2, 22.7, "CLEAR post-hoc protocol", 7.7, INK, "bold")

steps = [
    (6.5,  "C1: Coverage", "r = Hits@1 / c"),
    (36.25, "C2: Clean residue", "r* + rank CIs"),
    (66.0, "C3: Order averaging", "K = 3 orders"),
]
for x, title, sub in steps:
    card(x, 10.9, 27.5, 8.0, "white", AMBER_BD, lw=0.85, radius=1.1)
    text(x + 13.75, 16.2, title, 6.55, AMBER, "bold", ha="center")
    text(x + 13.75, 12.85, sub, 6.2, BODY, ha="center")

text(50, 7.8, "reproducible report card  ·  no retraining  ·  no benchmark rewrite",
     6.4, "#6e5418", style="italic", ha="center")
text(50, 4.5, "diagnosis (Mem / exposure / position) kept separate from ranking",
     6.1, MUTED, ha="center")


# --- render-time geometry QA --------------------------------------------------
def qa_geometry():
    """Check text boxes against their smallest containing card and each other."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    boxes = []
    issues = []
    for t in ax.texts:
        bb = t.get_window_extent(renderer).transformed(inv)
        # The Matplotlib text box includes full line leading; shrink it to an
        # approximate ink box (cap height to descender) before overlap tests.
        hh = bb.y1 - bb.y0
        ww = bb.x1 - bb.x0
        ink = (bb.x0 + 0.02 * ww, bb.y0 + 0.15 * hh,
               bb.x1 - 0.02 * ww, bb.y1 - 0.15 * hh)
        boxes.append((t.get_text(), ink))
        cx, cy = 0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)
        cands = [r for r in _RECTS
                 if r[0] <= cx <= r[0] + r[2] and r[1] <= cy <= r[1] + r[3]]
        if not cands:
            issues.append(f"text outside every card: {t.get_text()!r}")
            continue
        x0, y0, w, h, _ = min(cands, key=lambda r: r[2] * r[3])
        pad = 0.12
        if (ink[0] < x0 + pad or ink[2] > x0 + w - pad
                or ink[1] < y0 + pad or ink[3] > y0 + h - pad):
            issues.append(
                f"text overflows card: {t.get_text()!r} "
                f"ink=({ink[0]:.2f},{ink[1]:.2f},{ink[2]:.2f},{ink[3]:.2f}) "
                f"card=({x0},{y0},{x0 + w},{y0 + h})")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.05 and oy > 0.05:
                issues.append(
                    f"text overlap: {boxes[i][0]!r} vs {boxes[j][0]!r} "
                    f"({ox:.2f} x {oy:.2f})")
    for cx, cy, r in _CHIPS:
        cands = [rc for rc in _RECTS
                 if rc[0] <= cx <= rc[0] + rc[2] and rc[1] <= cy <= rc[1] + rc[3]]
        x0, y0, w, h, _ = min(cands, key=lambda rc: rc[2] * rc[3])
        if cy + r > y0 + h - 0.8 or cy - r < y0 + 0.8:
            issues.append(f"chip at ({cx},{cy}) too close to card edge")
    print(f"QA: {len(boxes)} text boxes, {len(issues)} issues")
    for msg in issues:
        print("  -", msg)
    return issues


qa_geometry()

fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.03)
print("wrote", OUT_PDF)
print("wrote", OUT_SVG)
print("wrote", OUT_PNG)
