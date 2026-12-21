#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: audit + CLEAR pipeline (single-column, publication-grade vector).

Design: numbered stage cards on a vertical flow; stage 2 splits into the two
measurement channels. All geometry is explicit so text never relies on auto
layout. The coordinate system is compact (106 y-units over a 3.72-in figure)
so the figure fits the SIGIR page budget at \\columnwidth without shrinking
type below ~5.7 pt. Exports PDF (editable TrueType) and 300-dpi PNG for QA.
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
})

WORK = Path(__file__).resolve().parents[1]
OUT_PDF = WORK / "paper" / "fig_pipeline.pdf"
OUT_PNG = Path(r"C:\temp\fig_pipeline_preview.png")

# --- palette (muted, color-blind-safe, harmonized with Fig. 2/3) --------------
INK = "#1c2733"
BODY = "#3d4a5c"
MUTED = "#66738a"
LINE = "#d7dee8"
ARROW = "#93a1b5"

BLUE = "#2f6db3"; BLUE_BG = "#eef4fb"; BLUE_BD = "#c4d8ef"
RED = "#b03a2e";  RED_BG = "#fdf1ef";  RED_BD = "#f0c8c2"
GREEN = "#1e8456"; GREEN_BG = "#ecf7f1"; GREEN_BD = "#bfe2d0"
PURPLE = "#7d3c98"; PURPLE_BG = "#f5effa"; PURPLE_BD = "#ddc8ea"
AMBER = "#9a6a08"; AMBER_BG = "#fdf7e8"; AMBER_BD = "#ecd9a6"

fig, ax = plt.subplots(figsize=(3.5, 3.72))
ax.set_xlim(0, 100)
ax.set_ylim(0, 106)
ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)


def card(x, y, w, h, fc, ec, lw=0.9, radius=1.4):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={radius}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    return p


def accent_bar(x, y, h, color, w=1.15):
    ax.add_patch(Rectangle((x, y + 1.4), w, h - 2.8, facecolor=color,
                            edgecolor="none", zorder=3))


def chip(cx, cy, n, color, r=3.05):
    ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="white",
                        linewidth=1.1, zorder=4))
    ax.text(cx, cy - 0.05, str(n), ha="center", va="center", color="white",
            fontsize=7.4, fontweight="bold", zorder=5)


def connector(y_top, y_bot, x=50.0):
    ax.add_patch(FancyArrowPatch((x, y_top), (x, y_bot),
                                 arrowstyle="-|>", mutation_scale=8.5,
                                 linewidth=1.1, color=ARROW, zorder=1))


def text(x, y, s, size=6.7, color=BODY, weight="normal", ha="left",
         va="center", style="normal", zorder=6):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha,
            va=va, fontstyle=style, zorder=zorder, linespacing=1.3)


# =============================================================================
# Stage 1 — inputs + exact identity  (88.5 .. 104)
# =============================================================================
card(4, 88.5, 92, 15.5, BLUE_BG, BLUE_BD)
accent_bar(4, 88.5, 15.5, BLUE)
chip(10.6, 99.0, 1, BLUE)
text(16.2, 99.1, "Inputs & exact decomposition", 7.7, INK, "bold")
text(16.2, 95.6, "Per-question dumps $(Q,G,C,M)$ + train frequency map",
     6.6, BODY)
# formula pill (plain Libertine bold keeps a uniform weight; the pill carries
# the emphasis instead of mixing unsupported mathtext-bold segments)
card(20.5, 89.4, 59, 4.2, "white", BLUE_BD, lw=0.8, radius=1.0)
text(50, 91.5, "Hits@1 = Mem + c · LC-Score",
     7.3, BLUE, "bold", ha="center")

connector(88.5, 85.7)

# =============================================================================
# Stage 2 — two channels  (55.5 .. 84.5)
# =============================================================================
card(4, 55.5, 92, 29.0, "#fbfcfe", LINE, lw=0.9)
chip(10.6, 81.1, 2, "#34495e")
text(16.2, 81.2, "Two parallel measurement channels", 7.7, INK, "bold")

# left channel
card(6.5, 57.6, 42.5, 20.6, RED_BG, RED_BD, lw=0.85)
accent_bar(6.5, 57.6, 20.6, RED, w=1.0)
text(9.2, 75.8, "Channel 1 · split memory", 6.9, RED, "bold")
text(9.2, 72.3, "train-frequency Mem lookup;", 6.35)
text(9.2, 69.4, "quasi-causal three-arm", 6.35)
text(9.2, 66.5, "decontamination control", 6.35)
text(9.2, 63.6, "(WebQSP, five seeds)", 6.35, MUTED, style="italic")
text(9.2, 60.6, r"$\Delta_{BC}=27.4$ pt", 6.4, RED, "bold")

# right channel
card(51.0, 57.6, 42.5, 20.6, GREEN_BG, GREEN_BD, lw=0.85)
accent_bar(51.0, 57.6, 20.6, GREEN, w=1.0)
text(53.7, 75.8, "Channel 2 · familiarity", 6.9, GREEN, "bold")
text(53.7, 72.3, "zero-training LLM-DID", 6.35)
text(53.7, 69.4, "(WebQSP / CWQ); order-", 6.35)
text(53.7, 66.5, "shuffle ablation bounds", 6.35)
text(53.7, 63.6, "the position prior", 6.35)
text(53.7, 60.6, "33–65% position share", 6.4, GREEN, "bold")

connector(55.5, 52.7)

# =============================================================================
# Stage 3 — boundary of correction  (36.0 .. 51.8)
# =============================================================================
card(4, 36.0, 92, 15.8, PURPLE_BG, PURPLE_BD)
accent_bar(4, 36.0, 15.8, PURPLE)
chip(10.6, 48.5, 3, PURPLE)
text(16.2, 48.6, "Boundary of correction", 7.7, INK, "bold")
text(16.2, 45.7, r"Rank $A$ (Hits@1) vs $B$ (LC-Score) vs clean truth $r^*$",
     6.6, BODY)

# three outcome pills: one per benchmark regime
_outcomes = [
    (16.2, RED, RED_BG, RED_BD, "WebQSP", "rank worsens"),
    (42.7, GREEN, GREEN_BG, GREEN_BD, "CWQ", r"helps, $\Delta\tau=+0.53$"),
    (69.2, "#5d6d7e", "#f4f6f8", "#d5dce4", "MetaQA", "neutral · low power"),
]
for _x, _col, _bg, _bd, _name, _verdict in _outcomes:
    card(_x, 39.4, 24.3, 4.6, _bg, _bd, lw=0.85, radius=1.0)
    text(_x + 12.15, 42.55, _name, 6.35, _col, "bold", ha="center")
    text(_x + 12.15, 40.55, _verdict, 5.75, _col, ha="center")

text(50, 37.5,
     "CWQ matched LLM panel; MetaQA residue underpowered (n = 407)",
     5.7, MUTED, style="italic", ha="center")

connector(36.0, 33.3)

# =============================================================================
# Stage 4 — CLEAR protocol  (2.2 .. 32.4)
# =============================================================================
card(4, 2.2, 92, 30.2, AMBER_BG, AMBER_BD)
accent_bar(4, 2.2, 30.2, AMBER)
chip(10.6, 29.8, 4, AMBER)
text(16.2, 29.9, "CLEAR post-hoc protocol", 7.7, INK, "bold")

steps = [
    (6.5,  "C1 · Coverage", r"$r=\mathrm{Hits@1}/c$"),
    (36.25, "C2 · Clean residue", r"$r^*$ + rank CIs"),
    (66.0, "C3 · Order averaging", "K = 3 orders"),
]
for x, title, sub in steps:
    card(x, 12.6, 27.5, 11.6, "white", AMBER_BD, lw=0.85, radius=1.1)
    text(x + 13.75, 21.5, title, 6.55, AMBER, "bold", ha="center")
    text(x + 13.75, 17.9, sub, 6.2, BODY, ha="center")

text(50, 7.9, "reproducible report card  ·  no retraining  ·  no benchmark rewrite",
     6.4, "#6e5418", style="italic", ha="center")
text(50, 4.6, "diagnosis (Mem / exposure / position) kept separate from ranking",
     6.1, MUTED, ha="center")

fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.03)
print("wrote", OUT_PDF)
print("wrote", OUT_PNG)
