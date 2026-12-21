#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conceptual audit/CLEAR pipeline figure (single-column, vector PDF)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "paper" / "fig_pipeline.pdf"

fig, ax = plt.subplots(figsize=(3.45, 2.85))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

def box(x, y, w, h, text, fc, fs=6.4, weight="normal"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18",
                       linewidth=0.8, edgecolor="#4a4a4a", facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="#1a1a1a", fontweight=weight, linespacing=1.25, zorder=3)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=7, linewidth=0.8,
                                 color="#4a4a4a", zorder=1))

# 1. inputs + decomposition
box(0.35, 8.05, 9.3, 1.55,
    "Per-question dumps $(Q,G,C,M)$ + train frequency map\n"
    r"Exact decomposition: $\mathrm{Hits@1}=\mathrm{Mem}+c\cdot\mathrm{LC}$",
    "#e8f0fb", fs=6.5, weight="bold")

# 2. two channels
box(0.35, 5.55, 4.45, 1.55,
    "Channel 1: split memorization\n3-arm decontamination (WebQSP)",
    "#fdecea", fs=6.2)
box(5.20, 5.55, 4.45, 1.55,
    "Channel 2: training-side familiarity\nLLM-DID + order-shuffle ablation",
    "#eaf5ea", fs=6.2)
arrow(5.0, 8.05, 2.575, 7.10)
arrow(5.0, 8.05, 7.425, 7.10)

# 3. boundary
box(0.35, 3.05, 9.3, 1.55,
    "Boundary of correction: rank $A$ (Hits@1) vs $B$ (LC-Score)\n"
    r"against clean truth $r^*$; three regimes; matched-pool check",
    "#f3eef8", fs=6.4)
arrow(2.575, 5.55, 5.0, 4.60)
arrow(7.425, 5.55, 5.0, 4.60)

# 4. CLEAR
box(0.35, 0.55, 9.3, 1.55,
    "CLEAR: C1 coverage conditioning · C2 clean residue + power\n"
    "C3 order averaging → report card (post-hoc, no retraining)",
    "#fff4dd", fs=6.4)
arrow(5.0, 3.05, 5.0, 2.10)

fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)
