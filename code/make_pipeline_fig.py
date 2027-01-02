#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: four-panel overview (correction verdict, GNN-RAG scoring rules,
three-arm decontamination DID, and the audit-to-CLEAR pipeline).

Canvas is sized to the exact physical print width (\\columnwidth = 3.3368 in),
so matplotlib point sizes equal the final printed point sizes. Panels each tell
one story with one unit:
  (a) forest plot of Delta tau (LC-Score minus raw Hits@1 vs clean-selection
      truth) with 95% CIs from e4_judgement/e4_audit/e4_metaqa_delta_ci/
      e4_matched_pool JSONs;
  (b) GNN-RAG WebQSP Hits@1 recomputed on released pools (59.2, random-pool floor
      52.0 = 88%) versus published 87.9;
  (c) RWKV7-0.19B three-arm DID on WebQSP (mean +/- SD across 5 seeds, read from
      bullet3_did_summary.json) with the preregistered <=3pt band shaded;
  (d) audit-to-CLEAR pipeline with explicit C1 / C2 / C3 blocks.
MetaQA published-sample decomposition is cross-referenced to Fig. 2 rather than
re-plotted here.

Render-time QA checks: (1) every text box is inside the canvas, (2) no two text
boxes overlap (including tick labels), (3) every pipeline label lies strictly
inside its rectangle. Saves PDF/SVG at exact canvas size (no tight crop).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.transforms import blended_transform_factory

# --- paper-matched typography -------------------------------------------------
_ENV_FD = os.environ.get("LIBERTINE_FONT_DIR")
_CAND_FDS = ([Path(_ENV_FD)] if _ENV_FD else []) + [
    Path.home() / ".fonts_libertine",
]
for _fd in _CAND_FDS:
    for _f in ("LinLibertine_R.otf", "LinLibertine_RB.otf", "LinLibertine_RI.otf"):
        _p = _fd / _f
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

WORK = Path(os.environ.get("FIG_WORK_DIR", str(Path(__file__).resolve().parents[1])))
RES = WORK / "results"
PAPER = Path(os.environ["FIG_OUT_DIR"]) if os.environ.get("FIG_OUT_DIR") else WORK / "paper"
PAPER.mkdir(parents=True, exist_ok=True)
OUT_PDF = PAPER / "fig_pipeline.pdf"
OUT_SVG = PAPER / "fig_pipeline.svg"
OUT_PNG = Path(os.environ["FIG_PREVIEW_PNG"]) if os.environ.get("FIG_PREVIEW_PNG") else None

# --- audited numbers (no new numbers; same rounding as Table 4 / main text) ----
J = json.loads((RES / "e4_judgement.json").read_text(encoding="utf-8"))
A = json.loads((RES / "e4_audit.json").read_text(encoding="utf-8"))
M = json.loads((RES / "e4_metaqa_delta_ci.json").read_text(encoding="utf-8"))
MP = json.loads((RES / "e4_matched_pool.json").read_text(encoding="utf-8"))
B3 = json.loads((RES / "bullet3_did_summary.json").read_text(encoding="utf-8"))

d_w = J["datasets"]["webqsp"]["tau_b_canonical"]["delta"]
ci_w = A["datasets"]["webqsp"]["delta_tau_boot"]["42"]["ci"]
d_c = J["datasets"]["cwq"]["tau_b_canonical"]["delta"]
ci_c = A["datasets"]["cwq"]["delta_tau_boot"]["42"]["ci"]
d_m = M["tau_B"] - M["tau_A"]
ci_m = M["seeds"]["42"]["ci"]


def arm_pt(key):
    v = B3["arms"][key]
    return v["did_mean"] * 100.0, v["did_std"] * 100.0


vA, sA = arm_pt("A_leaked_panel")
vC, sC = arm_pt("randomdrop")
vB2, sB2 = arm_pt("decontamv")
vB, sB = arm_pt("decontam")

# GNN-RAG official reader recompute (verify_gnnrag_official.py output; n=1,628 released rows).
GN_OFF = json.loads((RES / "gnnrag_official_verification.json").read_text(encoding="utf-8"))
GN_CFG = GN_OFF["configs"]["webqsp_base"]
GN_POOL_FULL = GN_OFF["pool_projected_base"]["webqsp"]["all_released_pool_matched"]
GN_HIT_LIST = GN_CFG["recomputed_pct"]["Hit"]
GN_HIT_1ST = GN_CFG["recomputed_pct"]["H@1"]
GN_HIT_POOL = GN_POOL_FULL["hit_pool_first"] * 100.0
GN_T2_LIST = GN_CFG["published_ref_pct"]["Hit"]
GN_T2_1ST = GN_CFG["published_ref_pct"]["H@1"]
assert round(GN_HIT_LIST, 2) == 85.69 and round(GN_HIT_1ST, 2) == 80.59
assert round(GN_HIT_POOL, 2) == 65.85 and round(GN_HIT_LIST - GN_HIT_1ST, 2) == 5.10

assert round(d_w, 2) == -0.34 and round(ci_w[0], 3) == -0.411 and round(ci_w[1], 3) == -0.098
assert round(d_c, 2) == 0.32 and round(ci_c[0], 3) == 0.175 and round(ci_c[1], 3) == 0.326
assert round(d_m, 2) == -0.05 and round(ci_m[0], 3) == -0.121 and round(ci_m[1], 3) == 0.025
assert round(vA, 1) == 26.5 and round(vC, 1) == 23.4 and round(vB2, 1) == 5.5 and round(vB, 2) == -0.95


def fnum(x, nd=2, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


# --- palette ------------------------------------------------------------------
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

# Exact \columnwidth of acmart sigconf: 241.14749pt / 72.27 = 3.336757 in.
FIG_W = 241.14749 / 72.27
FIG_H = 4.92
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white", dpi=200)

CONTAIN = []  # (text artist, Rectangle patch) pairs for containment QA


def ftext(x, y, s, **kw):
    """Text placed in inches from the top-left corner of the canvas."""
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    kw.setdefault("color", INK)
    return fig.text(x / FIG_W, 1 - y / FIG_H, s, **kw)


def axes_in(left, top, w, h):
    return fig.add_axes([left / FIG_W, 1 - (top + h) / FIG_H, w / FIG_W, h / FIG_H])


def box(x, y, w, h, l1, l2, fc="white", ec=SPINE, h_color=INK, l2_color=BODY):
    rect = Rectangle((x / FIG_W, 1 - (y + h) / FIG_H), w / FIG_W, h / FIG_H,
                     transform=fig.transFigure, facecolor=fc, edgecolor=ec,
                     linewidth=0.7, zorder=2)
    fig.add_artist(rect)
    t1 = ftext(x + w / 2, y + h * 0.33, l1, ha="center", fontsize=6.2,
               fontweight="bold", color=h_color, zorder=5)
    t2 = ftext(x + w / 2, y + h * 0.70, l2, ha="center", fontsize=6.0,
               color=l2_color, zorder=5)
    CONTAIN.extend([(t1, rect), (t2, rect)])
    return rect


def harrow(x0, x1, y):
    arr = FancyArrowPatch((x0 / FIG_W, 1 - y / FIG_H), (x1 / FIG_W, 1 - y / FIG_H),
                          transform=fig.transFigure, arrowstyle="-|>",
                          mutation_scale=6.0, lw=0.75, color=BODY,
                          shrinkA=0, shrinkB=0, zorder=3)
    fig.add_artist(arr)


def varrow(x, y0, y1):
    arr = FancyArrowPatch((x / FIG_W, 1 - y0 / FIG_H), (x / FIG_W, 1 - y1 / FIG_H),
                          transform=fig.transFigure, arrowstyle="-|>",
                          mutation_scale=6.5, lw=0.8, color=BODY,
                          shrinkA=0, shrinkB=0, zorder=3)
    fig.add_artist(arr)


# =============================================================================
# Panel (a) -- correction verdict: forest plot of Delta tau (95% CI)
# =============================================================================
ftext(0.03, 0.105, "(a) Correction verdict", fontsize=7.4, fontweight="bold")
ftext(3.31, 0.105, "Δτ = τ(LC-Score) − τ(Hits@1)", fontsize=6.2, color=MUTED,
      style="italic", ha="right")

axa = axes_in(0.68, 0.195, 1.34, 0.76)
axa.set_xlim(-0.52, 0.62)
axa.set_ylim(-0.74, 2.72)
axa.set_axisbelow(True)
for gx in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
    axa.axvline(gx, color=GRID, lw=0.6, zorder=0)
axa.axvline(0.0, color=MUTED, lw=0.8, ls=(0, (4, 2.4)), zorder=1)
for s in ("top", "right", "left"):
    axa.spines[s].set_visible(False)
axa.spines["bottom"].set_color(SPINE)
axa.spines["bottom"].set_linewidth(0.8)
axa.set_yticks([])
axa.set_xticks([-0.4, 0.0, 0.4])
axa.set_xticklabels(["−0.4", "0", "0.4"], fontsize=6.3, color=BODY)
axa.tick_params(axis="x", length=2.4, width=0.7, color=SPINE, pad=1.8)

blend_a = blended_transform_factory(axa.transAxes, axa.transData)
rows = [
    (2.0, "WebQSP", "hurts", d_w, ci_w, RED),
    (1.0, "CWQ", "helps", d_c, ci_c, GREEN),
    (0.0, "MetaQA", "no leverage", d_m, ci_m, PURPLE),
]
for y, name, verdict, d, ci, col in rows:
    axa.errorbar([d], [y], xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", ms=4.4,
                 mfc=col, mec="white", mew=0.55, ecolor=col, elinewidth=1.3,
                 capsize=2.0, capthick=1.3, zorder=5)
    axa.text(-0.04, y + 0.20, name, transform=blend_a, ha="right", va="center",
             fontsize=6.9, color=INK, fontweight="bold")
    axa.text(-0.04, y - 0.28, verdict, transform=blend_a, ha="right", va="center",
             fontsize=6.1, color=col, style="italic")
    axa.text(1.05, y + 0.20, fnum(d, 2, True), transform=blend_a, ha="left",
             va="center", fontsize=6.9, color=col, fontweight="bold")
    axa.text(1.05, y - 0.28, f"[{fnum(ci[0], 3, True)}, {fnum(ci[1], 3, True)}]",
             transform=blend_a, ha="left", va="center", fontsize=6.2, color=MUTED)

ftext(0.03, 1.185, "Full 8-system panels (cross-budget LLM CWQ +0.53). MetaQA: 407 clean Qs.",
      fontsize=5.9, color=MUTED, style="italic")

# =============================================================================
# Panel (b) -- GNN-RAG reader: one released dump, three scoring rules
# =============================================================================
ftext(0.03, 1.35, "(b) GNN-RAG reader: scoring rules", fontsize=7.4, fontweight="bold")
ftext(3.31, 1.35, "WebQSP (%)", fontsize=6.2, color=MUTED,
      style="italic", ha="right")

ax2 = axes_in(0.90, 1.425, 2.35, 0.48)
ax2.set_xlim(0, 112)
ax2.set_ylim(-0.60, 3.35)
ax2.set_axisbelow(True)
for gx in (0, 25, 50, 75, 100):
    ax2.axvline(gx, color=GRID, lw=0.6, zorder=0)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.spines["left"].set_color(SPINE)
ax2.spines["bottom"].set_color(SPINE)

b_data = [
    (2.0, "List Hit", GN_HIT_LIST, GN_T2_LIST, BLUE),
    (1.0, "1st-line", GN_HIT_1ST, GN_T2_1ST, BLUE),
    (0.0, "Pool-proj.", GN_HIT_POOL, None, GREEN),
]
for y, _lab, val, pub, col in b_data:
    ax2.barh(y, val, height=0.66, color=col, alpha=0.90, edgecolor="none", zorder=3)
    if pub is not None:
        ax2.plot([pub], [y], marker="D", ms=4.6, mfc="white", mec=INK, mew=0.9, zorder=6)
    ax2.text(val + 3.4, y, f"{val:.2f}", ha="left", va="center",
             fontsize=6.5, color=col, fontweight="bold", zorder=5)

ax2.set_yticks([0, 1, 2])
ax2.set_yticklabels(["Pool-proj.", "1st-line", "List Hit"], fontsize=6.4, color=INK)
ax2.tick_params(axis="y", length=0, pad=3)
ax2.set_xticks([0, 25, 50, 75, 100])
ax2.tick_params(axis="x", labelsize=6.2, labelcolor=BODY, length=2.2, width=0.7,
                color=SPINE, pad=1.5)

ax2.text(2.5, 2.95, r"$\diamond$ pub. 85.7/80.6; list-1st gap = 5.10 pt",
         ha="left", va="center", fontsize=6.0, color=BODY, zorder=7)

ftext(0.03, 2.105, "MetaQA-3hop lookup: Mem 27.0 of 0.556 (decomposition in Fig. 2).",
      fontsize=6.1, color=MUTED, style="italic")

# =============================================================================
# Panel (c) -- RWKV7 three-arm DID (own panel, unit = DID points)
# =============================================================================
ftext(0.03, 2.25, "(c) Three-arm decontamination control", fontsize=7.4, fontweight="bold")
ftext(0.03, 2.385, "WebQSP, RWKV7-0.19B, 5 seeds (mean ± SD); green band: prereg. ≤3 pt",
      fontsize=6.0, color=MUTED)

ax3 = axes_in(0.33, 2.525, 2.98, 0.72)
ax3.set_xlim(-0.6, 3.6)
ax3.set_ylim(-6.5, 36.5)
ax3.set_axisbelow(True)
for gy in (0, 10, 20, 30):
    ax3.axhline(gy, color=GRID, lw=0.6, zorder=0)
ax3.axhspan(0, 3, color="#e6f2eb", zorder=0.5)
ax3.axhline(0, color=SPINE, lw=0.9, zorder=1)
ax3.axhline(3, color=GREEN, lw=0.85, ls=(0, (3.5, 2.2)), zorder=2)
for s in ("top", "right"):
    ax3.spines[s].set_visible(False)
ax3.spines["left"].set_color(SPINE)
ax3.spines["bottom"].set_color(SPINE)

arm_vals = [("A", "leaked", vA, sA, RED, f"{vA:.1f}"),
            ("C", "random", vC, sC, RED, f"{vC:.1f}"),
            ("B2", "decon-v", vB2, sB2, GREEN, f"{vB2:.1f}"),
            ("B", "decon", vB, sB, GREEN, fnum(vB, 2))]
for i, (lab, sub, v, sd, col, vtxt) in enumerate(arm_vals):
    ax3.bar(i, v, width=0.52, color=col, edgecolor="none", zorder=3)
    ax3.errorbar([i], [v], yerr=[[sd], [sd]], fmt="none", ecolor="#3b4654",
                 elinewidth=0.85, capsize=2.4, capthick=0.85, zorder=5)
    ytxt = (v + sd + 1.1) if v >= 0 else (v + sd + 0.9)
    ax3.text(i, ytxt, vtxt, ha="center", va="bottom", fontsize=6.8, color=INK,
             fontweight="bold", zorder=7,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.92))

ax3.set_yticks([0, 10, 20, 30])
ax3.set_yticklabels(["0", "10", "20", "30"], fontsize=6.3, color=BODY)
ax3.tick_params(axis="y", length=2.2, width=0.7, color=SPINE, pad=1.5)
ax3.set_xticks(range(len(arm_vals)))
ax3.set_xticklabels([f"{lab}\n{sub}" for lab, sub, *_ in arm_vals],
                    fontsize=6.4, color=INK, linespacing=1.1)
ax3.tick_params(axis="x", length=0, pad=2.5)

# =============================================================================
# Panel (d) -- audit -> CLEAR pipeline (straight lines, square boxes)
# =============================================================================
ftext(0.03, 3.655, "(d) Audit-to-CLEAR pipeline", fontsize=7.4, fontweight="bold")
ftext(3.31, 3.655, "zero retraining", fontsize=6.2, color=GREEN,
      style="italic", ha="right")

by_top, bh = 3.775, 0.32
w_chain = [0.96, 1.12, 0.96]
gap = (3.28 - sum(w_chain)) / 2
x = 0.03
centers = []
for i, (w, l1, l2) in enumerate(zip(w_chain,
                                    ["Per-question dumps", "Exact decomposition", "Two channels"],
                                    ["pools, gold, picks", "Hits@1 = Mem+c·LC-Score", "correction boundary"])):
    box(x, by_top, w, bh, l1, l2)
    centers.append(x + w / 2)
    if i < 2:
        harrow(x + w + 0.01, x + w + gap - 0.01, by_top + bh / 2)
    x += w + gap

varrow(1.67, by_top + bh + 0.01, 4.245)

ctop = 4.25
outer = Rectangle((0.03 / FIG_W, 1 - (ctop + 0.60) / FIG_H), 3.28 / FIG_W, 0.60 / FIG_H,
                  transform=fig.transFigure, facecolor="#f8fafc", edgecolor="#9db8ac",
                  linewidth=0.8, zorder=1)
fig.add_artist(outer)
t_hdr = ftext(1.67, ctop + 0.10, "CLEAR report card (saved predictions only)",
              ha="center", fontsize=6.2, fontweight="bold", color=GREEN, zorder=5)
CONTAIN.append((t_hdr, outer))

inner_w, inner_gap = 0.97, 0.115
ix = 0.03 + (3.28 - (3 * inner_w + 2 * inner_gap)) / 2
for l1, l2 in (("C1: coverage", "report (c, r)"),
               ("C2: clean $r^*$", "+ rank intervals"),
               ("C3: shuffling", "avg. K=3 orders")):
    box(ix, ctop + 0.19, inner_w, 0.34, l1, l2, fc="white", ec="#8ba899",
        h_color=INK, l2_color=BODY)
    ix += inner_w + inner_gap


# =============================================================================
# Render-time geometry QA
# =============================================================================
def all_texts():
    out = [t for t in fig.texts if t.get_visible()]
    for ax in fig.axes:
        out.extend(t for t in ax.texts if t.get_visible())
        if ax.axison:
            out.extend(t for t in ax.get_xticklabels() + ax.get_yticklabels()
                       if t.get_visible() and t.get_text())
    return out


def qa_geometry():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    issues = []
    boxes = []
    for t in all_texts():
        bb = t.get_window_extent(renderer)
        # convert to top-left inch coordinates
        x0, x1 = bb.x0 / dpi, bb.x1 / dpi
        y0, y1 = (FIG_H - bb.y1 / dpi), (FIG_H - bb.y0 / dpi)
        boxes.append((t.get_text(), (x0, y0, x1, y1), bb))
        if x0 < 0.01 or y0 < 0.01 or x1 > FIG_W - 0.01 or y1 > FIG_H - 0.01:
            issues.append(f"text outside canvas ({x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}): {t.get_text()!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.008 and oy > 0.008:
                issues.append(f"text overlap ({ox:.3f}x{oy:.3f} in): {boxes[i][0]!r} vs {boxes[j][0]!r}")
    for t, rect in CONTAIN:
        tb = t.get_window_extent(renderer)
        rb = rect.get_window_extent(renderer)
        if tb.x0 < rb.x0 + 1 or tb.x1 > rb.x1 - 1 or tb.y0 < rb.y0 + 1 or tb.y1 > rb.y1 - 1:
            issues.append(f"text not contained in box: {t.get_text()!r}")
    print(f"QA: {len(boxes)} text boxes, {len(CONTAIN)} containment checks, {len(issues)} issues")
    for msg in issues:
        print("  -", msg)
    return issues


issues = qa_geometry()
fig.savefig(OUT_PDF, format="pdf")
fig.savefig(OUT_SVG, format="svg")
if OUT_PNG is not None:
    fig.savefig(OUT_PNG, dpi=600, format="png")
print("wrote", OUT_PDF)
if issues:
    raise SystemExit(1)
