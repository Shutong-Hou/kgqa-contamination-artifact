#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Paper Figures 2 and 3 (reads audited result files directly).

fig1_decomposition.pdf : Hits@1 = Mem + c*LC stacked bars, R1 pools.
fig2_regime.pdf        : delta-tau vs tau_A, 3 benchmarks (CI bars) + within-benchmark
                         buckets (squares) from e4_buckets.json, least-squares line.

Typography and palette match Figure 1 (Linux Libertine O; muted, color-blind-safe
red/blue/green/purple family). Negative residuals in the decomposition are drawn
as hatched caps subtracted from Mem, with a net-level tick and the solid bar
height equal to Hits@1. All glyphs are plain text (no mathtext scripts), so the
final-size type stays above 5 pt.
"""
import csv
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch

# --- paper-matched typography (same font stack as Figure 1) -------------------
_FONT_DIR = Path(os.environ.get("LIBERTINE_FONT_DIR", str(Path.home() / ".fonts_libertine")))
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
PAPER = WORK / "paper"

INK = "#1c2733"
BODY = "#3d4a5c"
MUTED = "#5b687e"
GRID = "#dfe5ec"
SPINE = "#b8c2cf"
RED = "#b03a2e"
BLUE = "#2f6db3"
GREEN = "#1e8456"
PURPLE = "#7d3c98"

rows = list(csv.DictReader(open(RES / "e2_results.csv", encoding="utf-8")))
R1 = {"webqsp": 100, "cwq": 200, "metaqa": 100}
ORDER = ["indomain_0.19B", "qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
LABEL = {"indomain_0.19B": "0.19B", "qwen2.5-7b": "Qwen2.5-7B",
         "qwen3-4b": "Qwen3-4B", "llama3.2-3b": "Llama3.2-3B"}


def style_axes(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, alpha=1.0, lw=0.6)
    for s in ax.spines.values():
        s.set_color(SPINE)
        s.set_linewidth(0.8)
    ax.tick_params(colors=SPINE, labelcolor=INK, width=0.8, length=3)


# ---------------- Figure 2: exact decomposition ----------------
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55), sharey=True)
for ax, ds in zip(axes, ("webqsp", "cwq", "metaqa")):
    sel = [r for r in rows if r["dataset"] == ds
           and ((r["pool"] == "full" and ds == "cwq") or
                (r["pool"].isdigit() and int(r["pool"]) == R1[ds]))
           and r["model"] in ORDER]
    sel.sort(key=lambda r: ORDER.index(r["model"]))
    mems = [float(r["mem_all"]) for r in sel]
    lcs = [float(r["lc_score"]) * float(r["cov_all"]) for r in sel]
    hits = [float(r["hit_all"]) for r in sel]
    for m, l, h in zip(mems, lcs, hits):
        assert abs(m + l - h) < 2e-3, (ds, m, l, h)
    for i, (m, l, h) in enumerate(zip(mems, lcs, hits)):
        if l >= 0:
            ax.bar(i, m, 0.62, color=RED, alpha=0.92, zorder=2)
            ax.bar(i, l, 0.62, bottom=m, color=BLUE, alpha=0.90, zorder=2)
            ax.text(i, h + 0.012, f"{h:.3f}", ha="center", va="bottom",
                    fontsize=8.2, color=INK)
            if l >= 0.033:
                ax.text(i, m + l / 2, f"{l:+.2f}", ha="center", va="center",
                        fontsize=7.9, color="white", fontweight="bold", zorder=5)
        else:
            # Mem bar, then a hatched cap from Hits@1 up to Mem: the solid red
            # height is the net Hits@1 and the cap is the negative residual.
            ax.bar(i, m, 0.62, color=RED, alpha=0.92, zorder=2)
            ax.bar(i, -l, 0.62, bottom=h, facecolor="#e3edf9", edgecolor=BLUE,
                   hatch="///", linewidth=0.7, zorder=3)
            ax.plot([i - 0.34, i + 0.34], [h, h], color=INK, lw=1.1,
                    zorder=6, solid_capstyle="butt")
            ax.text(i, h - 0.012, f"{h:.3f}", ha="center", va="top",
                    fontsize=8.2, color="white", fontweight="bold", zorder=7)
            ax.text(i, (h + m) / 2, f"{l:+.2f}", ha="center", va="center",
                    fontsize=7.9, color=BLUE, fontweight="bold", zorder=8,
                    bbox=dict(facecolor="#e3edf9", edgecolor="none",
                              pad=0.6, alpha=0.95))
    ax.set_xticks(range(len(sel)))
    ax.set_xticklabels([f"{LABEL[r['model']]}\nMem {float(r['mem_all']):.2f}"
                        for r in sel], fontsize=8.2)
    ax.set_title({"webqsp": "WebQSP (pool100)", "cwq": "CWQ (pool200)",
                  "metaqa": "MetaQA-3hop (pool100, published sample)"}[ds],
                 fontsize=10.5, color=INK, pad=6)
    ax.set_ylim(0, 0.62)
    if ds == "metaqa":
        ax.annotate("Mem 27.0 = half of\npublished score 0.556",
                    xy=(2.0, 0.276), xytext=(2.48, 0.45),
                    ha="center", va="center", fontsize=9.2, color=RED,
                    fontweight="bold", zorder=9,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.9,
                                    shrinkA=4, shrinkB=2))
    style_axes(ax)
    ax.tick_params(axis="y", labelsize=8.8)
    ax.tick_params(axis="x", labelsize=8.2)

axes[0].set_ylabel("Hits@1", fontsize=10, color=INK)
handles = [Patch(facecolor=RED, alpha=0.92, label="Mem (memory channel)"),
           Patch(facecolor=BLUE, alpha=0.90, label="c·LC (residual selection)")]
axes[0].legend(handles=handles, fontsize=8.2, loc="upper right",
               framealpha=0.95, edgecolor=SPINE)
fig.suptitle("Exact decomposition Hits@1 = Mem + c · LC "
             "(solid bar = Hits@1; LLM bars share pools per budget)",
             fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(PAPER / "fig1_decomposition.pdf", bbox_inches="tight")
fig.savefig(PAPER / "fig1_decomposition.svg", bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 3: boundary of correction ----------------
J = json.load(open(RES / "e4_judgement.json", encoding="utf-8"))
M = json.load(open(RES / "e4_metaqa_delta_ci.json", encoding="utf-8"))
B = json.load(open(RES / "e4_buckets.json", encoding="utf-8"))
A = json.load(open(RES / "e4_audit.json", encoding="utf-8"))

pts = []  # (label, tau_A, delta, lo, hi, kind)
for ds, name in (("webqsp", "WebQSP"), ("cwq", "CWQ"), ("metaqa", "MetaQA")):
    c = J["datasets"][ds]["tau_b_canonical"]
    if ds == "metaqa":
        boot = list(M["seeds"].values())
        lo = min(b["ci"][0] for b in boot)
        hi = max(b["ci"][1] for b in boot)
        tau_a, tau_b = M["tau_A"], M["tau_B"]
    else:
        boots = list(A["datasets"][ds]["delta_tau_boot"].values())
        lo = min(b["ci"][0] for b in boots)
        hi = max(b["ci"][1] for b in boots)
        tau_a, tau_b = c["A"], c["B"]
    pts.append((name, tau_a, tau_b - tau_a, lo, hi, "benchmark"))
for k, v in B["webqsp_buckets"].items():
    if v["n_clean"] >= 50 and not k.startswith("pool"):
        pts.append((k.replace("qlen_", "len:"), v["tau_A"], v["delta"],
                    v["delta"], v["delta"], "bucket"))
for k, v in B["cwq_buckets"].items():
    if v["n_clean"] >= 50 and not k.endswith("hop=-1"):
        pts.append(("CWQ " + k, v["tau_A"], v["delta"], v["delta"],
                    v["delta"], "bucket"))

fig, ax = plt.subplots(figsize=(6.4, 4.3))
bpts = [p for p in pts if p[5] == "benchmark"]
kpts = [p for p in pts if p[5] == "bucket"]
xs = [p[1] for p in pts]
ys = [p[2] for p in pts]
bench_off = {"WebQSP": (-12, -16, "right"), "CWQ": (12, 9, "left"),
             "MetaQA": (12, 9, "left")}
for (name, x, y, lo, hi, _), col in zip(bpts, [RED, GREEN, PURPLE]):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=10.5,
                capsize=5, color=col, ecolor=col, elinewidth=1.6, zorder=4)
    dx, dy, ha = bench_off.get(name, (12, 9, "left"))
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy),
                fontsize=10.5, fontweight="bold", color=INK, ha=ha, zorder=6)
bucket_off = {"len:short": (-8, 10, "right"), "hop=1": (-8, -16, "right"),
              "len:long": (8, 10, "left"), "len:mid": (8, 11, "left")}
for name, x, y, lo, hi, _ in kpts:
    ax.plot(x, y, "s", ms=6.5, color=BLUE, alpha=0.8, zorder=3)
    dx, dy, ha = bucket_off.get(name, (8, -14, "left"))
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy),
                fontsize=9.6, color=BLUE, ha=ha, zorder=5)
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
sxx = sum((x - mx) ** 2 for x in xs)
sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
syy = sum((y - my) ** 2 for y in ys)
slope = sxy / sxx
inter = my - slope * mx
r = sxy / math.sqrt(sxx * syy)
xx = [min(xs) - 0.2, max(xs) + 0.16]
ax.plot(xx, [slope * v + inter for v in xx], "--", color="#6b7280",
        lw=1.1, zorder=2)
ax.axhline(0, color="#6b7280", lw=0.7, alpha=0.6, zorder=1)
r_txt = f"{r:.2f}".replace("-", "−")
ax.text(0.03, 0.05, f"r(Δτ, τ(Hits@1)) = {r_txt}   "
        f"(3 benchmarks + {len(kpts)} buckets)",
        transform=ax.transAxes, fontsize=10.5, color=INK)
ax.set_xlabel("raw-ranking agreement with clean truth, τ(Hits@1)",
              fontsize=10.5, color=INK)
ax.set_ylabel("correction effect, Δτ = τ(LC-Score) − τ(Hits@1)",
              fontsize=10.5, color=INK)
ax.set_title("Correction benefit tracks the leaderboard's initial error",
             fontsize=11, color=INK, pad=8)
ax.set_xlim(min(xs) - 0.22, max(xs) + 0.18)
ax.set_ylim(-0.48, 0.41)
style_axes(ax, grid_axis="both")
ax.tick_params(labelsize=9.6)
fig.tight_layout()
fig.savefig(PAPER / "fig2_regime.pdf", bbox_inches="tight")
fig.savefig(PAPER / "fig2_regime.svg", bbox_inches="tight")
plt.close(fig)

print("fig2 + fig3 written; n_points=%d r=%.4f slope=%.4f" % (len(pts), r, slope))
for p in pts:
    print("%-24s tau_A=%+.4f delta=%+.4f" % (p[0].replace("\n", " "), p[1], p[2]))
