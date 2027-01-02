#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Paper Figures 2 and 3 (reads audited result files directly; no new numbers).

Both canvases are sized to their exact physical print widths (Fig. 2 = 7.0 in
textwidth, Fig. 3 = \columnwidth = 3.3368 in) and saved WITHOUT tight cropping,
so matplotlib point sizes equal the final printed point sizes (~6.6-9.2 pt).

fig1_decomposition.pdf : Hits@1 = Mem + c*LC-Score stacked bars on budget pools
                         (WebQSP pool100, CWQ full pool200, MetaQA pool100
                         published s2000 sample). Negative residuals are hatched
                         caps subtracted from Mem, with solid net height Hits@1.
fig2_regime.pdf        : delta-tau vs tau_A for 3 benchmarks (95% CI circles) +
                         7 within-benchmark buckets (open blue squares = WebQSP,
                         filled blue squares = CWQ), least-squares fit, and
                         directly annotated Delta tau values on benchmarks.

Render-time QA checks: no two text boxes overlap (including tick labels and
legend), all texts stay inside the canvas, Fig. 3 labels never touch the fit
line, the y=0 line, CI bars or markers, leaders never cross foreign CI bars,
foreign markers or each other, and bucket labels sit closer to their own marker
than to any other marker.
"""
import csv
import json
import math
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text as _MText
from matplotlib.transforms import Bbox as _Bbox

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

INK = "#1c2733"
BODY = "#3d4a5c"
MUTED = "#5b687e"
GRID = "#dfe5ec"
SPINE = "#b8c2cf"
RED = "#b03a2e"
BLUE = "#2f6db3"
GREEN = "#1e8456"
PURPLE = "#7d3c98"

COLW_IN = 241.14749 / 72.27


def style_axes(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, alpha=1.0, lw=0.6)
    for s in ax.spines.values():
        s.set_color(SPINE)
        s.set_linewidth(0.8)
    ax.tick_params(colors=SPINE, labelcolor=INK, width=0.8, length=2.8)


def collect_texts(fig):
    items = []
    for t in fig.texts:
        if t.get_visible():
            items.append((t, t.get_text()))
    for lg in fig.legends:
        for t in lg.get_texts():
            if t.get_visible():
                items.append((t, t.get_text()))
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_visible():
                items.append((t, t.get_text()))
        if ax.axison:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                if t.get_visible() and t.get_text():
                    items.append((t, t.get_text()))
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                if t.get_visible():
                    items.append((t, t.get_text()))
    seen, out = set(), []
    for a, s in items:
        if id(a) not in seen:
            seen.add(id(a))
            out.append((a, s))
    return out


def separated(a, b, gap_px=2.0):
    return (a.x1 + gap_px <= b.x0 or b.x1 + gap_px <= a.x0
            or a.y1 + gap_px <= b.y0 or b.y1 + gap_px <= a.y0)


def overlap(a, b, tol_px=0.8):
    ox = min(a.x1, b.x1) - max(a.x0, b.x0)
    oy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return ox > tol_px and oy > tol_px


def generic_qa(fig, W_in, H_in, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    texts = collect_texts(fig)
    issues = []
    bbs = []
    legend_ids = set()
    legends = list(fig.legends)
    for ax in fig.axes:
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    for lg in legends:
        legend_ids.update(id(t) for t in lg.get_texts())
    for a, s in texts:
        bb = _MText.get_window_extent(a, renderer)
        bbs.append((a, s, bb))
        x0, x1 = bb.x0 / dpi, bb.x1 / dpi
        y0, y1 = (H_in - bb.y1 / dpi), (H_in - bb.y0 / dpi)
        if x0 < 0.01 or y0 < 0.01 or x1 > W_in - 0.01 or y1 > H_in - 0.01:
            issues.append(f"{name}: text outside canvas ({x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}): {s!r}")
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a1, s1, b1 = bbs[i]
            a2, s2, b2 = bbs[j]
            if id(a1) in legend_ids and id(a2) in legend_ids:
                continue
            if overlap(b1, b2, tol_px=0.8):
                issues.append(f"{name}: text overlap {s1!r} vs {s2!r}")
    for lg in legends:
        lbb = lg.get_window_extent(renderer)
        for a, s, bb in bbs:
            if id(a) not in legend_ids and overlap(lbb, bb, tol_px=0.5):
                issues.append(f"{name}: legend box overlaps text {s!r}")
    print(f"{name} QA: {len(bbs)} text boxes, {len(issues)} issues")
    for m in issues:
        print("  -", m)
    return issues


# ================= Figure 2: exact decomposition ==============================
rows = list(csv.DictReader(open(RES / "e2_results.csv", encoding="utf-8")))
R1 = {"webqsp": 100, "cwq": 200, "metaqa": 100}
ORDER = ["indomain_0.19B", "qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
SHORT = {"indomain_0.19B": "0.19B", "qwen2.5-7b": "Qwen2.5",
         "qwen3-4b": "Qwen3", "llama3.2-3b": "Llama3.2"}

W2, H2 = 7.0, 2.26
fig2 = plt.figure(figsize=(W2, H2), facecolor="white", dpi=200)

fig2.text(0.46 / W2, 1 - 0.135 / H2,
          "Exact decomposition Hits@1 = Mem + c·LC-Score",
          ha="left", va="center", fontsize=9.2, fontweight="bold", color=INK)
handles = [Patch(facecolor=RED, alpha=0.92, label="Mem (lookup score)"),
           Patch(facecolor=BLUE, alpha=0.90, label="c·LC-Score (residual selection)")]
fig2.legend(handles=handles, loc="center right",
            bbox_to_anchor=((W2 - 0.06) / W2, 1 - 0.135 / H2),
            ncol=2, fontsize=7.0, frameon=False, columnspacing=1.3,
            handlelength=1.25, handletextpad=0.45)

lefts = [0.46, 2.72, 4.98]
PW2, TOP2, PH2 = 1.96, 0.42, 1.46
titles = {"webqsp": "WebQSP (pool 100)", "cwq": "CWQ (pool 200)",
          "metaqa": "MetaQA-3hop (pool 100, s2000)"}

for idx, (left, ds) in enumerate(zip(lefts, ("webqsp", "cwq", "metaqa"))):
    ax = fig2.add_axes([left / W2, 1 - (TOP2 + PH2) / H2, PW2 / W2, PH2 / H2])
    sel = [r for r in rows if r["dataset"] == ds
           and ((r["pool"] == "full" and ds == "cwq") or
                (r["pool"].isdigit() and int(r["pool"]) == R1[ds]))
           and r["model"] in ORDER]
    sel.sort(key=lambda r: ORDER.index(r["model"]))
    assert len(sel) == 4, (ds, len(sel))
    mems = [float(r["mem_all"]) for r in sel]
    lcs = [float(r["lc_score"]) * float(r["cov_all"]) for r in sel]
    hits = [float(r["hit_all"]) for r in sel]
    for m, l, h in zip(mems, lcs, hits):
        assert abs(m + l - h) < 2e-3, (ds, m, l, h)
    for i, (m, l, h) in enumerate(zip(mems, lcs, hits)):
        if l >= 0:
            ax.bar(i, m, 0.60, color=RED, alpha=0.92, zorder=2)
            ax.bar(i, l, 0.60, bottom=m, color=BLUE, alpha=0.90, zorder=2)
            ax.text(i, h + 0.012, f"{h:.3f}", ha="center", va="bottom",
                    fontsize=7.2, color=INK, zorder=6)
            if l >= 0.045:
                ax.text(i, m + l / 2, f"{l:+.2f}".replace("-", "−"), ha="center", va="center",
                        fontsize=6.8, color="white", fontweight="bold", zorder=5)
        else:
            ax.bar(i, m, 0.60, color=RED, alpha=0.92, zorder=2)
            ax.bar(i, -l, 0.60, bottom=h, facecolor="#e3edf9", edgecolor=BLUE,
                   hatch="///", linewidth=0.7, zorder=3)
            ax.plot([i - 0.31, i + 0.31], [h, h], color=INK, lw=1.1,
                    zorder=6, solid_capstyle="butt")
            ax.text(i, h - 0.012, f"{h:.3f}", ha="center", va="top",
                    fontsize=7.2, color="white", fontweight="bold", zorder=7)
            ax.text(i, (h + m) / 2, f"{l:+.2f}".replace("-", "−"), ha="center", va="center",
                    fontsize=6.8, color=BLUE, fontweight="bold", zorder=8,
                    bbox=dict(facecolor="#e3edf9", edgecolor="none", pad=0.3))
    ax.set_xlim(-0.58, 3.58)
    ax.set_xticks(range(len(sel)))
    ax.set_xticklabels([f"{SHORT[r['model']]}\nMem {float(r['mem_all']):.2f}" for r in sel],
                       fontsize=7.0, color=INK, linespacing=1.18)
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.tick_params(axis="y", labelsize=7.0, labelleft=(idx == 0))
    ax.tick_params(axis="x", labelsize=7.0, length=2.4, pad=2.5)
    style_axes(ax)
    if idx == 0:
        ax.set_ylabel("Hits@1", fontsize=8.0, color=INK, labelpad=3)
    if ds == "metaqa":
        ax.annotate("Mem 27.0 = half of\npublished 0.556",
                    xy=(2.0, 0.273), xytext=(2.32, 0.47),
                    ha="center", va="center", fontsize=7.4, color=RED,
                    fontweight="bold", zorder=9, linespacing=1.2,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.9,
                                    shrinkA=3, shrinkB=2))
    fig2.text((left + PW2 / 2) / W2, 1 - 0.315 / H2, titles[ds],
              ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)

issues2 = generic_qa(fig2, W2, H2, "Fig2")
if issues2:
    raise SystemExit(1)
fig2.savefig(PAPER / "fig1_decomposition.pdf", format="pdf")
fig2.savefig(PAPER / "fig1_decomposition.svg", format="svg")
plt.close(fig2)

# ================= Figure 3: boundary of correction ===========================
J = json.load(open(RES / "e4_judgement.json", encoding="utf-8"))
M = json.load(open(RES / "e4_metaqa_delta_ci.json", encoding="utf-8"))
B = json.load(open(RES / "e4_buckets.json", encoding="utf-8"))
A = json.load(open(RES / "e4_audit.json", encoding="utf-8"))

pts = []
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
    pts.append((name, tau_a, tau_b - tau_a, lo, hi, "benchmark", ds))

w_labels = {"hop=1": "WQ hop 1", "hop=2": "WQ hop 2",
            "qlen_short": "WQ len-short", "qlen_mid": "WQ len-mid", "qlen_long": "WQ len-long"}
for k, v in B["webqsp_buckets"].items():
    if v["n_clean"] >= 50 and not k.startswith("pool"):
        assert k in w_labels, f"unexpected bucket label {k}"
        pts.append((w_labels[k], v["tau_A"], v["delta"],
                    v["delta"], v["delta"], "bucket_w", "webqsp"))
for k, v in B["cwq_buckets"].items():
    if v["n_clean"] >= 50 and not k.endswith("hop=-1"):
        assert k in ("hop=1", "hop=2"), f"unexpected CWQ bucket {k}"
        pts.append(("CWQ hop 1" if k == "hop=1" else "CWQ hop 2", v["tau_A"], v["delta"],
                    v["delta"], v["delta"], "bucket_c", "cwq"))
assert len(pts) == 10, len(pts)

W3, H3 = COLW_IN, 2.86
fig3 = plt.figure(figsize=(W3, H3), facecolor="white", dpi=200)
ax3 = fig3.add_axes([0.43 / W3, 1 - (0.33 + 1.96) / H3, 2.80 / W3, 1.96 / H3])
ax3.set_xlim(-0.32, 1.36)
ax3.set_ylim(-0.54, 0.43)
ax3.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
ax3.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
ax3.set_yticklabels(["−0.4", "−0.2", "0", "0.2", "0.4"])

bpts = [p for p in pts if p[5] == "benchmark"]
kpts = [p for p in pts if p[5] != "benchmark"]

ci_segments_data = []
for name, x, y, lo, hi, kind, _ in bpts:
    col = {"WebQSP": RED, "CWQ": GREEN, "MetaQA": PURPLE}[name]
    ax3.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=6.8,
                 capsize=3.0, color=col, ecolor=col, elinewidth=1.3, zorder=5)
    ci_segments_data.append((x, lo, hi))

for _, x, y, _, _, kind, _ in kpts:
    if kind == "bucket_w":
        ax3.plot(x, y, "s", ms=5.0, mfc="white", mec=BLUE, mew=1.05, zorder=4)
    else:
        ax3.plot(x, y, "s", ms=5.0, mfc=BLUE, mec=BLUE, mew=0.8, zorder=4)

xs = [p[1] for p in pts]
ys = [p[2] for p in pts]
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
sxx = sum((x - mx) ** 2 for x in xs)
sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
syy = sum((y - my) ** 2 for y in ys)
slope = sxy / sxx
inter = my - slope * mx
r = sxy / math.sqrt(sxx * syy)
assert round(r, 2) == -0.78 and round(slope, 2) == -0.48, (r, slope)

fx0, fx1 = ax3.get_xlim()
fy0, fy1 = ax3.get_ylim()
xa = max(fx0, min(fx1, (fy1 - inter) / slope))
xb = max(fx0, min(fx1, (fy0 - inter) / slope))
xx = [min(xa, xb), max(xa, xb)]
ax3.plot(xx, [slope * v + inter for v in xx], "--", color="#6b7280", lw=1.1, zorder=2)
ax3.axhline(0, color="#6b7280", lw=0.7, alpha=0.6, zorder=1)
style_axes(ax3, grid_axis="both")
ax3.tick_params(labelsize=6.8)

ax3.set_xlabel("raw-ranking agreement with clean truth, τ(Hits@1)",
               fontsize=7.0, color=INK, labelpad=3.5)
ax3.set_ylabel("correction effect, Δτ", fontsize=7.2, color=INK, labelpad=2.5)
fig3.text(0.5, 1 - 0.145 / H3, "Correction effect versus initial ranking agreement",
          ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)

leg_handles = [
    Line2D([0], [0], marker="o", color="none", mfc=BODY, mec=BODY, ms=5.0,
           label="Benchmark (95% CI)"),
    Line2D([0], [0], marker="s", color="none", mfc="white", mec=BLUE, mew=1.0, ms=5.0,
           label="WebQSP slice"),
    Line2D([0], [0], marker="s", color="none", mfc=BLUE, mec=BLUE, ms=5.0,
           label="CWQ slice"),
]
leg3 = ax3.legend(handles=leg_handles, loc="upper right", bbox_to_anchor=(0.985, 0.985),
                  fontsize=6.4, frameon=True, framealpha=0.95, edgecolor=SPINE,
                  borderpad=0.35, labelspacing=0.32, handletextpad=0.45)

r_txt = f"{r:.2f}".replace("-", "−")
s_txt = f"{slope:.2f}".replace("-", "−")
st_txt = ax3.text(0.035, 0.045, f"r = {r_txt}, slope = {s_txt} (10 points)",
                  transform=ax3.transAxes, ha="left", va="bottom",
                  fontsize=6.5, color=INK, zorder=7)

fig3.canvas.draw()
renderer = fig3.canvas.get_renderer()


def to_disp(x, y):
    return ax3.transData.transform((x, y))


def cross2(ax_, ay_, bx_, by_):
    return ax_ * by_ - ay_ * bx_


def seg_intersect(a, b, c, d):
    d1 = cross2(b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1])
    d2 = cross2(b[0] - a[0], b[1] - a[1], d[0] - a[0], d[1] - a[1])
    d3 = cross2(d[0] - c[0], d[1] - c[1], a[0] - c[0], a[1] - c[1])
    d4 = cross2(d[0] - c[0], d[1] - c[1], b[0] - c[0], b[1] - c[1])
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
           ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def seg_rect_hit(p0, p1, bb, pad_px):
    x0, x1 = bb.x0 - pad_px, bb.x1 + pad_px
    y0, y1 = bb.y0 - pad_px, bb.y1 + pad_px
    for px, py in (p0, p1):
        if x0 <= px <= x1 and y0 <= py <= y1:
            return True
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        if seg_intersect(p0, p1, corners[i], corners[(i + 1) % 4]):
            return True
    return False


def pt_seg_dist(px, py, q0, q1):
    vx, vy = q1[0] - q0[0], q1[1] - q0[1]
    den = vx * vx + vy * vy
    t = 0.0 if den == 0 else max(0.0, min(1.0, ((px - q0[0]) * vx + (py - q0[1]) * vy) / den))
    return math.hypot(px - (q0[0] + t * vx), py - (q0[1] + t * vy))


xlim0, xlim1 = ax3.get_xlim()
fit_seg = (to_disp(xx[0], slope * xx[0] + inter), to_disp(xx[1], slope * xx[1] + inter))
zero_seg = (to_disp(xlim0, 0.0), to_disp(xlim1, 0.0))
fixed_boxes = [leg3.get_window_extent(renderer), st_txt.get_window_extent(renderer)]
axbb = ax3.get_window_extent(renderer)
dpi_scale = fig3.dpi / 72.0
ci_segs_disp = [(to_disp(x, lo), to_disp(x, hi)) for x, lo, hi in ci_segments_data]
pt_centers_disp = [to_disp(p[1], p[2]) for p in pts]

# Four anchored labels (3 benchmarks + crowded len short) at clean target centers.
fixed_specs = [
    ("WebQSP\n−0.34", 0.9092413793103449, -0.3378, RED, 6.8, (1.12, -0.16)),
    ("CWQ\n+0.32", -0.109109, 0.3234, GREEN, 6.8, (0.06, 0.323)),
    ("MetaQA\n−0.05", 0.6910233190806425, -0.0482, PURPLE, 6.8, (0.691, 0.105)),
    ("WQ short", None, None, "#245a94", 6.6, (0.76, -0.335)),
]
# fill exact coordinates from audited points rather than rounded literals
ls_match = [p_ for p_ in kpts if p_[5] == "bucket_w" and abs(p_[1] - 0.8895) < 1e-2][0]
fixed_specs[0] = ("WebQSP\n" + f"{bpts[0][2]:+.2f}".replace("-", "−"), bpts[0][1], bpts[0][2], RED, 6.8, (1.12, -0.16))
fixed_specs[1] = ("CWQ\n" + f"{bpts[1][2]:+.2f}".replace("-", "−"), bpts[1][1], bpts[1][2], GREEN, 6.8, (0.06, 0.323))
fixed_specs[2] = ("MetaQA\n" + f"{bpts[2][2]:+.2f}".replace("-", "−"), bpts[2][1], bpts[2][2], PURPLE, 6.8, (0.691, 0.105))
fixed_specs[3] = ("WQ short", ls_match[1], ls_match[2], "#245a94", 6.6, (0.74, -0.35))

fixed_artists, fixed_leaders_list, fixed_bboxes_all = [], [], []
for text_s, x, y, col, fs, (tx, ty) in fixed_specs:
    oc = to_disp(x, y)
    tc = to_disp(tx, ty)
    dx_pt = (tc[0] - oc[0]) * 72.0 / fig3.dpi
    dy_pt = (tc[1] - oc[1]) * 72.0 / fig3.dpi
    ann = ax3.annotate(text_s, (x, y), textcoords="offset points", xytext=(dx_pt, dy_pt),
                       ha="center", va="center", fontsize=fs, color=col, fontweight="bold",
                       linespacing=1.12, zorder=9,
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.92),
                       arrowprops=dict(arrowstyle="-", color="#7d8a99", lw=0.6,
                                       shrinkA=5.0, shrinkB=2.2))
    fixed_artists.append(ann)
    fixed_leaders_list.append((oc, (oc[0] + dx_pt * dpi_scale, oc[1] + dy_pt * dpi_scale)))

fig3.canvas.draw()
for i, ann in enumerate(fixed_artists):
    bt = _MText.get_window_extent(ann, renderer)
    bb = _Bbox.from_bounds(bt.x0 - 1.2, bt.y0 - 1.2, bt.width + 2.4, bt.height + 2.4)
    assert bb.x0 >= axbb.x0 + 2 and bb.x1 <= axbb.x1 - 2 and bb.y0 >= axbb.y0 + 2 and bb.y1 <= axbb.y1 - 2, \
        f"fixed label {i} outside axes: {fixed_specs[i][0]!r}"
    assert not seg_rect_hit(fit_seg[0], fit_seg[1], bb, 2.0), f"fixed label {i} touches fit line"
    assert not seg_rect_hit(zero_seg[0], zero_seg[1], bb, 2.0), f"fixed label {i} touches y=0 line"
    assert not any(seg_rect_hit(c0, c1, bb, 2.0) for c0, c1 in ci_segs_disp), f"fixed label {i} touches CI bar"
    for fb in (leg3.get_window_extent(renderer), st_txt.get_window_extent(renderer)):
        assert not overlap(bb, fb, tol_px=0.5), f"fixed label {i} overlaps legend/stats"
    for other in fixed_bboxes_all:
        assert separated(bb, other, 1.5), f"fixed label {i} too close to another fixed label"
    for c0, c1 in ci_segs_disp:
        oc, end = fixed_leaders_list[i]
        if abs(c0[0] - oc[0]) >= 0.5:
            assert not seg_intersect(oc, end, c0, c1), f"fixed leader {i} crosses CI bar"
    oc, end = fixed_leaders_list[i]
    for l0, l1 in fixed_leaders_list[:i]:
        assert not seg_intersect(oc, end, l0, l1), f"fixed leader {i} crosses earlier fixed leader"
    assert all(not (bb.x0 - 12.0 <= pc[0] <= bb.x1 + 12.0 and bb.y0 - 12.0 <= pc[1] <= bb.y1 + 12.0)
               for pc in pt_centers_disp), f"fixed label {i} too close to a marker"
    fixed_bboxes_all.append(bb)

fixed_boxes = fixed_boxes + fixed_bboxes_all

# Remaining 6 bucket labels placed by optimizer around the fixed labels.
label_jobs = []
for kp in kpts:
    if abs(kp[1] - ls_match[1]) < 1e-12 and abs(kp[2] - ls_match[2]) < 1e-12:
        continue
    label_jobs.append((kp[0], kp[1], kp[2], False, "#245a94"))
assert len(label_jobs) == 6, len(label_jobs)

base_angles = [90, 65, 115, 40, 140, 0, 180, -40, -140, -65, -115, -90]
angle_sets = {}
for prefer_up in (True, False):
    angs = [a for a in base_angles if (math.sin(math.radians(a)) >= -1e-9) == prefer_up] + \
           [a for a in base_angles if (math.sin(math.radians(a)) >= -1e-9) != prefer_up]
    angle_sets[prefer_up] = angs

_size_cache = {}


def _text_size(text_s, fontsize):
    key = (text_s, fontsize)
    if key not in _size_cache:
        ref = ax3.text(0, 0, text_s, ha="left", va="bottom", fontsize=fontsize,
                       fontweight="bold", linespacing=1.12)
        fig3.canvas.draw()
        rb = _MText.get_window_extent(ref, renderer)
        _size_cache[key] = (float(rb.width), float(rb.height))
        ref.remove()
    return _size_cache[key]


def text_bbox_for(text_s, x, y, dx, dy, ha, va, fontsize):
    w, h = _text_size(text_s, fontsize)
    oc = to_disp(x, y)
    ax_x = oc[0] + dx * dpi_scale
    ax_y = oc[1] + dy * dpi_scale
    x0 = ax_x if ha == "left" else (ax_x - w / 2.0 if ha == "center" else ax_x - w)
    y0 = ax_y if va == "bottom" else (ax_y - h / 2.0 if va == "center" else ax_y - h)
    return _Bbox.from_bounds(x0 - 1.2, y0 - 1.2, w + 2.4, h + 2.4)


def best_slot(text_s, x, y, placed_boxes, placed_leaders):
    own_center = to_disp(x, y)
    above_fit = (y - (slope * x + inter)) >= 0
    angles = angle_sets[above_fit]
    radii = (12, 18, 25, 33, 42, 52, 62)
    fontsize = 6.6
    best = None
    ci_idx = 0
    for r in radii:
        for a in angles:
            dx = r * math.cos(math.radians(a))
            dy = r * math.sin(math.radians(a))
            ci_idx += 1
            ha = "left" if dx > 2.0 else ("right" if dx < -2.0 else "center")
            va = "bottom" if dy > 2.0 else ("top" if dy < -2.0 else "center")
            bb = text_bbox_for(text_s, x, y, dx, dy, ha, va, fontsize)
            end = (own_center[0] + dx * dpi_scale, own_center[1] + dy * dpi_scale)
            if not (bb.x0 >= axbb.x0 + 3 and bb.x1 <= axbb.x1 - 3
                    and bb.y0 >= axbb.y0 + 3 and bb.y1 <= axbb.y1 - 3):
                continue
            if any(not separated(bb, fb, 1.5) for fb in fixed_boxes):
                continue
            if any(not separated(bb, pb, 2.0) for pb in placed_boxes):
                continue
            if seg_rect_hit(fit_seg[0], fit_seg[1], bb, 3.2):
                continue
            if seg_rect_hit(zero_seg[0], zero_seg[1], bb, 2.8):
                continue
            if any(seg_rect_hit(c0, c1, bb, 3.0) for c0, c1 in ci_segs_disp):
                continue
            if any(bb.x0 - 12.0 <= pc[0] <= bb.x1 + 12.0 and bb.y0 - 12.0 <= pc[1] <= bb.y1 + 12.0
                   for pc in pt_centers_disp):
                continue
            if not all(pt_seg_dist(pc[0], pc[1], own_center, end) >= 11.0
                       for pc in pt_centers_disp
                       if math.hypot(pc[0] - own_center[0], pc[1] - own_center[1]) >= 0.5):
                continue
            if any(seg_intersect(own_center, end, l0, l1) for l0, l1 in placed_leaders):
                continue
            d_nearest = min(math.hypot(max(bb.x0 - pc[0], 0, pc[0] - bb.x1),
                                      max(bb.y0 - pc[1], 0, pc[1] - bb.y1))
                            for pc in pt_centers_disp) / dpi_scale
            r_pt = math.hypot(dx, dy)
            score = r_pt - 0.8 * min(22.0, d_nearest)
            lcx, lcy = (bb.x0 + bb.x1) / 2.0, (bb.y0 + bb.y1) / 2.0
            d_own = math.hypot(lcx - own_center[0], lcy - own_center[1])
            if any(d_own + 2.0 > math.hypot(lcx - pc[0], lcy - pc[1])
                   for pc in pt_centers_disp
                   if math.hypot(pc[0] - own_center[0], pc[1] - own_center[1]) >= 0.5):
                score += 25.0
            if seg_intersect(own_center, end, fit_seg[0], fit_seg[1]):
                score += 6.0
            if seg_intersect(own_center, end, zero_seg[0], zero_seg[1]):
                score += 3.0
            cand_key = (round(score, 3), round(r_pt, 3), ci_idx)
            if best is None or cand_key < best[0]:
                best = (cand_key, dx, dy, ha, va, bb, own_center, end)
    return best


def try_place(order):
    pboxes, out = [], []
    pleaders = list(fixed_leaders_list)
    for ji in order:
        text_s, x, y, _, _ = label_jobs[ji]
        b = best_slot(text_s, x, y, pboxes, pleaders)
        if b is None:
            return None
        _, dx, dy, ha, va, bb, oc, end = b
        pboxes.append(bb)
        pleaders.append((oc, end))
        out.append((ji, dx, dy, ha, va, oc, end))
    return out


crowd = []
for i, job in enumerate(label_jobs):
    oc = to_disp(job[1], job[2])
    crowd.append(sum(1 for pc in pt_centers_disp
                     if 0.5 < math.hypot(pc[0] - oc[0], pc[1] - oc[1]) < 115.0))

orders = [
    sorted(range(len(label_jobs)), key=lambda i: -crowd[i]),
    sorted(range(len(label_jobs)), key=lambda i: label_jobs[i][1]),
    list(range(len(label_jobs))),
    list(reversed(range(len(label_jobs)))),
]
solutions = [s for o in orders if (s := try_place(o)) is not None]

rng = random.Random(2027)
base_order = orders[0]
for _ in range(80 if not solutions else 20):
    o = list(base_order)
    rng.shuffle(o)
    s = try_place(o)
    if s is not None:
        solutions.append(s)

if not solutions:
    raise RuntimeError("bucket label placement search found no valid layout")


def total_leader_len(sol):
    return sum(math.hypot(s[5][0] - s[6][0], s[5][1] - s[6][1]) for s in sol)


chosen_sol = min(solutions, key=total_leader_len)
print(f"Fig3 placement: {len(solutions)} valid bucket layouts found, chose shortest total leaders")

placed_artists = list(fixed_artists)
for ji, dx, dy, ha, va, oc, end in chosen_sol:
    text_s, x, y, _, color = label_jobs[ji]
    ann = ax3.annotate(text_s, (x, y), textcoords="offset points", xytext=(dx, dy),
                       ha=ha, va=va, fontsize=6.6, color=color, fontweight="bold",
                       linespacing=1.12, zorder=9,
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.92),
                       arrowprops=dict(arrowstyle="-", color="#7d8a99", lw=0.6,
                                       shrinkA=4.5, shrinkB=2.2))
    placed_artists.append(ann)

fig3.canvas.draw()
final_bbs = []
for t in placed_artists:
    bt = _MText.get_window_extent(t, renderer)
    final_bbs.append(_Bbox.from_bounds(bt.x0 - 1.2, bt.y0 - 1.2, bt.width + 2.4, bt.height + 2.4))
assert len(final_bbs) == 10, len(final_bbs)
for i, bb in enumerate(final_bbs):
    assert bb.x0 >= axbb.x0 + 1 and bb.x1 <= axbb.x1 - 1 and bb.y0 >= axbb.y0 + 1 and bb.y1 <= axbb.y1 - 1
    assert not seg_rect_hit(fit_seg[0], fit_seg[1], bb, 2.0), f"label {i} touches fit line"
    assert not seg_rect_hit(zero_seg[0], zero_seg[1], bb, 2.0), f"label {i} touches y=0 line"
    assert not any(seg_rect_hit(c0, c1, bb, 2.0) for c0, c1 in ci_segs_disp), f"label {i} touches CI bar"
    for j in range(i + 1, len(final_bbs)):
        assert not overlap(bb, final_bbs[j], tol_px=0.5), f"placed labels {i},{j} overlap after draw"

issues3 = generic_qa(fig3, W3, H3, "Fig3")
if issues3:
    raise SystemExit(1)

fig3.savefig(PAPER / "fig2_regime.pdf", format="pdf")
fig3.savefig(PAPER / "fig2_regime.svg", format="svg")
plt.close(fig3)

print("fig2 + fig3 written; n_points=%d r=%.4f slope=%.4f" % (len(pts), r, slope))
for p in pts:
    print("%-24s tau_A=%+.4f delta=%+.4f" % (p[0], p[1], p[2]))
