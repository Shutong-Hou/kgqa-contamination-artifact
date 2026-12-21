#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Paper figures for draft v1 (reads audited result files directly).

fig1_decomposition.pdf : Hits@1 = Mem + c*LC stacked bars, R1 pools.
fig2_regime.pdf        : delta-tau vs tau_A, 3 benchmarks (CI bars) + within-benchmark
                         buckets (squares) from e4_buckets.json, least-squares line.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK = Path(__file__).resolve().parents[1]
RES = WORK / "results"
PAPER = WORK / "paper"

rows = list(csv.DictReader(open(RES / "e2_results.csv", encoding="utf-8")))
R1 = {"webqsp": 100, "cwq": 200, "metaqa": 100}
ORDER = ["indomain_0.19B", "qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
LABEL = {"indomain_0.19B": "0.19B", "qwen2.5-7b": "Qwen2.5-7B",
         "qwen3-4b": "Qwen3-4B", "llama3.2-3b": "Llama3.2-3B"}

# ---------------- figure 1 ----------------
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
    for i in range(len(sel)):
        assert abs(mems[i] + lcs[i] - hits[i]) < 2e-3
    x = range(len(sel))
    ax.bar(x, mems, 0.62, label="Mem (memory channel)", color="#c0392b", alpha=0.85)
    ax.bar(x, lcs, 0.62, bottom=mems, label=r"$c\cdot$LC (residual selection)",
           color="#2c6fbb", alpha=0.8)
    for i, h in enumerate(hits):
        # for a negative residual the visible bar top is the memory bar, so put
        # the total label above max(hit, Mem) to avoid drawing inside the bar
        ax.text(i, max(h, mems[i]) + 0.012, f"{h:.3f}", ha="center", fontsize=7.5)
    # Mem is printed in the tick label under each bar (tiny red segments are not
    # legible in-bar); c*LC is labeled inside the blue segment, and a negative
    # residual is drawn downward from the memory bar and labeled with sign.
    for i, (m, l) in enumerate(zip(mems, lcs)):
        if abs(l) >= 0.033:
            ax.text(i, m + l / 2, f"{l:+.2f}", ha="center", va="center",
                    fontsize=6.3, color="white", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{LABEL[r['model']]}\nMem {float(r['mem_all']):.2f}"
                        for r in sel], fontsize=7.2)
    ax.set_title({"webqsp": "WebQSP (pool100)", "cwq": "CWQ (pool200)",
                  "metaqa": "MetaQA-3hop (pool100, regenerated)"}[ds], fontsize=9.5)
    ax.set_ylim(0, 0.62)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
axes[0].set_ylabel("Hits@1", fontsize=9)
axes[0].legend(fontsize=7.5, loc="upper right", framealpha=0.9)
fig.suptitle(r"Exact decomposition $\mathrm{Hits@1}=\mathrm{Mem}+c\cdot\mathrm{LC}$"
             "  (bars sum to the system's Hits@1; LLM bars share pools per budget)",
             fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(PAPER / "fig1_decomposition.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- figure 2 ----------------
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
        pts.append((k.replace("qlen_", "len:"), v["tau_A"], v["delta"], v["delta"],
                    v["delta"], "bucket"))
for k, v in B["cwq_buckets"].items():
    if v["n_clean"] >= 50 and not k.endswith("hop=-1"):
        pts.append(("CWQ " + k, v["tau_A"], v["delta"], v["delta"], v["delta"], "bucket"))

fig, ax = plt.subplots(figsize=(6.4, 4.3))
bpts = [p for p in pts if p[5] == "benchmark"]
kpts = [p for p in pts if p[5] == "bucket"]
xs = [p[1] for p in pts]
ys = [p[2] for p in pts]
bench_off = {"WebQSP": (-14, -14, "right"), "CWQ": (10, 8, "left"),
             "MetaQA": (10, 8, "left")}
for (name, x, y, lo, hi, _), col in zip(bpts, ["#c0392b", "#27ae60", "#8e44ad"]):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=10, capsize=5, color=col,
                ecolor=col, elinewidth=1.6, zorder=4)
    dx, dy, ha = bench_off.get(name, (12, 7, "left"))
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=9,
                fontweight="bold", ha=ha)
bucket_off = {"len:short": (-6, 8, "right"), "hop=1": (-6, -13, "right"),
              "len:long": (6, 8, "left"), "len:mid": (6, 9, "left")}
for name, x, y, lo, hi, _ in kpts:
    ax.plot(x, y, "s", ms=6, color="#2c6fbb", alpha=0.75, zorder=3)
    dx, dy, ha = bucket_off.get(name, (6, -12, "left"))
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=7,
                color="#2c6fbb", ha=ha)
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
sxx = sum((x - mx) ** 2 for x in xs)
sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
syy = sum((y - my) ** 2 for y in ys)
slope = sxy / sxx
inter = my - slope * mx
r = sxy / math.sqrt(sxx * syy)
xx = [min(xs) - 0.15, max(xs) + 0.12]
ax.plot(xx, [slope * v + inter for v in xx], "--", color="0.35", lw=1.2, zorder=2)
ax.axhline(0, color="k", lw=0.7, alpha=0.5)
ax.text(0.03, 0.05, f"$r(\\Delta\\tau,\\ \\tau_A) = {r:.2f}$   "
        f"(3 benchmarks + {len(kpts)} buckets)", transform=ax.transAxes, fontsize=9.5)
ax.set_xlabel(r"raw-ranking agreement with clean truth, $\tau_A$", fontsize=9.5)
ax.set_ylabel(r"correction effect, $\Delta\tau=\tau_B-\tau_A$", fontsize=9.5)
ax.set_title("Correction benefit tracks the leaderboard's initial error", fontsize=10)
ax.set_xlim(min(xs) - 0.18, max(xs) + 0.14)
ax.set_ylim(-0.46, 0.40)
ax.tick_params(labelsize=8.5)
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig(PAPER / "fig2_regime.pdf", bbox_inches="tight")
plt.close(fig)

print("fig1 + fig2 written; n_points=%d r=%.4f slope=%.4f" % (len(pts), r, slope))
for p in pts:
    print("%-24s tau_A=%+.4f delta=%+.4f" % (p[0].replace("\n", " "), p[1], p[2]))
