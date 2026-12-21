#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Matched-pool CWQ check (reviewer-requested, 2026-12-21).

The full 8-system CWQ panel mixes two candidate-pool families: the three
zero-training LLMs share pools per budget (R1=200, R2=50), while the in-domain
0.19B pipeline uses its native pool (R1=top-100, R2=top-50; content differs on
3,214/3,520 and 812/3,520 questions).  This script isolates the matched-pool
evidence from the frozen E4 per-question dump:

  * full8        : the published 8-system panel (reproduces -0.109 / +0.214)
  * llm6         : 3 LLMs x 2 budgets, pools shared per budget (matched)
  * llm3_R1/R2   : single shared pool (Prop. 5 null: A and B coincide)
  * R1_4 / R2_4  : 3 LLMs + 0.19B at one budget (0.19B pool still native)
  * common8      : clean questions covered by all 8 systems; full-test A/B
                   rankings scored against the common-support truth
  * clean8       : clean questions only (truth r* == hit rate on clean)

For each panel: tau_A, tau_B (tau-b with average ties), delta = tau_B - tau_A,
per-system metrics, and a paired bootstrap over questions (1000 resamples x
seeds 42/2026/2027) for the matched-pool panel.

Output: work/results/e4_matched_pool.json
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results" if (PROJECT / "results").exists() else PROJECT / "work" / "results"
DUMP = RESULTS / "e4_dump" / "e4_cwq_records.jsonl"
SEEDS = [42, 2026, 2027]
BOOT = 1000


def ranks(vals):
    """Ranks with average ties (1-based), independent of index tie-breaking."""
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
    rk = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-12:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            rk[order[t]] = avg
        i = j + 1
    return rk


def tau_b(x, y):
    n = len(x)
    con = dis = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = (x[i] > x[j]) - (x[i] < x[j])
            b = (y[i] > y[j]) - (y[i] < y[j])
            if a * b > 0:
                con += 1
            elif a * b < 0:
                dis += 1
            if a == 0:
                tx += 1
            if b == 0:
                ty += 1
    den = math.sqrt((con + dis + tx) * (con + dis + ty))
    return (con - dis) / den if den else 0.0


def metrics(rows, tags, idx):
    out = {}
    n = max(len(idx), 1)
    for t in tags:
        hit = sum(rows[i][t]["hit"] for i in idx)
        cov = sum(rows[i][t]["cov"] for i in idx)
        mem = sum(rows[i][t]["mem"] for i in idx)
        clean_idx = [i for i in idx if rows[i]["clean"]]
        cc = [i for i in clean_idx if rows[i][t]["cov"] > 0]
        r_star = sum(rows[i][t]["hit"] for i in cc) / len(cc) if cc else 0.0
        h, c, m = hit / n, cov / n, mem / n
        out[t] = {
            "hits1": h, "c": c, "mem": m,
            "lc": (h - m) / c if c > 0 else 0.0,
            "r": h / c if c > 0 else 0.0,
            "r_star": r_star, "n_clean": len(clean_idx), "n_cc": len(cc),
        }
    return out


def rank_panel(rows, tags, idx, truth_key="r_star", truth_vals=None):
    ms = metrics(rows, tags, idx)
    tv = [truth_vals[t] for t in tags] if truth_vals else [ms[t][truth_key] for t in tags]
    rt = ranks(tv)
    ra = ranks([ms[t]["hits1"] for t in tags])
    rb = ranks([ms[t]["lc"] for t in tags])
    rr = ranks([ms[t]["r"] for t in tags])
    ta, tb, tr = tau_b(ra, rt), tau_b(rb, rt), tau_b(rr, rt)
    order = lambda k: sorted(tags, key=lambda t: -ms[t][k])
    order_truth = (sorted(tags, key=lambda t: -truth_vals[t]) if truth_vals
                   else order("r_star"))  # noqa: E501
    return {
        "n": len(idx), "n_systems": len(tags),
        "tau_A": ta, "tau_B": tb, "tau_R": tr, "delta_tau": tb - ta,
        "delta_tau_R": tr - ta,
        "order_truth": order_truth, "order_A": order("hits1"),
        "order_B": order("lc"), "order_R": order("r"),
        "metrics": ms,
    }


def bootstrap_delta(rows, tags, idx, seed):
    rng = random.Random(seed)
    n = len(idx)
    samples = []
    for _ in range(BOOT):
        sel = [idx[rng.randrange(n)] for _ in range(n)]
        ms = metrics(rows, tags, sel)
        rt = ranks([ms[t]["r_star"] for t in tags])
        ra = ranks([ms[t]["hits1"] for t in tags])
        rb = ranks([ms[t]["lc"] for t in tags])
        samples.append(tau_b(rb, rt) - tau_b(ra, rt))
    samples.sort()
    return {
        "mean": sum(samples) / BOOT,
        "ci": [samples[int(0.025 * BOOT)], samples[int(0.975 * BOOT) - 1]],
        "p_gt0": sum(1 for s in samples if s > 0) / BOOT,
    }


def main() -> int:
    rows = [json.loads(l) for l in open(DUMP, encoding="utf-8") if l.strip()]
    tags8 = [k for k in rows[0] if k not in ("id", "clean")]
    llm6 = [t for t in tags8 if not t.startswith("indomain")]
    llm3_r1 = [t for t in llm6 if t.endswith("R1")]
    llm3_r2 = [t for t in llm6 if t.endswith("R2")]
    r1_4 = [t for t in tags8 if t.endswith("R1")]
    r2_4 = [t for t in tags8 if t.endswith("R2")]
    all_idx = list(range(len(rows)))
    common8 = [i for i in all_idx
               if rows[i]["clean"] and all(rows[i][t]["cov"] > 0 for t in tags8)]
    common6 = [i for i in all_idx
               if rows[i]["clean"] and all(rows[i][t]["cov"] > 0 for t in llm6)]
    clean_idx = [i for i in all_idx if rows[i]["clean"]]

    out = {"source": "results/e4_dump/e4_cwq_records.jsonl",
           "boot": {"n": BOOT, "seeds": SEEDS}, "panels": {}}
    out["panels"]["full8"] = rank_panel(rows, tags8, all_idx)
    out["panels"]["llm6"] = rank_panel(rows, llm6, all_idx)
    out["panels"]["llm3_R1"] = rank_panel(rows, llm3_r1, all_idx)
    out["panels"]["llm3_R2"] = rank_panel(rows, llm3_r2, all_idx)
    out["panels"]["R1_4"] = rank_panel(rows, r1_4, all_idx)
    out["panels"]["R2_4"] = rank_panel(rows, r2_4, all_idx)
    # Re-ranking on the common-support subset equalizes coverage (c=1) and
    # Mem (0), so A, B and truth coincide; kept as the Prop. 5 sanity check.
    out["panels"]["common8_reranked"] = rank_panel(rows, tags8, common8)
    out["panels"]["common6_reranked"] = rank_panel(rows, llm6, common6)
    out["panels"]["clean8"] = rank_panel(rows, tags8, clean_idx)
    out["panels"]["clean6"] = rank_panel(rows, llm6, clean_idx)

    # paper-style common-support sensitivity: full-test A/B rankings scored
    # against truth restricted to questions covered by all 8 systems.
    truth_common8 = {t: sum(rows[i][t]["hit"] for i in common8) / len(common8) for t in tags8}
    out["common_support_fulltest_rankings"] = rank_panel(
        rows, tags8, all_idx, truth_vals=truth_common8)
    out["common_support_fulltest_rankings"]["n_common"] = len(common8)

    out["bootstrap"] = {}
    for name, tags in (("full8", tags8), ("llm6", llm6)):
        out["bootstrap"][name] = {
            "per_seed": {str(s): bootstrap_delta(rows, tags, all_idx, s) for s in SEEDS}}
        bs = out["bootstrap"][name]["per_seed"].values()
        out["bootstrap"][name]["ci_widest"] = [
            min(b["ci"][0] for b in bs), max(b["ci"][1] for b in bs)]
        out["bootstrap"][name]["p_gt0_min"] = min(b["p_gt0"] for b in bs)

    (RESULTS / "e4_matched_pool.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    for name, p in out["panels"].items():
        print(f"{name:16s} n={p['n']:4d} sys={p['n_systems']} "
              f"tau_A={p['tau_A']:+.4f} tau_B={p['tau_B']:+.4f} "
              f"delta={p['delta_tau']:+.4f} tau_R={p['tau_R']:+.4f}")
    cs = out["common_support_fulltest_rankings"]
    print(f"{'common8_fulltest':16s} n={cs['n']:4d} sys={cs['n_systems']} "
          f"tau_A={cs['tau_A']:+.4f} tau_B={cs['tau_B']:+.4f} "
          f"delta={cs['delta_tau']:+.4f} (truth n={cs['n_common']})")
    for name in ("full8", "llm6"):
        b = out["bootstrap"][name]
        print(f"boot {name}: CI={b['ci_widest']} p_min={b['p_gt0_min']}")
    print("saved -> work/results/e4_matched_pool.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
