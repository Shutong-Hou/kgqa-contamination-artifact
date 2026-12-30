#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E4 independent audit (main-agent directive 2026-12-06): is the negative result real?

Rebuilds every E4 number from the RAW dumps with an independent implementation (no imports
from e4_analysis.py / indomain_leakage.py), then runs four robustness checks that the
original run did not cover:

  A. cell-by-cell recompute vs work/results/e4_system_scores.csv
  B. tau variants: tau-a (no ties), tau-b (ties), Spearman for cross-check
  C. alternative ground truth: Hits@1* (clean, all questions, abstain=miss)
  D. common-support restriction: rank truth only on questions covered by ALL 8 systems
     (removes the R2 small-pool coverage-selection bias)
  E. per-dataset bootstrap CI of delta_tau (the original run only had the pooled CI)
  F. top-1 r* gap significance (is "A/B missed the true best" even distinguishable?)

Outputs: work/results/e4_audit.json (+ console report)
"""
from __future__ import annotations

import json
import os
import math
import random
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
E2D = RESULTS / "e2_dump"
REF = Path(os.environ.get("REFDATA", "REFDATA"))

LLMS = ["qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
BUNDLE = Path(os.environ.get("REFBUNDLE", "REFBUNDLE"))
DS_POOLS = {"webqsp": {"R1": 100, "R2": 50}, "cwq": {"R1": 200, "R2": 50},
            "metaqa": {"R1": 100, "R2": 50}}
IND_DUMP = {"webqsp": REF / "dump_webqsp_test_listwise_s42.json",
            "cwq": REF / "dump_cwq_test_rwkv_ft200.json",
            "metaqa": BUNDLE / "dump_metaqa_p110_plain.json"}
IND_K = {"webqsp": {"R1": 100, "R2": 50}, "cwq": {"R1": None, "R2": 50},
         "metaqa": {"R1": 100, "R2": 50}}
SEEDS = [42, 2026, 2027]
BOOT = 1000


def freq_map(ds):
    p = json.load(open(PROJECT / "data" / f"freq_train_{ds}.json", encoding="utf-8"))
    return p["freq_train"], set(p["freq_train"])


# ---------- independent record builders ----------

def records_llm(model: str, ds: str, k: int):
    """Read the e2 dump, keep the first k pool entries conceptually (pool is stored full)."""
    p = E2D / f"{model}_{ds}_pool{k}.jsonl"
    out = []
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        q = json.loads(line)
        out.append({"id": str(q["id"]), "gold": set(q["gold"]),
                    "hit": bool(q["hit"]), "cov": bool(q["covered"]),
                    "mem": bool(q["mem_hit"]), "pool_size": int(q["pool_size"])})
    return out


def records_ind(ds: str, k):
    """Rebuild from the panel dump: truncate pred to k, recompute EVERYTHING here."""
    freq, e_train = freq_map(ds)
    out = []
    for r in json.load(open(IND_DUMP[ds], encoding="utf-8")):
        pred = [p[0] if isinstance(p, (list, tuple)) else p for p in r["pred"]]
        pool = pred[:k] if k else pred
        gold = set(r["gold"])
        cset = set(pool)
        top1 = pool[0] if pool else None
        # mem = pool entity with highest train frequency (tie -> lexicographic like e2_infer)
        best = None
        for e in cset:
            if e in e_train:
                key = (-freq.get(e, 0), e)
                if best is None or key < best:
                    best = key
        out.append({"id": str(r["id"]), "gold": gold,
                    "hit": bool(top1 is not None and top1 in gold),
                    "cov": bool(gold & cset),
                    "mem": bool(best is not None and best[1] in gold),
                    "pool_size": len(pool)})
    return out


def metrics(recs, idx=None):
    idx = idx if idx is not None else range(len(recs))
    n = 0
    hit = cov = mem = 0
    clean_n = clean_hit = 0
    cc_n = cc_hit = 0
    for i in idx:
        r = recs[i]
        n += 1
        hit += r["hit"]
        cov += r["cov"]
        mem += r["mem"]
        cl = not (r["gold"] & ETRAIN_CURRENT)
        if cl:
            clean_n += 1
            clean_hit += r["hit"]
            if r["cov"]:
                cc_n += 1
                cc_hit += r["hit"]
    c = cov / max(n, 1)
    h = hit / max(n, 1)
    return {"hits1": h, "c": c, "mem": mem / max(n, 1),
            "lc": (h - mem / max(n, 1)) / c if c > 0 else 0.0,
            "r_star": cc_hit / cc_n if cc_n else 0.0,
            "hits1_star": clean_hit / max(clean_n, 1),
            "n_clean": clean_n, "n_cc": cc_n}


# ---------- ranking / correlation ----------

def ranks(vals):
    """Ranks with average ties (1-based), independent of index-order tie-breaking."""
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
    return (con - dis) / den if den else 0.0, con, dis, tx, ty


def tau_a(x, y):
    """Variant without tie adjustment (treat ties as ordinal)."""
    n = len(x)
    con = dis = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = (x[i] > x[j]) - (x[i] < x[j]) or 0.0
            b = (y[i] > y[j]) - (y[i] < y[j]) or 0.0
            if a == 0:
                a = 0
            if b == 0:
                b = 0
            if a * b > 0:
                con += 1
            elif a * b < 0:
                dis += 1
    return (con - dis) / (n * (n - 1) / 2)


def spearman(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx * dy else 0.0


def boot_delta(recs_by_sys, ds, rng, n, truth_key="r_star"):
    tags = list(recs_by_sys)
    sel = [rng.randrange(n) for _ in range(n)]
    ms = {t: metrics(recs_by_sys[t], sel) for t in tags}
    ta = tau_b(ranks([ms[t]["hits1"] for t in tags]), ranks([ms[t][truth_key] for t in tags]))[0]
    tb = tau_b(ranks([ms[t]["lc"] for t in tags]), ranks([ms[t][truth_key] for t in tags]))[0]
    return tb - ta


ETRAIN_CURRENT = set()


def prelook_metaqa(audit: dict) -> None:
    """MetaQA s2000 pre-look (NOT the formal full-test result): 8 systems on the existing
    published s2000 pools tell us which direction the reinstated E4 row will go."""
    ds = "metaqa"
    global ETRAIN_CURRENT
    freq, e_train = freq_map(ds)
    ETRAIN_CURRENT = e_train
    recs = {}
    for m in LLMS:
        for v in ("R1", "R2"):
            recs[f"{m}-{v}"] = records_llm(m, ds, DS_POOLS[ds][v])
    for v in ("R1", "R2"):
        recs[f"indomain_0.19B-{v}"] = records_ind(ds, IND_K[ds][v])
    tags = list(recs)
    n = len(recs[tags[0]])
    for t in tags:
        assert len(recs[t]) == n, f"metaqa/{t} length mismatch"
    ids0 = [r["id"] for r in recs[tags[0]]]
    for t in tags:
        assert [r["id"] for r in recs[t]] == ids0, f"metaqa/{t} id order mismatch"
    ms = {t: metrics(recs[t]) for t in tags}
    r_t = ranks([ms[t]["r_star"] for t in tags])
    r_a = ranks([ms[t]["hits1"] for t in tags])
    r_b = ranks([ms[t]["lc"] for t in tags])
    tau_a = tau_b(r_a, r_t)[0]
    tau_bv = tau_b(r_b, r_t)[0]
    rng = random.Random(42)
    samples = sorted(boot_delta(recs, ds, rng, n) for _ in range(BOOT))
    audit["metaqa_prelook_s2000"] = {
        "n": n, "note": "s2000 published pools; preview only, formal row uses full 14,274",
        "tau_A": tau_a, "tau_B": tau_bv, "delta_tau": tau_bv - tau_a,
        "delta_ci": [samples[int(0.025 * BOOT)], samples[int(0.975 * BOOT) - 1]],
        "p_delta_gt0": sum(1 for s in samples if s > 0) / BOOT,
        "truth_order": sorted(tags, key=lambda t: -ms[t]["r_star"]),
        "A_order": sorted(tags, key=lambda t: -ms[t]["hits1"]),
        "B_order": sorted(tags, key=lambda t: -ms[t]["lc"]),
        "metrics": ms}


def main() -> int:
    global ETRAIN_CURRENT
    audit = {"datasets": {}, "recompute_match": {}, "robustness": {}}
    csv_rows = {}
    for line in open(RESULTS / "e4_system_scores.csv", encoding="utf-8").read().splitlines()[1:]:
        parts = line.split(",")
        csv_rows[(parts[0], parts[1])] = [float(x) for x in parts[4:]]

    for ds in ("webqsp", "cwq"):
        freq, e_train = freq_map(ds)
        ETRAIN_CURRENT = e_train
        recs = {}
        for m in LLMS:
            for v in ("R1", "R2"):
                recs[f"{m}-{v}"] = records_llm(m, ds, DS_POOLS[ds][v])
        for v in ("R1", "R2"):
            recs[f"indomain_0.19B-{v}"] = records_ind(ds, IND_K[ds][v])
        tags = list(recs)
        n = len(recs[tags[0]])
        for t in tags:
            assert len(recs[t]) == n, f"{ds}/{t} length mismatch"
        ids0 = [r["id"] for r in recs[tags[0]]]
        for t in tags:
            assert [r["id"] for r in recs[t]] == ids0, f"{ds}/{t} id order mismatch"
        # gold consistency across systems (LLM records carry gold; ind records rebuilt)
        for t in tags:
            for a, b in zip(recs[t], recs[tags[0]]):
                assert a["gold"] == b["gold"], f"{ds}/{t} gold mismatch at {a['id']}"

        ms = {t: metrics(recs[t]) for t in tags}
        audit["datasets"][ds] = {"n": n, "metrics": ms}

        # ---- A. cell-by-cell vs CSV ----
        mismatch = []
        for t in tags:
            m = ms[t]
            row = csv_rows[(ds, t)]
            # CSV cols after n: hits1,c,mem,lc,r_star,hits1_star,n_clean,n_clean_cov
            names = ["n", "hits1", "c", "mem", "lc", "r_star", "hits1_star", "n_clean", "n_cc"]
            for name, csvv in zip(names, row):
                mine = float(m[name]) if name in m else float(len(recs[t]))
                if abs(mine - csvv) > 1e-9:
                    mismatch.append({"system": t, "field": name,
                                     "csv": csvv, "audit": mine, "diff": mine - csvv})
        audit["recompute_match"][ds] = {"mismatches": mismatch, "n_checked": len(tags) * 8}

        # ---- B. tau variants ----
        def taus(truth_key):
            r_truth = ranks([ms[t][truth_key] for t in tags])
            r_a = ranks([ms[t]["hits1"] for t in tags])
            r_b = ranks([ms[t]["lc"] for t in tags])
            out = {}
            for nm, (x, y) in {"A": (r_a, r_truth), "B": (r_b, r_truth)}.items():
                tb, con, dis, tx, ty = tau_b(x, y)
                out[nm] = {"tau_b": tb, "tau_a": tau_a(x, y),
                           "spearman": spearman(x, y),
                           "conc": con, "disc": dis, "ties_x": tx, "ties_y": ty}
            return out, r_truth, r_a, r_b

        tb_res, r_truth, r_a, r_b = taus("r_star")
        # ranking printout (ranks are 1=best; sort by raw value descending)
        vals_t = {t: ms[t]["r_star"] for t in tags}
        vals_a = {t: ms[t]["hits1"] for t in tags}
        vals_b = {t: ms[t]["lc"] for t in tags}
        order_t = sorted(tags, key=lambda t: -vals_t[t])
        order_a = sorted(tags, key=lambda t: -vals_a[t])
        order_b = sorted(tags, key=lambda t: -vals_b[t])
        audit["datasets"][ds]["rankings"] = {
            "truth": order_t, "A": order_a, "B": order_b}
        audit["datasets"][ds]["r_star_order_vals"] = [round(vals_t[t], 4) for t in order_t]
        audit["datasets"][ds]["tau_variants"] = tb_res

        # ---- C. alternative truth: Hits@1* ----
        tb_alt, *_ = taus("hits1_star")
        audit["datasets"][ds]["tau_variants_hits1star"] = tb_alt

        # ---- D. common-support restriction (all 8 systems cover) ----
        common = [i for i in range(n)
                  if all(recs[t][i]["cov"] for t in tags) and not (recs[t][i]["gold"] & e_train)]
        if common:
            cms = {}
            for t in tags:
                hits = sum(recs[t][i]["hit"] for i in common)
                cms[t] = {"hits_on_common": hits / len(common),
                          "lc_on_common": (hits / len(common)
                                           - sum(recs[t][i]["mem"] for i in common) / len(common))
                          / max(sum(recs[t][i]["cov"] for i in common) / len(common), 1e-9)}
            r_truth_c = ranks([cms[t]["hits_on_common"] for t in tags])
            r_a_c = ranks([ms[t]["hits1"] for t in tags])
            r_b_c = ranks([ms[t]["lc"] for t in tags])
            audit["datasets"][ds]["common_support"] = {
                "n_common_clean": len(common),
                "tau_A": tau_b(r_a_c, r_truth_c)[0],
                "tau_B": tau_b(r_b_c, r_truth_c)[0],
                "truth_order": sorted(tags, key=lambda t: -cms[t]["hits_on_common"]),
                "hits_on_common": {t: round(cms[t]["hits_on_common"], 4) for t in tags}}
        else:
            audit["datasets"][ds]["common_support"] = {"n_common_clean": 0}

        # ---- E. per-dataset delta-tau bootstrap ----
        per_seed = {}
        for sd in SEEDS:
            rng = random.Random(sd)
            samples = [boot_delta(recs, ds, rng, n) for _ in range(BOOT)]
            samples.sort()
            per_seed[sd] = {"mean": sum(samples) / BOOT,
                            "ci": [samples[int(0.025 * BOOT)], samples[int(0.975 * BOOT) - 1]],
                            "p_gt0": sum(1 for s in samples if s > 0) / BOOT}
        audit["datasets"][ds]["delta_tau_boot"] = per_seed

        # ---- F. top-1 r* gap significance ----
        best = max(ms, key=lambda t: ms[t]["r_star"])
        second = sorted(ms, key=lambda t: -ms[t]["r_star"])[1]
        rng = random.Random(42)
        clean_idx = [i for i in range(n) if not (recs[tags[0]][i]["gold"] & e_train)]
        diffs = []
        for _ in range(BOOT):
            sel = [clean_idx[rng.randrange(len(clean_idx))] for _ in range(len(clean_idx))]
            vals = {}
            for t in (best, second):
                cc = [i for i in sel if recs[t][i]["cov"]]
                vals[t] = sum(recs[t][i]["hit"] for i in cc) / len(cc) if cc else 0.0
            diffs.append(vals[best] - vals[second])
        diffs.sort()
        audit["datasets"][ds]["top1_gap"] = {
            "best": best, "best_rstar": ms[best]["r_star"],
            "second": second, "second_rstar": ms[second]["r_star"],
            "gap": ms[best]["r_star"] - ms[second]["r_star"],
            "ci": [diffs[int(0.025 * BOOT)], diffs[int(0.975 * BOOT) - 1]],
            "p_gt0": sum(1 for d in diffs if d > 0) / BOOT}

    # pooled delta from per-dataset samples is not stored per-sample; recompute is skipped:
    # report per-dataset CIs instead (the pooled CI already exists in e4_bootstrap.json).
    prelook_metaqa(audit)
    (RESULTS / "e4_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    # ---------- console report ----------
    for ds in ("webqsp", "cwq"):
        a = audit["datasets"][ds]
        print(f"\n===== {ds} (n={a['n']}) =====")
        mm = audit["recompute_match"][ds]["mismatches"]
        print(f"[A] recompute vs CSV: {len(mm)} mismatches / "
              f"{audit['recompute_match'][ds]['n_checked']} cells")
        for x in mm[:10]:
            print("   ", x)
        print("[B] truth order:", " > ".join(a["rankings"]["truth"]))
        print("    A order   :", " > ".join(a["rankings"]["A"]))
        print("    B order   :", " > ".join(a["rankings"]["B"]))
        for nm in ("A", "B"):
            v = a["tau_variants"][nm]
            print(f"    tau_{nm}: tau_b={v['tau_b']:+.4f} tau_a={v['tau_a']:+.4f} "
                  f"rho={v['spearman']:+.4f} (c={v['conc']},d={v['disc']},"
                  f"tx={v['ties_x']},ty={v['ties_y']})")
        v = a["tau_variants_hits1star"]
        print(f"[C] alt truth Hits@1*: tau_A={v['A']['tau_b']:+.4f} tau_B={v['B']['tau_b']:+.4f}")
        cs = a["common_support"]
        print(f"[D] common support clean n={cs['n_common_clean']}: "
              f"tau_A={cs.get('tau_A', 0):+.4f} tau_B={cs.get('tau_B', 0):+.4f}")
        print(f"    truth order on common: {' > '.join(cs.get('truth_order', []))}")
        if cs.get("n_common_clean"):
            print("    hits:", {k: v for k, v in cs["hits_on_common"].items()})
        for sd, v in a["delta_tau_boot"].items():
            print(f"[E] delta_tau boot seed {sd}: mean={v['mean']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] P(delta>0)={v['p_gt0']:.3f}")
        g = a["top1_gap"]
        print(f"[F] top1 gap: {g['best']} ({g['best_rstar']:.4f}) vs "
              f"{g['second']} ({g['second_rstar']:.4f}) = {g['gap']:+.4f} "
              f"CI=[{g['ci'][0]:+.4f},{g['ci'][1]:+.4f}] P(gap>0)={g['p_gt0']:.3f}")
    p = audit["metaqa_prelook_s2000"]
    print(f"\n===== metaqa PRE-LOOK (s2000 n={p['n']}, not formal) =====")
    print("    truth:", " > ".join(p["truth_order"]))
    print("    A    :", " > ".join(p["A_order"]))
    print("    B    :", " > ".join(p["B_order"]))
    print(f"    tau_A={p['tau_A']:+.4f} tau_B={p['tau_B']:+.4f} delta={p['delta_tau']:+.4f} "
          f"CI=[{p['delta_ci'][0]:+.4f},{p['delta_ci'][1]:+.4f}] P(delta>0)={p['p_delta_gt0']:.3f}")
    print("\nsaved -> work/results/e4_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
