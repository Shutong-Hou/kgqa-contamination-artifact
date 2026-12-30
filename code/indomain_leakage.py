#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""In-domain leakage exploitation measurement (user decision metric: the WebQSP/CWQ engine verdict).

Question: how much of the 0.19B in-domain pipeline's test score is attributable to
train-answer leakage actually exploited at the selection stage?

Design (no retraining; uses verified per-question dumps of the 0.19B systems):
  EXPOSED subset: questions with G(q) ∩ E_train ≠ ∅  (gold answer appeared in train gold)
  CLEAN subset:   the complement (gold never appeared in train)
  Per subset we compute, over covered questions (gold ∈ pool):
    r_sys  = P[top1 ∈ gold | covered]                (selection-stage precision)
    r_rand = E[uniform-random hit | covered]         (pool-composition control)
  Primary quantity (difference-in-differences, cancels the answer-rarity confound):
    DID = [r_sys(EXP) − r_sys(CLN)] − [r_rand(EXP) − r_rand(CLN)]
  Reading bands (user-preregistered): DID ≥ 10pt → engines fully lit;
  ~5pt → hybrid; <3pt → leakage not exploitable in-domain either.

Provenance verification: each dump's recomputed top-1 must exactly match a published
result JSON (hits1) before inclusion. Seeds with verified dumps form a replication panel.

Outputs: work/results/indomain_leakage.csv, work/logs/indomain_leakage.log
"""
from __future__ import annotations

import csv
import json
import os
import logging
import math
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REF = Path(os.environ.get("REFDATA", "REFDATA"))
BUNDLE = Path(os.environ.get("REFBUNDLE", "REFBUNDLE"))
RESULTS = PROJECT / "results"
LOGS = PROJECT / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("indomain")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
_fh = logging.FileHandler(LOGS / "indomain_leakage.log", mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(_sh)
logger.addHandler(_fh)


def load_records(path: Path):
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]


def question_records(dump_path: Path, field: str, freq: dict, e_train: set,
                     gold_by_id: dict | None):
    """Yield per-question dicts with hit/covered/kappa/gold_in_train/exp_hit.

    Denominator convention (matches published Hits@1): EVERY question with non-empty gold
    counts; empty candidate pool => hit=False, covered=False, exp_hit=0.
    """
    out = []
    for rec in load_records(dump_path):
        if field == "cand":
            pool = [c["e"] for c in rec[field]]
        else:
            pool = [p[0] if isinstance(p, (list, tuple)) else p for p in rec[field]]
        gold = gold_by_id[rec["id"]] if gold_by_id is not None else list(rec["gold"])
        if not gold:
            continue
        gset = set(gold)
        cset = set(pool)
        top1 = pool[0] if pool else None
        cov = bool(gset & cset)
        # gated Mem choice (deterministic)
        best = None
        for a in cset:
            if a in e_train:
                key = (-freq.get(a, 0), a)
                if best is None or key < best:
                    best = key
        out.append({
            "id": rec["id"], "hit": (top1 in gset) if top1 else False, "covered": cov,
            "kappa": bool(gset & cset & e_train),
            "exposed": bool(gset & e_train),
            "exp_hit": (len(gset & cset) / len(cset)) if cset else 0.0,
            "mem_hit": (best is not None and best[1] in gset),
            "n": len(cset),
        })
    return out


def subset_stats(qs, freq: dict, e_train: set):
    """Return hit rate, r|covered, rand r|covered, mem score for a question list."""
    n = len(qs)
    if n == 0:
        return {"n": 0}
    hits = sum(q["hit"] for q in qs)
    covq = [q for q in qs if q["covered"]]
    r_sys = (sum(q["hit"] for q in covq) / len(covq)) if covq else 0.0
    r_rand = (sum(q["exp_hit"] for q in covq) / len(covq)) if covq else 0.0
    mem = sum(q["mem_hit"] for q in qs) / n
    return {"n": n, "hit": hits / n, "cov": len(covq) / n,
            "r_sys": r_sys, "r_rand": r_rand, "mem": mem, "covq": len(covq)}


def bootstrap_ci(values, n_resample=1000, seed=42):
    rng = random.Random(seed)
    m = len(values)
    if m == 0:
        return None
    stats = []
    for _ in range(n_resample):
        sample = [values[rng.randrange(m)] for _ in range(m)]
        stats.append(sum(sample) / m)
    stats.sort()
    lo = stats[int(0.025 * n_resample)]
    hi = stats[min(int(0.975 * n_resample), n_resample - 1)]
    return (lo, hi)


def verify_provenance(dump_path: Path, field: str, gold_by_id, result_glob: str) -> tuple[float | None, str, int]:
    """Recompute top-1 hit rate and match against result JSONs; return (hits1, matched_file, gold_mismatches).

    Denominator: all questions with non-empty gold (empty pool = miss), matching published Hits@1.
    """
    hits = n = 0
    gold_mism = 0
    for rec in load_records(dump_path):
        if field == "cand":
            pool = [c["e"] for c in rec[field]]
        else:
            pool = [p[0] if isinstance(p, (list, tuple)) else p for p in rec[field]]
        if gold_by_id is not None:
            gold = gold_by_id[rec["id"]]
            if set(gold) != set(rec["gold"]):
                gold_mism += 1
        else:
            gold = list(rec["gold"])
        if not gold:
            continue
        n += 1
        hits += bool(pool) and pool[0] in set(gold)
    if n == 0:
        return None, "", gold_mism
    top1 = hits / n
    matched = ""
    for rj in sorted(REF.glob(result_glob)):
        try:
            r = json.loads(rj.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(r, dict) and "hits1" in r and abs(r["hits1"] - top1) < 1e-6:
            matched = rj.name
            break
    return top1, matched, gold_mism


def main() -> int:
    freq_payload = json.load(open(PROJECT / "data" / "freq_train_webqsp.json", encoding="utf-8"))
    freq_w = freq_payload["freq_train"]
    e_w = set(freq_w)
    freq_c = json.load(open(PROJECT / "data" / "freq_train_cwq.json", encoding="utf-8"))["freq_train"]
    e_c = set(freq_c)
    freq_m = json.load(open(PROJECT / "data" / "freq_train_metaqa.json", encoding="utf-8"))["freq_train"]
    e_m = set(freq_m)
    logger.info("freq maps loaded: webqsp=%d cwq=%d metaqa=%d entities", len(e_w), len(e_c), len(e_m))

    # gold names for CWQ/MetaQA dumps come from their own dumps; for GNN-RAG not needed here.
    gold_webqsp = {}
    with open(REF / "webqsp" / "test.jsonl", encoding="utf-8") as f:
        for l in f:
            rec = json.loads(l)
            gold_webqsp[rec["id"]] = list(rec["a_entity"])

    CASES = [
        # (label, dump, field, freq, e_train, gold_by_id(None=use dump gold), result_glob for verification)
        ("webqsp_listwise_s42", REF / "dump_webqsp_test_listwise_s42.json", "pred", freq_w, e_w, gold_webqsp, "webqsp_test_listwise_*.json"),
        ("webqsp_listwise_s1234", REF / "dump_webqsp_test_listwise_s1234.json", "pred", freq_w, e_w, gold_webqsp, "webqsp_test_listwise_*.json"),
        ("webqsp_listwise_s2027", REF / "dump_webqsp_test_listwise_s2027.json", "pred", freq_w, e_w, gold_webqsp, "webqsp_test_listwise_*.json"),
        ("webqsp_listwise_s3407", REF / "dump_webqsp_test_listwise_s3407.json", "pred", freq_w, e_w, gold_webqsp, "webqsp_test_listwise_*.json"),
        ("webqsp_listwise_s777", REF / "dump_webqsp_test_listwise_s777.json", "pred", freq_w, e_w, gold_webqsp, "webqsp_test_listwise_*.json"),
        ("cwq_ft200", REF / "dump_cwq_test_rwkv_ft200.json", "pred", freq_c, e_c, None, "cwq_test_*.json"),
        ("metaqa_p110plain_s42", BUNDLE / "dump_metaqa_p110_plain.json", "pred", freq_m, e_m, None, None),
    ]

    rows = []
    for label, dump, field, freq, e_train, gold_by_id, rglob in CASES:
        # provenance verification
        if rglob:
            top1, matched, gmism = verify_provenance(dump, field, gold_by_id, rglob)
            logger.info("%s: recomputed top1=%s matched=%s gold_vs_rog_mismatch=%d",
                        label, f"{top1:.4f}" if top1 is not None else "NA", matched or "NO MATCH", gmism)
            if top1 is None or not matched:
                logger.warning("%s: SKIPPED (provenance not verified)", label)
                continue
        else:
            matched = "p110_metaqa_plain_full_s42.json (2000-question stride sample; full-test hits1=0.5745)"
            logger.info("%s: provenance by filename+params (subset only)", label)

        qs = question_records(dump, field, freq, e_train, gold_by_id)
        exposed = [q for q in qs if q["exposed"]]
        clean = [q for q in qs if not q["exposed"]]
        se = subset_stats(exposed, freq, e_train)
        sc = subset_stats(clean, freq, e_train)
        d_hit = se["hit"] - sc["hit"]
        d_r = se["r_sys"] - sc["r_sys"]
        d_rand = se["r_rand"] - sc["r_rand"]
        did = d_r - d_rand
        # bootstrap CIs (resample questions within each subset)
        vals_sys_e = [1.0 if (q["hit"] and q["covered"]) else 0.0 for q in exposed]
        # r_sys CI via indicator among covered
        cov_e = [q for q in exposed if q["covered"]]
        cov_c = [q for q in clean if q["covered"]]
        ci_r_e = bootstrap_ci([1.0 if q["hit"] else 0.0 for q in cov_e], seed=42)
        ci_r_c = bootstrap_ci([1.0 if q["hit"] else 0.0 for q in cov_c], seed=42)
        # z-test for two proportions (hit_exp vs hit_clean)
        p1, n1 = se["hit"], se["n"]
        p2, n2 = sc["hit"], sc["n"]
        pp = (p1 * n1 + p2 * n2) / (n1 + n2)
        z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
        logger.info(
            "%s: n_exp=%d n_clean=%d | hit %.4f vs %.4f (Δ=%.4f, z=%.2f) | "
            "r_sys %.4f vs %.4f (Δ=%.4f) | r_rand %.4f vs %.4f (Δ=%.4f) | DID=%.4f | mem %.4f vs %.4f",
            label, se["n"], sc["n"], se["hit"], sc["hit"], d_hit, z,
            se["r_sys"], sc["r_sys"], d_r, se["r_rand"], sc["r_rand"], d_rand, did, se["mem"], sc["mem"])
        logger.info("   CI r_sys(exp)=[%.4f,%.4f] r_sys(clean)=[%.4f,%.4f]",
                    ci_r_e[0], ci_r_e[1], ci_r_c[0], ci_r_c[1] if ci_r_c else float("nan"))
        rows.append({
            "case": label, "provenance_match": matched,
            "n_exposed": se["n"], "n_clean": sc["n"],
            "hit_exposed": f"{se['hit']:.6f}", "hit_clean": f"{sc['hit']:.6f}",
            "delta_hit": f"{d_hit:.6f}", "z_hit": f"{z:.3f}",
            "r_sys_exposed": f"{se['r_sys']:.6f}", "r_sys_clean": f"{sc['r_sys']:.6f}",
            "delta_r_sys": f"{d_r:.6f}",
            "r_rand_exposed": f"{se['r_rand']:.6f}", "r_rand_clean": f"{sc['r_rand']:.6f}",
            "delta_r_rand": f"{d_rand:.6f}",
            "DID_r": f"{did:.6f}",
            "ci_r_sys_exposed": f"[{ci_r_e[0]:.4f},{ci_r_e[1]:.4f}]",
            "ci_r_sys_clean": f"[{ci_r_c[0]:.4f},{ci_r_c[1]:.4f}]" if ci_r_c else "NA",
            "mem_exposed": f"{se['mem']:.6f}", "mem_clean": f"{sc['mem']:.6f}",
            "coverage_exposed": f"{se['cov']:.4f}", "coverage_clean": f"{sc['cov']:.4f}",
        })

    out = RESULTS / "indomain_leakage.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
