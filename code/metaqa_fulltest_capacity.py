#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline recomputation of Table 1's MetaQA-3hop full-test capacity column.

Inputs (both included in this artifact):
  data/freq_train_metaqa.json                       (train-gold frequency map, 3,807 train Qs)
  results/e4_metaqa_full/dump_metaqa_p110_plain_full_s42.jsonl
                                                    (regenerated full-test p110 pool, n=14,274)
Pool for kappa/mem/random floor is pool100 (first 100 of stored rerank order, deduplicated);
c_full is untruncated search-pool coverage (gold_rank < n_cand), matching audit_leakage.py.
Output: results/metaqa_fulltest_capacity.json (and prints the row).
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main() -> int:
    fd = json.loads((PROJECT / "data" / "freq_train_metaqa.json").read_text(encoding="utf-8"))
    freq_train = fd["freq_train"]
    e_train = set(freq_train)
    freq_raw = fd.get("freq_raw_canonical", {})
    e_raw = set(freq_raw)
    recs = [json.loads(l) for l in open(
        PROJECT / "results" / "e4_metaqa_full" / "dump_metaqa_p110_plain_full_s42.jsonl",
        encoding="utf-8") if l.strip()]
    n = len(recs)
    cov = kap = mem_h = rho = cfull = clean = rho_raw = 0
    fl_sum = 0.0
    for r in recs:
        field = "pred" if "pred" in r else "cand"
        full_list = [c["e"] if isinstance(c, dict) else (c[0] if isinstance(c, (list, tuple)) else c)
                     for c in r[field]]
        gold = r["gold"] if "gold" in r else r["a_entity"]
        gset = set(gold)
        seen, cands = set(), []
        for a in full_list[:100]:
            if a not in seen:
                seen.add(a)
                cands.append(a)
        cov += bool(gset & set(cands))
        kap += bool(gset & set(cands) & e_train)
        rho += bool(gset & e_train)
        rho_raw += bool(gset & e_raw)
        # Mem: max frequency among pool entities in E_train, lexicographic tie-break
        pool_e = [a for a in cands if a in e_train]
        m1 = min(pool_e, key=lambda a: (-freq_train[a], a)) if pool_e else None
        mem_h += int(m1 is not None and m1 in gset)
        fl_sum += len(gset & set(cands)) / max(len(cands), 1)
        nc, gr = r.get("n_cand"), r.get("gold_rank")
        if gr is not None and nc is not None and gr < nc:
            cfull += 1
        if not (gset & e_train):
            clean += 1
    mem_s, rand = mem_h / n, fl_sum / n
    out = {
        "source_dump": "dump_metaqa_p110_plain_full_s42.jsonl",
        "pool": "pool100 (first 100 of pred, deduplicated)", "n_test": n,
        "rho": rho / n, "rho_raw_canonical": rho_raw / n, "kappa_pool100": kap / n,
        "mem_pool100": mem_s, "random_floor_pool100": rand,
        "mem_excess_pt": (mem_s - rand) * 100, "c_pool100": cov / n,
        "c_full_source_run": (cfull / n if cfull else None),
        "clean_n": clean, "clean_frac": clean / n,
    }
    (PROJECT / "results" / "metaqa_fulltest_capacity.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, indent=2))
    return 0


if __name__ == "__main__":
    main()
