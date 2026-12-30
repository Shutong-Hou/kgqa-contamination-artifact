#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E3 case study #1: re-read the GNN-RAG pipeline (WebQSP) under the (c, Mem-score, Hits@1) protocol.

Source (read-only): <REFDATA>.jsonl
  per question: {id, question, gold:[MID...], cand:[[MID, name, score, [path]], ...]}
Candidate order in the file is assumed to be score-descending (verified below).
Gold names are taken from the RoG-format test.jsonl (a_entity), matched by id (same source
as the E0 audit; 1627/1627 matched there).

Outputs (this project):
  work/results/e3_gnnrag_webqsp.csv
  work/results/e3_gnnrag_webqsp_dump.jsonl
  work/logs/e3_gnnrag.log
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from audit_leakage import RESULTS, LOGS, WORK  # noqa: E402  (creates dirs, shares Mem impls)
from audit_leakage import mem_choice_min, mem_choice_sorted, mem_hit_list  # noqa: E402

REF = Path(os.environ.get("REFDATA", "REFDATA"))
GNNRAG = REF / "gnnrag_webqsp_test.jsonl"
ROG_TEST = REF / "webqsp" / "test.jsonl"
FREQ_JSON = WORK / "data" / "freq_train_webqsp.json"
M0_EVAL = REF / "m0_gnnrag_host_eval.jsonl"

logger = logging.getLogger("e3")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
_fh = logging.FileHandler(LOGS / "e3_gnnrag.log", mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(_sh)
logger.addHandler(_fh)


def main() -> int:
    # frequency maps from the E0 audit (name space, RoG split definition)
    freq_payload = json.load(open(FREQ_JSON, encoding="utf-8"))
    freq_train = freq_payload["freq_train"]
    e_train = set(freq_train)
    freq_tv = freq_payload["freq_trainval"]
    logger.info("freq map loaded: |E_train|=%d", len(e_train))

    # gold names by id from RoG test.jsonl
    gold_by_id: dict[str, list[str]] = {}
    with open(ROG_TEST, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            gold_by_id[rec["id"]] = list(rec["a_entity"])
    logger.info("RoG test gold loaded: %d ids", len(gold_by_id))

    # pipeline-internal eval (for cross-check)
    m0: dict[str, dict] = {}
    with open(M0_EVAL, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            m0[rec["id"]] = rec
    logger.info("m0 host-eval loaded: %d ids", len(m0))

    n = hits = cov = kap = mem_h = 0
    exp_hit_sum = 0.0          # Σ_q |G∩C|/|C|  (uniform-random-within-pool expected hit)
    exp_hit_sum_cov = 0.0      # same, summed only over covered questions
    pool_sizes = []
    score_monotone_viol = 0
    top1_agree = 0
    top1_comparable = 0
    rows = []
    with open(GNNRAG, encoding="utf-8") as f, \
         open(RESULTS / "e3_gnnrag_webqsp_dump.jsonl", "w", encoding="utf-8") as fj:
        for line in f:
            rec = json.loads(line)
            qid = rec["id"]
            gold_mids = list(rec["gold"])
            cand = rec["cand"]  # [MID, name, score, [path]]
            if not cand:
                continue
            scores = [c[2] for c in cand]
            if any(scores[i] < scores[i + 1] - 1e-12 for i in range(len(scores) - 1)):
                score_monotone_viol += 1
            # candidate set: dedupe by MID, keep first occurrence (score order)
            seen_mids = set()
            names_ordered = []
            for mid, name, *_ in cand:
                if mid not in seen_mids:
                    seen_mids.add(mid)
                    names_ordered.append(name)
            gold_names = gold_by_id.get(qid, [])
            gset = set(gold_names)
            top1 = names_ordered[0]
            hit = top1 in gset
            covered = bool(gset & set(names_ordered))
            kap_ev = bool(gset & set(names_ordered) & e_train)
            # exact uniform-random-within-pool expectation for this question
            n_gold_in_pool = len(gset & set(names_ordered))
            exp_q = n_gold_in_pool / len(names_ordered)
            exp_hit_sum += exp_q
            if covered:
                exp_hit_sum_cov += exp_q
            pool_sizes.append(len(names_ordered))
            m1 = mem_choice_min(names_ordered, freq_train, e_train)
            m2 = mem_choice_sorted(names_ordered, freq_train, e_train)
            assert m1 == m2, f"Mem impl mismatch at {qid}"
            mh = mem_hit_list(m1, gold_names)
            n += 1
            hits += hit
            cov += covered
            kap += kap_ev
            mem_h += mh
            # cross-check vs pipeline-internal eval (MID space)
            mo = m0.get(qid)
            if mo is not None:
                mid2name = {c[0]: c[1] for c in cand}
                pred_mid = mo.get("pred_gnn")
                if pred_mid is not None and pred_mid in mid2name:
                    top1_comparable += 1
                    if mid2name[pred_mid] == top1:
                        top1_agree += 1
            fj.write(json.dumps({
                "id": qid, "n_cand": len(names_ordered), "top1": top1, "hit": hit,
                "covered": covered, "kappa_event": kap_ev, "mem_choice": m1, "mem_hit": mh,
                "gold_in_train": bool(gset & e_train),
                "n_gold_in_pool": n_gold_in_pool, "exp_hit_q": exp_q,
            }, ensure_ascii=False) + "\n")

    Hits1 = hits / n
    c = cov / n
    kappa = kap / n
    mem_score = mem_h / n
    lc = (Hits1 - mem_score) / c if c > 0 else 0.0
    r_mem = mem_score / c if c > 0 else 0.0
    rand_exp = exp_hit_sum / n
    rand_exp_cov = exp_hit_sum_cov / max(cov, 1)
    pool_sizes.sort()
    def pct(p):
        k = int(round(p * (len(pool_sizes) - 1)))
        return pool_sizes[k]
    logger.info("n=%d Hits@1=%.4f c=%.4f kappa=%.4f Mem=%.4f r_mem=%.4f LC-Score=%.4f",
                n, Hits1, c, kappa, mem_score, r_mem, lc)
    logger.info("rand_exp(all)=%.4f rand_exp(covered)=%.4f | Mem %.4f - rand_exp %.4f = freq-signal excess %.4f",
                rand_exp, rand_exp_cov, mem_score, rand_exp, mem_score - rand_exp)
    logger.info("pool size min/p25/med/p75/p95/max = %d/%d/%d/%d/%d/%d",
                pool_sizes[0], pct(0.25), pct(0.5), pct(0.75), pct(0.95), pool_sizes[-1])
    logger.info("score-order violations=%d; top1 agreement vs pipeline MID-space eval: %d/%d",
                score_monotone_viol, top1_agree, top1_comparable)

    rows.append({
        "case": "gnnrag_webqsp", "n": n,
        "hits1_recomputed": f"{Hits1:.6f}",
        "c": f"{c:.6f}", "kappa": f"{kappa:.6f}",
        "mem_score": f"{mem_score:.6f}", "r_mem": f"{r_mem:.6f}",
        "lc_score": f"{lc:.6f}",
        "rand_exp_all": f"{rand_exp:.6f}",
        "rand_exp_covered": f"{rand_exp_cov:.6f}",
        "freq_excess_over_rand": f"{mem_score - rand_exp:.6f}",
        "pool_min": pool_sizes[0], "pool_median": pct(0.5), "pool_mean": f"{sum(pool_sizes)/len(pool_sizes):.2f}",
        "pool_p95": pct(0.95), "pool_max": pool_sizes[-1],
        "top1_agree_vs_pipeline": f"{top1_agree}/{top1_comparable}",
        "score_order_violations": score_monotone_viol,
    })
    with open(RESULTS / "e3_gnnrag_webqsp.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.info("wrote %s", RESULTS / "e3_gnnrag_webqsp.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
