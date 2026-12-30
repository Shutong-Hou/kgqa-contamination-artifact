#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E0/E1 audit: coverage ceiling (c), leakage rates (rho, kappa), gated memorization baseline (Mem).

Definitions (v1.1 plan, Section 5, frozen):
  E_train     = set of gold answer entities over the train split (freq_trainval variant: train+val).
  freq(a)     = number of train questions whose gold set contains a.
  rho         = P[G(q) intersect E_train != empty] on test.
  kappa       = P[G(q) intersect C(q) intersect E_train != empty] on test.
  c           = P[G(q) intersect C(q) != empty] on test.
  Mem(q)      = argmax_{a in C(q) cap E_train} freq(a), ties broken by lexicographically smallest
                entity string; if C(q) cap E_train = empty, Mem(q) = None (no answer -> miss).
  Mem-score   = P[Mem(q) in G(q)] on test.
  r_mem       = Mem-score / c (c > 0; else 0).

Inputs are READ-ONLY reference dumps from the prior the upstream in-domain pipeline project project (<REFDATA>).
All outputs are written under this project's work\ directory.

Two independent Mem implementations are computed per question (impl_min vs impl_sorted) and
must agree exactly; gold strings are additionally cross-checked against the RoG-format
test.jsonl source files.
"""
from __future__ import annotations

import csv
import json
import os
import logging
import platform
import sys
import time
from collections import Counter
from pathlib import Path

# ----------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[1]
REF = Path(os.environ.get("REFDATA", "REFDATA"))            # read-only reference data
BUNDLE = Path(os.environ.get("REFBUNDLE", "REFBUNDLE"))  # read-only reference dumps

WORK = PROJECT
RESULTS = WORK / "results"
DATA_OUT = WORK / "data"
LOGS = WORK / "logs"
for d in (RESULTS, DATA_OUT, LOGS):
    d.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "webqsp": {
        "pool_dump": REF / "dump_webqsp_test_listwise_s42.json",   # pred = reranked top-100 of walker b200 pool (seed42 listwise vt200)
        "pool_field": "pred",
        "pool_kind": "rerank",      # pred order = verifier-reranked; prefix = smaller shown-list budget
        "train_jsonl": REF / "webqsp" / "train.jsonl",
        "val_jsonl": REF / "webqsp" / "validation.jsonl",
        "test_jsonl": REF / "webqsp" / "test.jsonl",
        "pools": [("pool100", 100), ("pool50", 50)],
    },
    "cwq": {
        "pool_dump": REF / "_cwq_test_pool.json",                  # cand = full walker pool (beam order, <=200)
        "pool_field": "cand",
        "pool_kind": "walker",      # cand order = walker beam order; prefix = smaller search budget
        "train_jsonl": REF / "cwq" / "train.jsonl",
        "val_jsonl": REF / "cwq" / "validation.jsonl",
        "test_jsonl": REF / "cwq" / "test.jsonl",
        "pools": [("pool200", 200), ("pool100", 100), ("pool50", 50)],
    },
    "metaqa": {
        "pool_dump": BUNDLE / "dump_metaqa_p110_plain.json",       # 2000 sampled test ids; pred = reranked top-100
        "pool_field": "pred",
        "pool_kind": "rerank",
        "train_jsonl": REF / "metaqa" / "train.jsonl",             # pipeline-operational train (3,807; generation-capped)
        "raw_train_txt": Path(os.environ.get("METAQA_RAW_TRAIN", "METAQA_RAW_TRAIN")),  # benchmark-canonical train (114,196 pairs)
        "val_jsonl": REF / "metaqa" / "validation.jsonl",
        "test_jsonl": REF / "metaqa" / "test.jsonl",
        "pools": [("pool100", 100), ("pool50", 50)],
    },
}

LOG_FILE = LOGS / "audit_leakage.log"

# Provenance notes (verified against source-run result JSONs on 2026-12-05):
#  - webqsp: dump_webqsp_test_listwise_s42.json = b200/t15/c128 search + listwise s42 verifier rerank,
#    stored pred = rerank top-100 (vt100 dumpvec family). Recomputed P[gold_rank==0]=0.4118 and
#    P[gold_rank<n_cand]=0.7628 match webqsp_test_listwise_s42_dumpvec.json (hits1=0.4118, in_cand=0.7628).
#  - cwq: _cwq_test_pool.json = walker b200 beam-order pool capped at stored 200 (n_cand up to 470),
#    pred = a verifier rerank top-100 (checkpoint not identified; NOT used for top-1 claims).
#  - metaqa: dump_metaqa_p110_plain.json = 2,000 stride-sampled test questions (p110 plain s42 rerank top-100).
PROVENANCE = {
    "webqsp": "stored rerank top-100 of b200/t15/c128 search + listwise s42 verifier (vt100 dumpvec family; "
              "provenance verified: recomputed top1=0.4118, full-pool c=0.7628 match published s42_dumpvec run); "
              "gold cross-checked vs RoG test.jsonl",
    "cwq": "walker b200 beam-order pool stored top-200 (full pool n_cand up to 470; c_full from gold_rank/n_cand); "
           "pred rerank checkpoint unidentified -> top1_hit_dump column is beam-order first candidate, not a model score; "
           "gold cross-checked vs RoG test.jsonl",
    "metaqa": "2,000 stride-sampled test questions (dump_metaqa_p110_plain, p110 plain s42 rerank top-100); "
              "E_train variants: pipeline train.jsonl (3,807, generation-capped) and raw canonical qa_train.txt (114,196 pairs); "
              "gold cross-checked vs RoG test.jsonl",
}

# ----------------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------------
logger = logging.getLogger("audit")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
_fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(_sh)
logger.addHandler(_fh)


def stream_gold(path: Path, want_ids: set[str] | None = None) -> dict[str, list[str]]:
    """Stream a RoG-format jsonl and return {id: gold entity list}.

    If want_ids is given, only those ids are kept; otherwise every record is kept
    (used to build train/val entity frequency maps without storing questions).
    """
    out: dict[str, list[str]] = {}
    t0 = time.time()
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            rec = json.loads(line)
            if want_ids is None:
                ents = rec["a_entity"]
                qid = rec["id"]
                out[qid] = list(ents)
            else:
                qid = rec["id"]
                if qid in want_ids:
                    out[qid] = list(rec["a_entity"])
    logger.info("streamed %s: %d records, %d kept, %.1fs", path.name, n, len(out), time.time() - t0)
    return out


def build_freq(gold_by_id: dict[str, list[str]]) -> tuple[Counter, set]:
    """freq entity -> number of questions containing it; and the entity set E."""
    freq: Counter = Counter()
    for ents in gold_by_id.values():
        freq.update(set(ents))
    return freq, set(freq)


# ----------------------------------------------------------------------------------
# Two independent Mem implementations
# ----------------------------------------------------------------------------------
def mem_choice_min(cands: list[str], freq: Counter, e_train: set) -> str | None:
    """Implementation A: single pass manual min over key (-freq, entity)."""
    best: tuple[int, str] | None = None
    for a in cands:
        if a in e_train:
            key = (-freq.get(a, 0), a)
            if best is None or key < best:
                best = key
    return best[1] if best is not None else None


def mem_choice_sorted(cands: list[str], freq: Counter, e_train: set) -> str | None:
    """Implementation B: sort-based selection (independent code path)."""
    pool = [a for a in cands if a in e_train]
    if not pool:
        return None
    return sorted(pool, key=lambda e: (-freq[e], e))[0]


def mem_hit_list(choice: str | None, gold: list[str]) -> bool:
    """Hit test via list membership (independent of set-based test)."""
    if choice is None:
        return False
    return any(choice == g for g in gold)


def main() -> int:
    logger.info("python %s on %s", platform.python_version(), platform.platform())
    rows = []          # leakage_report.csv rows
    summary = {"datasets": {}, "assertions": {}, "env": {"python": platform.python_version()}}

    for ds, cfg in DATASETS.items():
        logger.info("=== dataset %s ===", ds)
        # ---- 1) candidate pools + dump gold ------------------------------------
        dump = json.load(open(cfg["pool_dump"], encoding="utf-8"))
        field = cfg["pool_field"]
        questions = []
        for rec in dump:
            if field == "cand":
                cands_full = [c["e"] for c in rec[field]]
            else:
                cands_full = [p[0] if isinstance(p, (list, tuple)) else p for p in rec[field]]
            questions.append({
                "id": rec["id"],
                "question": rec.get("question", ""),
                "gold": list(rec["gold"]),
                "cands_full": cands_full,
                "n_cand_total": rec.get("n_cand"),
                "gold_rank": rec.get("gold_rank"),
            })
        logger.info("%s: %d test questions from dump %s (field=%s)", ds, len(questions), cfg["pool_dump"].name, field)

        # ---- 1b) full-pool coverage recomputed from dump bookkeeping fields ----
        # gold_rank = rank of best gold in the source run's full rerank order (None = gold not in pool);
        # n_cand = full search-pool size. c_full = P[gold_rank is not None and gold_rank < n_cand].
        c_full = None
        if all(q["n_cand_total"] is not None for q in questions):
            c_full = sum(1 for q in questions
                         if q["gold_rank"] is not None and q["gold_rank"] < q["n_cand_total"]) / len(questions)
            logger.info("%s: c_full (full search pool, recomputed from gold_rank/n_cand) = %.4f", ds, c_full)

        # ---- 1c) raw canonical train variant (metaqa only) ----------------------
        freq_raw = e_train_raw = None
        if cfg.get("raw_train_txt"):
            freq_raw = Counter()
            with open(cfg["raw_train_txt"], encoding="utf-8") as f:
                for line in f:
                    if "\t" not in line:
                        continue
                    _, ans = line.rstrip("\n").split("\t", 1)
                    ents = {a.strip() for a in ans.split("|") if a.strip()}
                    freq_raw.update(ents)
            e_train_raw = set(freq_raw)
            logger.info("%s: raw canonical train parsed: |E_train_raw|=%d", ds, len(e_train_raw))

        # ---- 2) train/val frequency maps ---------------------------------------
        train_gold = stream_gold(cfg["train_jsonl"])
        freq_train, e_train = build_freq(train_gold)
        val_gold = stream_gold(cfg["val_jsonl"])
        freq_tv, e_train_tv = build_freq({**train_gold, **val_gold})
        logger.info("%s: |train|=%d questions, |E_train|=%d; |E_train+val|=%d", ds, len(train_gold), len(e_train), len(e_train_tv))

        # persist frequency maps (needed by E2 prompts / E4 later)
        freq_out = DATA_OUT / f"freq_train_{ds}.json"
        freq_payload = {
            "n_train_questions": len(train_gold),
            "n_trainval_questions": len(train_gold) + len(val_gold),
            "freq_train": dict(freq_train),
            "freq_trainval": dict(freq_tv),
        }
        if freq_raw is not None:
            freq_payload["freq_raw_canonical"] = dict(freq_raw)
        with open(freq_out, "w", encoding="utf-8") as f:
            json.dump(freq_payload, f, ensure_ascii=False)
        logger.info("wrote %s (%d / %d entities)", freq_out.name, len(freq_train), len(freq_tv))

        # ---- 3) gold cross-check against RoG test.jsonl -------------------------
        want = {q["id"] for q in questions}
        test_gold = stream_gold(cfg["test_jsonl"], want_ids=want)
        n_match = 0
        n_missing = 0
        n_mismatch = 0
        mismatch_examples = []
        for q in questions:
            ref = test_gold.get(q["id"])
            if ref is None:
                n_missing += 1
                continue
            if set(ref) == set(q["gold"]):
                n_match += 1
            else:
                n_mismatch += 1
                if len(mismatch_examples) < 3:
                    mismatch_examples.append({"id": q["id"], "dump_gold": q["gold"][:5], "rog_gold": ref[:5]})
        logger.info("%s: gold cross-check vs RoG test.jsonl: match=%d mismatch=%d missing=%d", ds, n_match, n_mismatch, n_missing)
        if n_mismatch:
            logger.warning("gold mismatch examples: %s", mismatch_examples)

        # ---- 4) per-config audit ------------------------------------------------
        ds_summary = {"dump": cfg["pool_dump"].name, "pool_field": field, "pool_kind": cfg["pool_kind"],
                      "n_test": len(questions), "n_train": len(train_gold),
                      "n_train_entities": len(e_train), "n_trainval_entities": len(e_train_tv),
                      "c_full_source_run": c_full,
                      "gold_cross_check": {"match": n_match, "mismatch": n_mismatch, "missing": n_missing},
                      "configs": {}}
        if freq_raw is not None:
            ds_summary["n_train_entities_raw_canonical"] = len(e_train_raw)
        c_by_budget: dict[int, float] = {}  # nested-prefix monotonicity check
        for pname, k in cfg["pools"]:
            # nested prefix pool (disclosed budget semantics)
            for q in questions:
                q["cands"] = q["cands_full"][:k]
            # dedupe per question (preserve order)
            for q in questions:
                seen = set()
                dedup = []
                for a in q["cands"]:
                    if a not in seen:
                        seen.add(a)
                        dedup.append(a)
                q["cands"] = dedup

            n = len(questions)
            covered = kappa_ev = mem_hits = mem_hits_tv = mem_hits_raw = top1_hits = 0
            rho_ev = rho_tv_ev = rho_raw_ev = kappa_raw_ev = 0
            mem_impl_mismatch = 0
            dump_path = RESULTS / f"mem_dump_{ds}_{pname}.jsonl"
            with open(dump_path, "w", encoding="utf-8") as fj:
                for q in questions:
                    cands = q["cands"]
                    gold = q["gold"]
                    gset = set(gold)
                    cov = bool(gset & set(cands))
                    kap = bool(gset & set(cands) & e_train)
                    rho_flag = bool(gset & e_train)
                    rho_tv_flag = bool(gset & e_train_tv)
                    # Mem: gated argmax freq (two independent implementations, train-only freq)
                    m1 = mem_choice_min(cands, freq_train, e_train)
                    m2 = mem_choice_sorted(cands, freq_train, e_train)
                    if m1 != m2:
                        mem_impl_mismatch += 1
                    h1 = mem_hit_list(m1, gold)
                    h2 = (m2 in gset) if m2 is not None else False
                    if h1 != h2:
                        mem_impl_mismatch += 1
                    # Mem variant with train+val frequency (aggregate only)
                    m1v = mem_choice_min(cands, freq_tv, e_train_tv)
                    mem_hits_tv += mem_hit_list(m1v, gold)
                    # Mem variant with benchmark-canonical raw train (metaqa only)
                    if freq_raw is not None:
                        m1r = mem_choice_min(cands, freq_raw, e_train_raw)
                        mem_hits_raw += mem_hit_list(m1r, gold)
                        rho_raw_ev += bool(gset & e_train_raw)
                        kappa_raw_ev += bool(gset & set(cands) & e_train_raw)
                    # top-1 from the dump's own model order (first candidate entry)
                    top1 = q["cands_full"][0] if q["cands_full"] else None
                    t1h = top1 in gset if top1 is not None else False
                    covered += cov
                    kappa_ev += kap
                    rho_ev += rho_flag
                    rho_tv_ev += rho_tv_flag
                    mem_hits += h1
                    top1_hits += t1h
                    fj.write(json.dumps({
                        "id": q["id"], "n_gold": len(gold), "n_cand": len(cands),
                        "covered": cov, "kappa_event": kap, "gold_in_train": rho_flag,
                        "mem_choice": m1,
                        "mem_freq": freq_train.get(m1, 0) if m1 else 0,
                        "mem_hit": h1,
                        "mem_choice_impl2": m2,
                        "top1_entity": top1, "top1_hit": t1h,
                    }, ensure_ascii=False) + "\n")

            rho = rho_ev / n
            rho_tv = rho_tv_ev / n
            c = covered / n
            kappa = kappa_ev / n
            mem_score = mem_hits / n
            mem_score_tv = mem_hits_tv / n
            r_mem = (mem_score / c) if c > 0 else 0.0
            top1 = top1_hits / n

            # ---- assertions (v1.1 plan Section 5.3) -----------------------------
            assert mem_score <= kappa + 1e-12, f"{ds}/{pname}: Mem-score {mem_score} > kappa {kappa}"
            assert kappa <= rho + 1e-12, f"{ds}/{pname}: kappa {kappa} > rho {rho}"
            assert rho <= rho_tv + 1e-12, f"{ds}/{pname}: rho {rho} > rho_trainval {rho_tv}"
            assert mem_impl_mismatch == 0, f"{ds}/{pname}: Mem impl mismatch {mem_impl_mismatch}"
            if freq_raw is not None:
                mem_score_raw = mem_hits_raw / n
                rho_raw = rho_raw_ev / n
                kappa_raw = kappa_raw_ev / n
                assert mem_score_raw <= kappa_raw + 1e-12, f"{ds}/{pname}: Mem-raw {mem_score_raw} > kappa_raw {kappa_raw}"
                assert kappa_raw <= rho_raw + 1e-12, f"{ds}/{pname}: kappa_raw {kappa_raw} > rho_raw {rho_raw}"
            c_by_budget[k] = c

            logger.info("%s/%s: n=%d c=%.4f kappa=%.4f rho=%.4f rho_tv=%.4f mem=%.4f mem_tv=%.4f r_mem=%.4f top1=%.4f impl_mismatch=%d",
                        ds, pname, n, c, kappa, rho, rho_tv, mem_score, mem_score_tv, r_mem, top1, mem_impl_mismatch)

            rows.append({
                "dataset": ds, "split": "test", "config": pname,
                "pool_source": cfg["pool_dump"].name, "pool_kind": cfg["pool_kind"], "budget_k": k,
                "n_test": n, "n_train": len(train_gold),
                "n_train_entities": len(e_train), "n_trainval_entities": len(e_train_tv),
                "rho_train": f"{rho:.6f}", "rho_trainval": f"{rho_tv:.6f}",
                "c": f"{c:.6f}", "kappa": f"{kappa:.6f}",
                "c_full_source_run": f"{c_full:.6f}" if c_full is not None else "NA",
                "mem_score_train": f"{mem_score:.6f}", "r_mem_train": f"{r_mem:.6f}",
                "mem_score_trainval": f"{mem_score_tv:.6f}",
                "rho_raw": f"{rho_raw:.6f}" if freq_raw is not None else "NA",
                "kappa_raw": f"{kappa_raw:.6f}" if freq_raw is not None else "NA",
                "mem_score_raw": f"{mem_score_raw:.6f}" if freq_raw is not None else "NA",
                "mem_hits": mem_hits, "covered_n": covered, "kappa_n": kappa_ev,
                "top1_hit_dump": f"{top1:.6f}",
                "mem_impl_mismatch": mem_impl_mismatch,
                "gold_mismatch_vs_rog": n_mismatch, "gold_missing_vs_rog": n_missing,
                "notes": PROVENANCE[ds],
            })
            ds_summary["configs"][pname] = {
                "n": n, "c": c, "kappa": kappa, "rho": rho, "rho_trainval": rho_tv,
                "mem_score": mem_score, "mem_score_trainval": mem_score_tv, "r_mem": r_mem, "top1_dump": top1,
                "mem_impl_mismatch": mem_impl_mismatch,
                "mem_dump": dump_path.name,
            }
            if freq_raw is not None:
                ds_summary["configs"][pname].update({
                    "rho_raw": rho_raw, "kappa_raw": kappa_raw, "mem_score_raw": mem_score_raw,
                })
        # nested-prefix pools: c must be monotone non-decreasing in budget k
        budgets = sorted(c_by_budget)
        for b_small, b_large in zip(budgets, budgets[1:]):
            assert c_by_budget[b_small] <= c_by_budget[b_large] + 1e-12, \
                f"{ds}: c not monotone in budget: c@{b_small}={c_by_budget[b_small]} > c@{b_large}={c_by_budget[b_large]}"
        summary["datasets"][ds] = ds_summary

    # ---- write report -----------------------------------------------------------
    report_csv = RESULTS / "leakage_report.csv"
    fieldnames = list(rows[0].keys())
    with open(report_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    logger.info("wrote %s (%d rows)", report_csv, len(rows))

    summary["assertions"] = {
        "mem_le_kappa_le_rho": True,
        "mem_impl_mismatch_total": sum(r["mem_impl_mismatch"] for r in rows),
        "nested_pool_monotone": True,
    }
    with open(RESULTS / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("wrote %s", RESULTS / "audit_summary.json")
    logger.info("ALL ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
