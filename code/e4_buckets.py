#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""P0-1b/P0-2/P1-11: bucketed E4 + external systems + merged-clean test.

Extends the 3-benchmark, 8-system E4 to:
  (a) WITHIN-benchmark buckets (hop / question-length tertile / pool-size median)
      -> turns the 3-point regime plot into 9-12 points;
  (b) 6 EXTERNAL per-question prediction sets (ext_bert/t5/qwen path/plain,
      WebQSP, 1,627 rows each) joined to the panel pool -> a real
      "leaderboard" of 14 systems;
  (c) a pooled clean-split test over WebQSP+CWQ (power analysis, P1-11).

All tau are tau-b with average ties. Truth r* = covered-conditional precision on
the clean split, per bucket. Output: work/results/e4_buckets.json + printed table.
"""
import ast
import json
import os
import sys
from itertools import combinations
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
RES = WORK / "results"
REF = Path(os.environ.get("REFDATA", "REFDATA"))
sys.path.insert(0, str(WORK / "code"))
import e4_audit as A  # noqa: E402

LLMS = ["qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
EXT_FILES = {
    "ext-BERT-path": "ext_bert_path_test.json.preds.jsonl",
    "ext-BERT-plain": "ext_bert_plain_test.json.preds.jsonl",
    "ext-T5-path": "ext_t5_path_test.json.preds.jsonl",
    "ext-Qwen-path": "ext_qwen_path_test.json.preds.jsonl",
    "ext-Qwen-path-ft": "ext_qwen_path_trained_test.json.preds.jsonl",
    "ext-Qwen-plain": "ext_qwen_plain_test.json.preds.jsonl",
}


def freq_map(ds):
    p = json.load(open(WORK / "data" / f"freq_train_{ds}.json", encoding="utf-8"))
    return p["freq_train"], set(p["freq_train"])


def pool_map_webqsp(k=100):
    """Shared panel pool (pred top-k) keyed by str(id)."""
    out = {}
    for r in json.load(open(REF / "dump_webqsp_test_listwise_s42.json", encoding="utf-8")):
        pool = [x[0] if isinstance(x, (list, tuple)) else x for x in r["pred"]][:k]
        out[str(r["id"])] = {"pool": pool, "gold": set(r["gold"]),
                             "question": r.get("question", "")}
    return out


def panel_recs_webqsp(k, freq, etrain):
    """0.19B panel system records at top-k (hit/cov/mem from its own pred order)."""
    out = []
    for r in json.load(open(REF / "dump_webqsp_test_listwise_s42.json", encoding="utf-8")):
        pred = [x[0] if isinstance(x, (list, tuple)) else x for x in r["pred"]][:k]
        g = set(r["gold"])
        cs = set(pred)
        best = None
        for e in cs:
            if e in etrain:
                kk = (-freq.get(e, 0), e)
                if best is None or kk < best:
                    best = kk
        out.append({"id": str(r["id"]), "gold": g,
                    "hit": bool(pred and pred[0] in g),
                    "cov": bool(g & cs), "mem": bool(best and best[1] in g)})
    return out


def llm_recs_webqsp(model, k):
    out = []
    for line in open(RES / "e2_dump" / f"{model}_webqsp_pool{k}.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        q = json.loads(line)
        out.append({"id": str(q["id"]), "gold": set(q["gold"]), "hit": bool(q["hit"]),
                    "cov": bool(q["covered"]), "mem": bool(q["mem_hit"]),
                    "pool_size": int(q["pool_size"]), "qlen": len(q.get("question", ""))})
    return out


def ext_recs(path, pool_map, freq, etrain):
    """External reader joined to the shared panel pool.

    Pool rule (Section 3 Scope): a prediction counts as a hit iff it is a member
    of the stated pool cs AND in gold g; out-of-pool strings are scored as misses
    (abstention), so hit => cov holds on every question."""
    out = []
    n_out_of_pool = 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        qid = str(r["id"])
        pm = pool_map[qid]
        pred = r["pred"]
        g = pm["gold"]
        cs = set(pm["pool"])
        in_pool = pred in cs
        if not in_pool:
            n_out_of_pool += 1
        best = None
        for e in cs:
            if e in etrain:
                kk = (-freq.get(e, 0), e)
                if best is None or kk < best:
                    best = kk
        out.append({"id": qid, "gold": g,
                    "hit": bool(in_pool and pred in g),
                    "cov": bool(g & cs), "mem": bool(best and best[1] in g),
                    "out_of_pool": not in_pool})
    out[-1]["_n_out"] = n_out_of_pool  # stash on last record for reporting
    return out


def gnnrag_recs(ds, pool_map, freq, etrain):
    """Official GNN-RAG reader predictions (rearev-sbert release, RoG-7B reader)
    evaluated on GNN-RAG's own released candidate pools (cand = GNN answer nodes;
    CWQ pool file built from the release's test.info + entities_names.json).

    Pool rule: primary hit = first non-empty predicted line belongs to BOTH the
    pool name set cs and gold g (out-of-pool predictions are misses), so hit => cov
    on every question. Frequency lookup and coverage use the same pool cs.
    Single source of truth used by both e4_buckets.py and eval_scores.py."""
    pdir = RES / "e4_external"
    preds = {str(r["id"]): r for r in
             (json.loads(l) for l in open(pdir / f"gnnrag_{ds}_predictions.jsonl",
                                          encoding="utf-8") if l.strip())}
    pool_file = (REF / "gnnrag_webqsp_test.jsonl") if ds == "webqsp" else (
        pdir / "gnnrag_cwq_test.jsonl")
    pools = {str(r["id"]): r for r in
             (json.loads(l) for l in open(pool_file, encoding="utf-8") if l.strip())}
    out = []
    n_out = n_any_pool = 0
    psizes = []
    for qid, pm in pool_map.items():
        pr = preds[qid]
        cand = pools[qid]["cand"]
        cand_names = [c[1] for c in cand if len(c) > 1 and isinstance(c[1], str)]
        cs = set(cand_names)
        psizes.append(len(cs))
        g = pm["gold"]
        lines = [s.strip() for s in str(pr["prediction"]).splitlines() if s.strip()]
        first = lines[0] if lines else None
        in_pool = first is not None and first in cs
        if not in_pool:
            n_out += 1
        any_pool = any(s in cs and s in g for s in lines)
        n_any_pool += any_pool
        best = None
        for e in cs:
            if e in etrain:
                kk = (-freq.get(e, 0), e)
                if best is None or kk < best:
                    best = kk
        out.append({"id": qid, "gold": g,
                    "hit": bool(in_pool and first in g),
                    "hit_any_pool": bool(any_pool), "cov": bool(g & cs),
                    "mem": bool(best and best[1] in g), "out_of_pool": not in_pool})
    out[-1]["_n_out"] = n_out
    out[-1]["_n_any_pool"] = n_any_pool
    out[-1]["_pool_stats"] = {
        "pool_median": float(sorted(psizes)[len(psizes) // 2]),
        "pool_mean": sum(psizes) / len(psizes),
        "pool_max": int(max(psizes)),
        "n": len(out),
    }
    return out


def metrics(recs, idx):
    n = len(idx)
    hit = cov = mem = 0
    clean = [i for i in idx if not (recs[i]["gold"] & A.ETRAIN_CURRENT)]
    cc = [i for i in clean if recs[i]["cov"]]
    c = sum(recs[i]["cov"] for i in idx) / n
    h = sum(recs[i]["hit"] for i in idx) / n
    return {
        "hits1": h,
        "c": c,
        "mem": sum(recs[i]["mem"] for i in idx) / n,
        "lc": (h - sum(recs[i]["mem"] for i in idx) / n) / c if c > 0 else 0.0,
        "r_star": sum(recs[i]["hit"] for i in cc) / len(cc) if cc else 0.0,
        "n_clean": len(clean), "n_cc": len(cc),
    }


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
    den = ((con + dis + tx) * (con + dis + ty)) ** 0.5
    return (con - dis) / den if den else 0.0


def avg_ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
    rk = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-12:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            rk[order[t]] = avg
        i = j + 1
    return rk


def bucket_tau(recs_by_sys, tags, idx):
    ms = {t: metrics(recs_by_sys[t], idx) for t in tags}
    rt = avg_ranks([ms[t]["r_star"] for t in tags])
    ra = avg_ranks([ms[t]["hits1"] for t in tags])
    rb = avg_ranks([ms[t]["lc"] for t in tags])
    ta = tau_b(ra, rt)
    tb = tau_b(rb, rt)
    return {"tau_A": ta, "tau_B": tb, "delta": tb - ta,
            "n": len(idx), "n_clean": ms[tags[0]]["n_clean"],
            "truth_order": sorted(tags, key=lambda t: -ms[t]["r_star"])}


def main() -> int:
    freq, etrain = freq_map("webqsp")
    A.ETRAIN_CURRENT = etrain
    pool_map = pool_map_webqsp(100)
    meta = json.load(open(WORK / "data" / "webqsp_bucket_meta.json", encoding="utf-8"))

    # ---- internal 8 systems (WebQSP) ----
    recs = {}
    for m in LLMS:
        for k, v in ((100, "R1"), (50, "R2")):
            recs[f"{m}-{v}"] = llm_recs_webqsp(m, k)
    for k, v in ((100, "R1"), (50, "R2")):
        recs[f"indomain_0.19B-{v}"] = panel_recs_webqsp(k, freq, etrain)
    ids0 = [r["id"] for r in recs["indomain_0.19B-R1"]]
    for t in recs:
        assert [r["id"] for r in recs[t]] == ids0, t
    tags = list(recs)

    # ---- external systems joined on the same pool ----
    ext_out = {}
    for name, fn in EXT_FILES.items():
        r = ext_recs(REF / fn, pool_map, freq, etrain)
        assert [x["id"] for x in r] == ids0, name
        n_out = r[-1].pop("_n_out")
        ext_out[name] = {"n_out_of_pool": n_out}
        recs[name] = r
    # ---- official GNN-RAG full system on its own released pool ----
    gnn = gnnrag_recs("webqsp", pool_map, freq, etrain)
    assert [x["id"] for x in gnn] == ids0, "gnnrag webqsp join"
    n_out = gnn[-1].pop("_n_out")
    n_any_pool = gnn[-1].pop("_n_any_pool")
    pst = gnn[-1].pop("_pool_stats")
    ext_out["GNN-RAG (official, own pool)"] = {
        "n_out_of_pool": n_out, "out_of_pool_rate": n_out / len(gnn),
        "any_pool_hit": n_any_pool, "any_pool_hit_rate": n_any_pool / len(gnn),
        "pool_first_hit_rate": sum(r["hit"] for r in gnn) / len(gnn),
        **pst}
    recs["GNN-RAG-official"] = gnn
    tags_ext = list(recs)

    # ---- (a) whole-benchmark, 8 vs 14 vs 15 systems ----
    # tags = 8 internal; tags_ext = 8 internal + 6 external (no GNN-RAG);
    # tags_all = 15 (adds GNN-RAG-official). Computed once each, saved, and the
    # print block below only reports saved values (recomputing here would run
    # under whatever A.ETRAIN_CURRENT is live at print time).
    tags_no_gnn = [t for t in recs if t != "GNN-RAG-official"]
    res = {"webqsp_8sys": bucket_tau(recs, tags, range(len(ids0))),
           "webqsp_14sys": bucket_tau(recs, tags_no_gnn, range(len(ids0))),
           "webqsp_15sys": bucket_tau(recs, list(recs), range(len(ids0))),
           "external_out_of_pool": ext_out}

    # ---- (b) buckets ----
    buckets = {}
    # hop buckets (webqsp: 1/2; unreached -> separate)
    def idx_by(pred):
        return [i for i, r in enumerate(recs[tags[0]]) if pred(meta.get(r["id"], {}))]

    hop_vals = sorted({meta.get(i, {}).get("hop", -1) for i in ids0})
    for h in hop_vals:
        idx = idx_by(lambda m, h=h: m.get("hop", -1) == h)
        if len(idx) >= 50:
            buckets[f"hop={h}"] = bucket_tau(recs, tags, idx)
    # question-length tertiles
    ql = sorted(meta.get(i, {}).get("qlen", 0) for i in ids0)
    q1, q2 = ql[len(ql) // 3], ql[2 * len(ql) // 3]
    for lbl, pred in (("qlen_short", lambda m: m["qlen"] <= q1),
                      ("qlen_mid", lambda m: q1 < m["qlen"] <= q2),
                      ("qlen_long", lambda m: m["qlen"] > q2)):
        idx = idx_by(pred)
        buckets[lbl] = bucket_tau(recs, tags, idx)
        buckets[lbl]["cut"] = [q1, q2]
    # pool-size split: truncated pool (<100) vs full pool (=100)
    for lbl, pred in (("pool_truncated", lambda r: r.get("pool_size", 0) < 100),
                      ("pool_full", lambda r: r.get("pool_size", 0) >= 100)):
        idx = [i for i, r in enumerate(recs["qwen2.5-7b-R1"]) if pred(r)]
        if len(idx) >= 50:
            buckets[lbl] = bucket_tau(recs, tags, idx)
            buckets[lbl]["n_full"] = sum(1 for i in idx if pred(recs["qwen2.5-7b-R1"][i]))
    res["webqsp_buckets"] = buckets

    # ---- (c) CWQ hop buckets (2/3/4) for the second real benchmark ----
    freq_c, etrain_c = freq_map("cwq")
    A.ETRAIN_CURRENT = etrain_c
    meta_c = json.load(open(WORK / "data" / "cwq_bucket_meta.json", encoding="utf-8"))
    recs_c = {}
    for m in LLMS:
        for k, v in ((200, "R1"), (50, "R2")):
            recs_c[f"{m}-{v}"] = A.records_llm(m, "cwq", k)
    for k, v in ((None, "R1"), (50, "R2")):
        recs_c[f"indomain_0.19B-{v}"] = A.records_ind("cwq", k)
    # official GNN-RAG on its own released pool (CWQ) -- shared helper
    ids_c = [r["id"] for r in recs_c["indomain_0.19B-R1"]]
    pool_map_c = {}
    for r in json.load(open(REF / "_cwq_test_pool.json", encoding="utf-8")):
        pool_map_c[str(r["id"])] = {"gold": set(r["gold"])}
    gnn_c = gnnrag_recs("cwq", pool_map_c, freq_c, etrain_c)
    n_out_c = gnn_c[-1].pop("_n_out")
    gnn_c[-1].pop("_n_any_pool")
    pst_c = gnn_c[-1].pop("_pool_stats")
    recs_c["GNN-RAG-official"] = gnn_c
    res["cwq_gnnrag"] = {"n_out_of_pool": n_out_c, "n": len(gnn_c),
                         "out_of_pool_rate": n_out_c / len(gnn_c),
                         "pool_first_hit_rate": sum(r["hit"] for r in gnn_c) / len(gnn_c),
                         **pst_c}
    for t in recs_c:
        assert [r["id"] for r in recs_c[t]] == ids_c, t
    for t in list(recs) + list(recs_c):
        rr = recs[t] if t in recs else recs_c[t]
        assert all(r["hit"] <= r["cov"] for r in rr), f"hit>cov in {t}"
    ids_c = [r["id"] for r in recs_c["indomain_0.19B-R1"]]
    for t in recs_c:
        assert [r["id"] for r in recs_c[t]] == ids_c, t
    cwq_buckets = {}
    for h in sorted({meta_c.get(i, {}).get("hop", -1) for i in ids_c}):
        idx = [i for i, qid in enumerate(ids_c) if meta_c.get(qid, {}).get("hop", -1) == h]
        if len(idx) >= 50:
            cwq_buckets[f"hop={h}"] = bucket_tau(recs_c, list(recs_c), idx)
    res["cwq_9sys"] = bucket_tau(recs_c, list(recs_c), range(len(ids_c)))
    res["cwq_buckets"] = cwq_buckets

    # ---- (d) merged clean test across webqsp+cwq (P1-11) ----
    # rank the 8 internal systems on the UNION of clean questions of both datasets,
    # with per-dataset r* mapped into a common scale by pooling hits:
    # simpler robust variant: merge the two per-dataset clean subsets into one index
    # list with a shared truth = pooled covered-precision per system.
    A.ETRAIN_CURRENT = etrain
    pooled_clean = []
    for i, r in enumerate(recs["indomain_0.19B-R1"]):
        if not (r["gold"] & etrain):
            pooled_clean.append(("webqsp", i))
    A.ETRAIN_CURRENT = etrain_c
    for i, r in enumerate(recs_c["indomain_0.19B-R1"]):
        if not (r["gold"] & etrain_c):
            pooled_clean.append(("cwq", i))
    ms_pool = {}
    for t in tags:
        cc = [(_ds, i) for _ds, i in pooled_clean
              if (recs[t] if _ds == "webqsp" else recs_c[t])[i]["cov"]]
        ch = sum((recs[t] if d == "webqsp" else recs_c[t])[i]["hit"] for d, i in cc)
        ms_pool[t] = {"r_star_pooled": ch / len(cc) if cc else 0.0}
    # pooled standard-test metrics for A/B rankings (per dataset, then averaged)
    A.ETRAIN_CURRENT = etrain
    m_w = {t: metrics(recs[t], range(len(ids0))) for t in tags}
    A.ETRAIN_CURRENT = etrain_c
    m_c = {t: metrics(recs_c[t], range(len(ids_c))) for t in tags}
    for t in tags:
        ms_pool[t]["lc"] = (m_w[t]["lc"] + m_c[t]["lc"]) / 2
        ms_pool[t]["hits1"] = (m_w[t]["hits1"] + m_c[t]["hits1"]) / 2
    rt = avg_ranks([ms_pool[t]["r_star_pooled"] for t in tags])
    ra = avg_ranks([ms_pool[t]["hits1"] for t in tags])
    rb = avg_ranks([ms_pool[t]["lc"] for t in tags])
    res["pooled_clean_1979"] = {
        "n_clean": len(pooled_clean),
        "tau_A": tau_b(ra, rt), "tau_B": tau_b(rb, rt),
        "delta": tau_b(rb, rt) - tau_b(ra, rt),
        "truth_order": sorted(tags, key=lambda t: -ms_pool[t]["r_star_pooled"])}

    out = RES / "e4_buckets.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print("== webqsp 8sys:", {k: round(v, 3) for k, v in res["webqsp_8sys"].items()
                              if k.startswith("tau") or k == "delta"})
    print("== webqsp 14sys:", {k: round(v, 3) for k, v in res["webqsp_14sys"].items()
                               if k.startswith("tau") or k == "delta"})
    print("== webqsp 15sys (+GNN-RAG):", {k: round(v, 3) for k, v in
                                          res["webqsp_15sys"].items()
                                          if k.startswith("tau") or k == "delta"})
    print("== cwq 9sys (+GNN-RAG):", {k: round(v, 3) for k, v in
                                      res["cwq_9sys"].items()
                                      if k.startswith("tau") or k == "delta"})
    print("   external out-of-pool rates:", {k: round(v["n_out_of_pool"] / 1627, 3)
                                             for k, v in ext_out.items()})
    print("   GNN-RAG:", {k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in ext_out.get("GNN-RAG (official, own pool)", {}).items()},
          "| cwq out-of-pool:", res["cwq_gnnrag"]["n_out_of_pool"])
    for k, v in buckets.items():
        print(f"[bucket {k}] tau_A={v['tau_A']:+.3f} tau_B={v['tau_B']:+.3f} "
              f"delta={v['delta']:+.3f} (n={v['n']}, clean={v['n_clean']})")
    for k, v in cwq_buckets.items():
        print(f"[cwq {k}] tau_A={v['tau_A']:+.3f} tau_B={v['tau_B']:+.3f} "
              f"delta={v['delta']:+.3f} (n={v['n']}, clean={v['n_clean']})")
    p = res["pooled_clean_1979"]
    print(f"[pooled clean n={p['n_clean']}] tau_A={p['tau_A']:+.3f} tau_B={p['tau_B']:+.3f} "
          f"delta={p['delta']:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
