#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact count bridges and lookup-vs-random identities for GNN-RAG pools (offline).

Reads only files shipped in the repository:
  results/gnnrag_official/pool_eval_{webqsp,cwq}.jsonl
  data/freq_train_{webqsp,cwq}.json

Writes results/gnnrag_pool_derivation.json with exact integer counts, mutually
exclusive partitions, and exact algebraic identities (verified to <1e-12).
"""
from __future__ import annotations

import json
from pathlib import Path


def load_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def analyze_ds(root: Path, ds: str):
    gdir = root / "results" / "gnnrag_official"
    recs = load_jsonl(gdir / f"pool_eval_{ds}.jsonl")
    det = {str(r["id"]): r for r in load_jsonl(gdir / f"{ds}_base_det.jsonl")}
    fm = json.loads((root / "data" / f"freq_train_{ds}.json").read_text(encoding="utf-8"))
    freq = fm["freq_train"]
    etrain = set(freq.keys())

    n = len(recs)
    N = [0, 0, 0, 0]
    n_off_h1 = n_h1_nonexact = 0
    cov_n = mem_n = 0
    sum_f_total = sf_A1 = sf_A2 = s1mf_B = 0.0
    nA1 = nA2 = 0
    gB_golds, gA1_golds, gA2_golds = [], [], []
    psizes_A1, psizes_A2, psizes_B = [], [], []

    for r in recs:
        cs = set(r["pool"])
        g = set(r["gold"])
        first = r["lines"][0] if r["lines"] else None
        in_p = first is not None and first in cs
        in_g = first is not None and first in g
        if in_p and in_g:
            N[0] += 1
        elif in_p and not in_g:
            N[1] += 1
        elif not in_p and in_g:
            N[2] += 1
        else:
            N[3] += 1

        h1_off = int(det[r["id"]]["hit1"])
        n_off_h1 += h1_off
        if h1_off and not in_g:
            n_h1_nonexact += 1

        # Recompute frequency-lookup flag independently from freq_train
        best = None
        for e in cs:
            if e in etrain:
                kk = (-freq.get(e, 0), e)
                if best is None or kk < best:
                    best = kk
        mem_flag = bool(best and best[1] in g)
        assert mem_flag == bool(r["mem"]), f"mem mismatch on {r['id']}"

        cov = bool(g & cs)
        fq = (len(g & cs) / len(cs)) if cs else 0.0
        sum_f_total += fq
        if not cov:
            assert fq == 0.0 and not mem_flag
        elif mem_flag:
            cov_n += 1
            mem_n += 1
            s1mf_B += (1.0 - fq)
            gB_golds.append(len(g & cs))
            psizes_B.append(len(cs))
        else:
            cov_n += 1
            if not (cs & etrain):
                nA1 += 1
                sf_A1 += fq
                gA1_golds.append(len(g & cs))
                psizes_A1.append(len(cs))
            else:
                nA2 += 1
                sf_A2 += fq
                gA2_golds.append(len(g & cs))
                psizes_A2.append(len(cs))

    assert sum(N) == n and nA1 + nA2 + mem_n == cov_n and cov_n <= n
    assert N[0] + N[1] + N[2] + N[3] == n
    # Official H@1 bridge exact integer identity: N_off_h1 = N1 + N3 + n_h1_nonexact
    assert n_off_h1 == N[0] + N[2] + n_h1_nonexact, (n_off_h1, N[0] + N[2] + n_h1_nonexact)

    floor = sum_f_total / n
    mem = mem_n / n
    tA1, tA2, tB = sf_A1 / n, sf_A2 / n, s1mf_B / n
    assert abs((floor - mem) - (tA1 + tA2 - tB)) < 1e-12

    bins = [("0 (empty)", lambda k: k == 0),
            ("1", lambda k: k == 1),
            ("2", lambda k: k == 2),
            ("3", lambda k: k == 3),
            ("4--5", lambda k: 4 <= k <= 5),
            ("6--10", lambda k: 6 <= k <= 10),
            ("11--20", lambda k: 11 <= k <= 20),
            ("$\\ge$21", lambda k: k >= 21)]
    brows = []
    for lbl, pred in bins:
        sub = [r for r in recs if pred(len(set(r["pool"])))]
        if not sub:
            continue
        nb = len(sub)
        brows.append({
            "label": lbl, "n": nb, "share": nb / n,
            "c": sum(1 for r in sub if set(r["gold"]) & set(r["pool"])) / nb,
            "mem": sum(1 for r in sub if r["mem"]) / nb,
            "floor": sum((len(set(r["gold"]) & set(r["pool"])) / len(r["pool"])) if r["pool"] else 0.0 for r in sub) / nb,
            "h_pool": sum(1 for r in sub if r["lines"] and r["lines"][0] in set(r["pool"]) and r["lines"][0] in set(r["gold"])) / nb,
            "out_pool": sum(1 for r in sub if not (r["lines"] and r["lines"][0] in set(r["pool"]))) / nb,
        })
        b = brows[-1]
        b["f_minus_mem_pt"] = (b["floor"] - b["mem"]) * 100.0
    assert sum(b["n"] for b in brows) == n, "pool bins do not partition all rows"

    return {
        "n": n,
        "partition": {
            "b1_inpool_gold": N[0], "b2_inpool_nongold": N[1],
            "b3_outpool_gold_exact": N[2], "b4_outpool_nongold_or_none": N[3],
            "sum_n": sum(N), "out_pool_total_n": N[2] + N[3],
            "rates_pct": [100.0 * x / n for x in N],
            "out_pool_total_pct": 100.0 * (N[2] + N[3]) / n,
        },
        "bridge_official_h1": {
            "official_h1_hits_n": n_off_h1, "official_h1_pct": 100.0 * n_off_h1 / n,
            "inpool_exact_gold_n": N[0], "outpool_exact_gold_n": N[2],
            "nonexact_string_n": n_h1_nonexact,
            "sum_n": N[0] + N[2] + n_h1_nonexact,
            "total_gap_n": n_off_h1 - N[0],
            "total_gap_pt": 100.0 * (n_off_h1 - N[0]) / n,
        },
        "lookup_vs_random": {
            "c_pct": 100.0 * cov_n / n, "n_cov": cov_n, "n_uncov": n - cov_n,
            "mem_n": mem_n, "mem_pct": 100.0 * mem_n / n,
            "floor_pct": 100.0 * floor, "f_minus_mem_pt": 100.0 * (floor - mem),
            "nA1_abstain": nA1, "shareA1_pct": 100.0 * nA1 / n,
            "cond_floor_A1_pct": 100.0 * sf_A1 / max(nA1, 1),
            "termA1_pt": 100.0 * tA1,
            "mean_goldA1": sum(gA1_golds) / max(len(gA1_golds), 1),
            "mean_pool_A1": sum(psizes_A1) / max(len(psizes_A1), 1),
            "nA2_wrongpick": nA2, "shareA2_pct": 100.0 * nA2 / n,
            "cond_floor_A2_pct": 100.0 * sf_A2 / max(nA2, 1),
            "termA2_pt": 100.0 * tA2,
            "mean_goldA2": sum(gA2_golds) / max(len(gA2_golds), 1),
            "mean_pool_A2": sum(psizes_A2) / max(len(psizes_A2), 1),
            "nB_hit": mem_n, "shareB_pct": 100.0 * mem_n / n,
            "cond_floor_B_pct": 100.0 * (1.0 - s1mf_B / max(mem_n, 1)),
            "termB_pt": 100.0 * tB,
            "mean_goldB": sum(gB_golds) / max(len(gB_golds), 1),
            "mean_pool_B": sum(psizes_B) / max(len(psizes_B), 1),
            "identity_pt": 100.0 * (tA1 + tA2 - tB),
        },
        "buckets": brows,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out = {ds: analyze_ds(root, ds) for ds in ("webqsp", "cwq")}
    dst = root / "results" / "gnnrag_pool_derivation.json"
    data = (json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    dst.write_bytes(data)
    print("wrote", dst, len(data), "bytes")


if __name__ == "__main__":
    main()
