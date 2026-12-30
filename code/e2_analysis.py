#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E2-B analysis: exposed/clean split + random-floor calibration for ALL systems.

Prereg: work/plan/e2_prereg.md (frozen 2026-12-05, bands must not be changed post hoc).

LLM-DID (primary, ALL questions, abstain=miss):
    DID = [hit(EXP) - hit(CLN)] - [rand(EXP) - rand(CLN)]
where rand(q) = |gold ∩ pool| / |pool| (uniform-random-within-pool floor, stored per question
as exp_hit). exposed = gold ∩ E_train ≠ ∅ (same freq maps as inference -> consistent split).

Also reported for cross-comparability with the in-domain DID table (indomain_leakage.csv):
covered-only precision DID = [r_sys(E) - r_sys(C)] - [r_rand(E) - r_rand(C)] over covered q.

Bands (prereg, per dataset, z>=2 or bootstrap 95% CI excludes 0):
  >=10pt on >=2/3 datasets -> "leaderboard subjects benefit on exposed subset" holds (claim 2 full)
  3-10pt                    -> mixed: both mechanisms, report side by side
  <3pt  on >=2/3 datasets   -> honest split: leakage mainly hurts fine-tuned line

In-domain 0.19B rows reuse the provenance-verified dumps (<REFDATA> read-only):
  webqsp: dump_webqsp_test_listwise_s42.json (canonical, hits1 0.4118)
  cwq   : dump_cwq_test_rwkv_ft200.json
  metaqa: dump_metaqa_p110_plain.json (2000-question stride sample)
Pool variants: R1 = canonical stored pool; R2 = top-50 truncation (v1.1 sec 6 "top-k 50").

Outputs:
  work/results/e2_results.csv        one row per (model, dataset, pool) with EXP/CLN columns
  work/results/e2_split_tests.json   per-config DID + z + bootstrap CIs (seeds 42/2026/2027)
                                     + per-dataset band verdicts + overall claim verdict
"""
from __future__ import annotations

import csv
import json
import os
import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from indomain_leakage import load_records, question_records, subset_stats  # noqa: E402

RESULTS = PROJECT / "results"
DUMPS = RESULTS / "e2_dump"
REF = Path(os.environ.get("REFDATA", "REFDATA"))
BUNDLE = Path(os.environ.get("REFBUNDLE", "REFBUNDLE"))

LLMS = ["qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
DATASETS = ["webqsp", "cwq", "metaqa"]
LLM_POOLS = {"webqsp": [100, 50], "cwq": [200, 50], "metaqa": [100, 50]}
INDOMAIN_POOLS = {"webqsp": [100, 50], "cwq": ["full", 50], "metaqa": [100, 50]}
INDOMAIN_DUMP = {
    "webqsp": REF / "dump_webqsp_test_listwise_s42.json",
    "cwq": REF / "dump_cwq_test_rwkv_ft200.json",
    "metaqa": BUNDLE / "dump_metaqa_p110_plain.json",
}

BOOT_SEEDS = [42, 2026, 2027]
BOOT_N = 2000


def load_freq(dataset: str):
    p = json.load(open(PROJECT / "data" / f"freq_train_{dataset}.json", encoding="utf-8"))
    return p["freq_train"], set(p["freq_train"])


def trunc_records(dump_path: Path, field: str, k) -> list:
    """Re-emit records with pool truncated to top-k ('full' = as stored)."""
    out = []
    for rec in load_records(dump_path):
        pool = rec[field]
        if field == "cand":
            pool = [c["e"] for c in pool]
        else:
            pool = [p[0] if isinstance(p, (list, tuple)) else p for p in pool]
        if k != "full":
            pool = pool[:k]
        out.append({"id": rec["id"], "question": rec.get("question", ""),
                    "gold": rec["gold"], "pool": pool})
    return out


def subset_mean(qs, key) -> float:
    return (sum(q[key] for q in qs) / len(qs)) if qs else 0.0


def two_prop_z(h1: float, n1: int, h2: float, n2: int) -> float:
    pp = (h1 * n1 + h2 * n2) / max(n1 + n2, 1)
    se = math.sqrt(pp * (1 - pp) * (1 / max(n1, 1) + 1 / max(n2, 1)))
    return (h1 - h2) / se if se > 0 else 0.0


def bootstrap_did(exp, cln, seeds=BOOT_SEEDS, n=BOOT_N):
    """Resample questions within each subset; recompute LLM-DID; per-seed 95% CI.

    Returns (point, widest CI over seeds, per-seed CIs).
    """
    import random
    cis = {}
    for sd in seeds:
        rng = random.Random(sd)
        ne, nc = len(exp), len(cln)
        if ne == 0 or nc == 0:
            cis[sd] = None
            continue
        stats = []
        for _ in range(n):
            he = sum(exp[rng.randrange(ne)]["hit"] for _ in range(ne)) / ne
            hc = sum(cln[rng.randrange(nc)]["hit"] for _ in range(nc)) / nc
            re_ = sum(exp[rng.randrange(ne)]["exp_hit"] for _ in range(ne)) / ne
            rc = sum(cln[rng.randrange(nc)]["exp_hit"] for _ in range(nc)) / nc
            stats.append((he - hc) - (re_ - rc))
        stats.sort()
        cis[sd] = (stats[int(0.025 * n)], stats[min(int(0.975 * n), n - 1)])
    los = [c[0] for c in cis.values() if c]
    his = [c[1] for c in cis.values() if c]
    widest = (min(los), max(his)) if los else None
    return widest, cis


def analyze_llm_run(path: Path, freq: dict, e_train: set) -> dict:
    """LLM per-question records from e2_infer.py already carry hit/exposed/exp_hit/etc."""
    qs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    # integrity: exposed must match the frozen freq map (recompute, do not trust)
    for q in qs:
        assert q["exposed"] == bool(set(q["gold"]) & e_train), f"exposed mismatch id={q['id']}"
    exp = [q for q in qs if q["exposed"]]
    cln = [q for q in qs if not q["exposed"]]
    return _analyze(qs, exp, cln, freq, e_train, abstain_rate=1 - subset_mean(qs, "parse_ok"))


def analyze_indomain(dataset: str, k, freq: dict, e_train: set) -> dict:
    recs = trunc_records(INDOMAIN_DUMP[dataset], "pred", k)
    # gold comes from the dump itself (provenance verified upstream)
    tmp = DUMPS / f"_indomain_{dataset}_pool{k}.jsonl"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    qs = question_records(tmp, "pool", freq, e_train, None)
    tmp.unlink()
    exp = [q for q in qs if q["exposed"]]
    cln = [q for q in qs if not q["exposed"]]
    return _analyze(qs, exp, cln, freq, e_train, abstain_rate=0.0)


def _analyze(qs, exp, cln, freq, e_train, abstain_rate) -> dict:
    se, sc = subset_stats(exp, freq, e_train), subset_stats(cln, freq, e_train)
    sa = subset_stats(qs, freq, e_train)
    hit_e, hit_c = se.get("hit", 0.0), sc.get("hit", 0.0)
    rand_e = subset_mean(exp, "exp_hit")
    rand_c = subset_mean(cln, "exp_hit")
    did_all = (hit_e - hit_c) - (rand_e - rand_c)
    did_cov = (se.get("r_sys", 0.0) - sc.get("r_sys", 0.0)) - (se.get("r_rand", 0.0) - sc.get("r_rand", 0.0))
    z = two_prop_z(hit_e, se.get("n", 0), hit_c, sc.get("n", 0))
    widest, cis = bootstrap_did(
        [{"hit": q["hit"], "exp_hit": q["exp_hit"]} for q in exp],
        [{"hit": q["hit"], "exp_hit": q["exp_hit"]} for q in cln])
    n_all = sa.get("n", 0)
    hits_all = sa.get("hit", 0.0)
    c_all = sa.get("cov", 0.0)
    mem_all = sa.get("mem", 0.0)
    kappa_all = subset_mean(qs, "kappa")
    lc = (hits_all - mem_all) / c_all if c_all > 0 else None
    return {
        "n_all": n_all, "n_exp": se.get("n", 0), "n_cln": sc.get("n", 0),
        "hit_all": hits_all, "hit_exp": hit_e, "hit_cln": hit_c,
        "rand_all": subset_mean(qs, "exp_hit"), "rand_exp": rand_e, "rand_cln": rand_c,
        "did_all": did_all, "did_cov": did_cov, "z": z,
        "ci_widest": widest, "ci_per_seed": cis,
        "r_sys_exp": se.get("r_sys", 0.0), "r_sys_cln": sc.get("r_sys", 0.0),
        "r_rand_exp": se.get("r_rand", 0.0), "r_rand_cln": sc.get("r_rand", 0.0),
        "cov_all": c_all, "covq_exp": se.get("covq", 0), "covq_cln": sc.get("covq", 0),
        "kappa_all": kappa_all, "mem_all": mem_all, "lc_score": lc,
        "abstain_rate": abstain_rate,
    }


def band(did: float, ci) -> str:
    sig = ci is not None and (ci[0] > 0 or ci[1] < 0)
    if did >= 0.10:
        return ">=10pt" + (" (CI excludes 0)" if sig else " (CI includes 0)")
    if did >= 0.03:
        return "3-10pt"
    return "<3pt"


def main() -> int:
    freqs = {d: load_freq(d) for d in DATASETS}
    rows, tests = [], {"configs": {}, "datasets": {}, "overall": {}}
    for model in LLMS + ["indomain_0.19B"]:
        pools = LLM_POOLS if model != "indomain_0.19B" else INDOMAIN_POOLS
        for ds in DATASETS:
            freq, e_train = freqs[ds]
            for k in pools[ds]:
                if model == "indomain_0.19B":
                    m = analyze_indomain(ds, k, freq, e_train)
                    tag = f"indomain_0.19B_{ds}_pool{k}"
                else:
                    p = DUMPS / f"{model}_{ds}_pool{k}.jsonl"
                    if not p.exists():
                        print(f"MISSING {p.name}")
                        continue
                    m = analyze_llm_run(p, freq, e_train)
                    tag = f"{model}_{ds}_pool{k}"
                rows.append({"model": model, "dataset": ds, "pool": k, "tag": tag, **m})
                tests["configs"][tag] = m

    # per-dataset verdicts (LLMs only; primary pool = the larger R1 pool)
    for ds in DATASETS:
        per_ds = {}
        for model in LLMS:
            k1 = LLM_POOLS[ds][0]
            tag = f"{model}_{ds}_pool{k1}"
            m = tests["configs"].get(tag)
            if not m:
                continue
            per_ds[model] = {"did": m["did_all"], "ci": m["ci_widest"], "z": m["z"],
                             "band": band(m["did_all"], m["ci_widest"])}
        if per_ds:
            dids = [v["did"] for v in per_ds.values()]
            n_sig = sum(1 for v in per_ds.values()
                        if v["ci"] and (v["ci"][0] > 0 or v["ci"][1] < 0) and abs(v["did"]) >= 0.10)
            per_ds["dataset_mean_did"] = sum(dids) / len(dids)
            tests["datasets"][ds] = per_ds

    # overall prereg verdict on primary pools: >=10pt with CI excluding 0 on >=2/3 datasets
    lit = [ds for ds, v in tests["datasets"].items()
           if sum(1 for mm in LLMS if mm in v and v[mm]["band"].startswith(">=10pt")
                  and "excludes 0" in v[mm]["band"]) >= 2]
    low = [ds for ds, v in tests["datasets"].items()
           if sum(1 for mm in LLMS if mm in v and v[mm]["band"] == "<3pt") >= 2]
    if len(lit) >= 2:
        tests["overall"]["verdict"] = (
            "LLM-DID >=10pt on >=2/3 datasets (>=2/3 models per dataset, CI excludes 0): "
            "'leaderboard subjects benefit on the exposed subset' holds -> claim 2 full; "
            "mechanism label: popularity prior / world-knowledge channel (NO split memorization)")
    elif len(low) >= 2:
        tests["overall"]["verdict"] = (
            "LLM-DID <3pt on >=2/3 datasets: honest split -> leakage mainly hurts the fine-tuned "
            "line; claim 2 steps down to supporting note; 0.19B DID interpretation scope narrowed")
    else:
        tests["overall"]["verdict"] = "mixed zone: both mechanisms coexist, report side by side"
    tests["overall"]["datasets_lit"] = lit
    tests["overall"]["datasets_low"] = low

    cols = ["model", "dataset", "pool", "tag", "n_all", "n_exp", "n_cln",
            "hit_all", "hit_exp", "hit_cln", "rand_all", "rand_exp", "rand_cln",
            "did_all", "did_cov", "z", "ci_widest", "r_sys_exp", "r_sys_cln",
            "r_rand_exp", "r_rand_cln", "cov_all", "covq_exp", "covq_cln",
            "kappa_all", "mem_all", "lc_score", "abstain_rate"]
    with open(RESULTS / "e2_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {}
            for c in cols:
                v = r.get(c)
                if isinstance(v, (dict, tuple, list)):
                    v = json.dumps(v, default=str)
                out[c] = v
            w.writerow(out)
    (RESULTS / "e2_split_tests.json").write_text(
        json.dumps(tests, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    print(f"rows: {len(rows)}")
    for r in rows:
        ci = r["ci_widest"]
        print(f"{r['tag']}: DID_all={r['did_all']:+.4f} (z={r['z']:+.2f}, "
              f"CI=[{ci[0]:+.4f},{ci[1]:+.4f}]) DID_cov={r['did_cov']:+.4f} "
              f"hit {r['hit_exp']:.3f}/{r['hit_cln']:.3f} band={band(r['did_all'], ci)} "
              f"| Hits@1={r['hit_all']:.4f} c={r['cov_all']:.4f} mem={r['mem_all']:.4f} "
              f"lc={r['lc_score'] if r['lc_score'] is None else round(r['lc_score'], 4)} "
              f"abstain={r['abstain_rate']:.3f}")
    print("datasets:", {ds: round(v.get('dataset_mean_did', 0), 4) for ds, v in tests["datasets"].items()})
    print("verdict:", tests["overall"]["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
