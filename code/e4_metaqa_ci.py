#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""MetaQA full-test delta-tau bootstrap CI (completes the §5 third endpoint).

e4_analysis.py only produces the pooled (webqsp+cwq) bootstrap CI; the MetaQA row is a
§5-only endpoint and needs its own per-dataset CI. Reuses e4_audit's metrics/ranks/tau
machinery but points the record loaders at the full-test pools.

Outputs: work/results/e4_metaqa_delta_ci.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CODE = PROJECT / "code"
sys.path.insert(0, str(CODE))
import e4_audit as A  # noqa: E402

D = PROJECT
SEEDS = [42, 2026, 2027]
BOOT = 1000


def llm_full(model: str, k: int):
    out = []
    p = D / "results" / "e2_dump" / f"{model}_metaqa_full_pool{k}.jsonl"
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        q = json.loads(line)
        out.append({"id": str(q["id"]), "gold": set(q["gold"]), "hit": bool(q["hit"]),
                    "cov": bool(q["covered"]), "mem": bool(q["mem_hit"])})
    return out


def ind_full(k: int, freq: dict):
    out = []
    p = D / "results" / "e4_metaqa_full" / "dump_metaqa_p110_plain_full_s42.jsonl"
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        pool = [x[0] for x in r["pred"]][:k]
        g = set(r["gold"])
        cs = set(pool)
        best = None
        for e in cs:
            if e in freq:
                kk = (-freq.get(e, 0), e)
                if best is None or kk < best:
                    best = kk
        out.append({"id": str(r["id"]), "gold": g,
                    "hit": bool(pool and pool[0] in g),
                    "cov": bool(g & cs), "mem": bool(best and best[1] in g)})
    return out


def main() -> int:
    freq = json.load(open(D / "data" / "freq_train_metaqa.json", encoding="utf-8"))["freq_train"]
    A.ETRAIN_CURRENT = set(freq)

    recs = {}
    for m in ("qwen2.5-7b", "qwen3-4b", "llama3.2-3b"):
        for k in (100, 50):
            recs[f"{m}-R{1 if k == 100 else 2}"] = llm_full(m, k)
    for k in (100, 50):
        recs[f"indomain_0.19B-R{1 if k == 100 else 2}"] = ind_full(k, freq)

    tags = list(recs)
    n = len(recs[tags[0]])
    for t in tags:
        assert len(recs[t]) == n, t
    ids0 = [r["id"] for r in recs[tags[0]]]
    for t in tags:
        assert [r["id"] for r in recs[t]] == ids0, t

    # point estimates
    ms = {t: A.metrics(recs[t]) for t in tags}
    rt = A.ranks([ms[t]["r_star"] for t in tags])
    ra = A.ranks([ms[t]["hits1"] for t in tags])
    rb = A.ranks([ms[t]["lc"] for t in tags])
    tau_a = A.tau_b(ra, rt)[0]
    tau_b = A.tau_b(rb, rt)[0]

    out = {"n": n, "tau_A": tau_a, "tau_B": tau_b, "delta": tau_b - tau_a, "seeds": {}}
    for sd in SEEDS:
        rng = random.Random(sd)
        samples = sorted(A.boot_delta(recs, "metaqa", rng, n) for _ in range(BOOT))
        lo = samples[int(0.025 * BOOT)]
        hi = samples[int(0.975 * BOOT) - 1]
        out["seeds"][sd] = {"mean": sum(samples) / BOOT, "ci": [lo, hi],
                            "p_delta_gt0": sum(1 for s in samples if s > 0) / BOOT}
        print(f"seed {sd}: mean={sum(samples)/BOOT:+.4f} CI=[{lo:+.4f},{hi:+.4f}] "
              f"P(delta>0)={out['seeds'][sd]['p_delta_gt0']:.3f}", flush=True)

    (D / "results" / "e4_metaqa_delta_ci.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"point: tau_A={tau_a:+.4f} tau_B={tau_b:+.4f} delta={tau_b-tau_a:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
