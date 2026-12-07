#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Bullet-3 DID computation: exposed-clean selection gap for each arm dump.

Reuses the exact machinery of indomain_leakage.py (question_records / subset_stats /
bootstrap_ci) so bullet-3 DID values are directly comparable with the panel numbers.

Inputs:
  work/results/bullet3_{arm}_s{seed}_dump.jsonl   (arms B/C, canonical protocol)
  <REFDATA>{42,1234,2027,3407,777}.json
                                                  (arm A reference, published panel)

Outputs:
  work/results/bullet3_did.csv          one row per dump
  work/results/bullet3_did_summary.json per-arm mean±std, prereg band verdict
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
from indomain_leakage import bootstrap_ci, load_records, question_records, subset_stats  # noqa: E402

RESULTS = PROJECT / "results"
REF = Path(os.environ.get("REFDATA", "REFDATA"))

freq = json.load(open(PROJECT / "data" / "freq_train_webqsp.json", encoding="utf-8"))["freq_train"]
e_train = set(freq)

PANEL = [42, 1234, 2027, 3407, 777]
ARMS = [("decontam", 42), ("decontam", 2027), ("decontam", 1234),
        # P2-13 (2026-12-06): aligned to the panel's 5-seed set
        ("decontam", 3407), ("decontam", 777),
        ("randomdrop", 42), ("randomdrop", 2027), ("randomdrop", 1234),
        ("randomdrop", 3407), ("randomdrop", 777),
        # diagnostic arms: decontam verifier + panel walker rel-head (pool held at panel level)
        ("decontamv", 42), ("decontamv", 2027), ("decontamv", 1234),
        ("decontamv", 3407), ("decontamv", 777),
        ("randomdropv", 42), ("randomdropv", 2027), ("randomdropv", 1234),
        ("randomdropv", 3407), ("randomdropv", 777)]


def compute_dump(dump_path: Path) -> dict:
    qs = question_records(dump_path, "pred", freq, e_train, None)
    exposed = [q for q in qs if q["exposed"]]
    clean = [q for q in qs if not q["exposed"]]
    se = subset_stats(exposed, freq, e_train)
    sc = subset_stats(clean, freq, e_train)
    d_r = se["r_sys"] - sc["r_sys"]
    d_rand = se["r_rand"] - sc["r_rand"]
    did = d_r - d_rand
    cov_e = [q for q in exposed if q["covered"]]
    cov_c = [q for q in clean if q["covered"]]
    ci_e = bootstrap_ci([1.0 if q["hit"] else 0.0 for q in cov_e], seed=42)
    ci_c = bootstrap_ci([1.0 if q["hit"] else 0.0 for q in cov_c], seed=42)
    # z-test two proportions (hit_exp vs hit_clean)
    p1, n1, p2, n2 = se["hit"], se["n"], sc["hit"], sc["n"]
    pp = (p1 * n1 + p2 * n2) / max(n1 + n2, 1)
    se_z = math.sqrt(pp * (1 - pp) * (1 / max(n1, 1) + 1 / max(n2, 1)))
    z = (p1 - p2) / se_z if se_z > 0 else 0.0
    return {
        "n": se["n"] + sc["n"], "n_exp": se["n"], "n_cln": sc["n"],
        "covq_exp": se["covq"], "covq_cln": sc["covq"],
        "hit_exp": se["hit"], "hit_cln": sc["hit"],
        "r_sys_exp": se["r_sys"], "r_sys_cln": sc["r_sys"],
        "r_rand_exp": se["r_rand"], "r_rand_cln": sc["r_rand"],
        "did": did, "d_r": d_r, "d_rand": d_rand,
        "ci_exp": ci_e, "ci_cln": ci_c, "z": z,
        "mem": (se["mem"], sc["mem"]),
    }


def main() -> int:
    rows = []
    # arm A reference (published panel dumps)
    for s in PANEL:
        p = REF / f"dump_webqsp_test_listwise_s{s}.json"
        if not p.exists():
            continue
        m = compute_dump(p)
        rows.append({"arm": "A_leaked_panel", "seed": s, "source": p.name, **m})
    # arms B/C
    for arm, s in ARMS:
        p = RESULTS / f"bullet3_{arm}_s{s}_dump.jsonl"
        if not p.exists():
            print(f"MISSING {p.name}")
            continue
        m = compute_dump(p)
        rows.append({"arm": arm, "seed": s, "source": p.name, **m})

    cols = ["arm", "seed", "source", "n", "n_exp", "n_cln", "covq_exp", "covq_cln",
            "hit_exp", "hit_cln", "r_sys_exp", "r_sys_cln", "r_rand_exp", "r_rand_cln",
            "d_r", "d_rand", "did", "ci_exp", "ci_cln", "z", "mem"]
    with open(RESULTS / "bullet3_did.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {}
            for c in cols:
                v = r.get(c)
                if isinstance(v, (list, tuple)):
                    v = json.dumps(v)
                out[c] = v
            w.writerow(out)

    # per-arm aggregation + prereg band verdict
    import statistics
    summary = {"per_dump": rows, "arms": {}}
    for arm in sorted({r["arm"] for r in rows}):
        ds = [r["did"] for r in rows if r["arm"] == arm]
        if not ds:
            continue
        summary["arms"][arm] = {
            "n_seeds": len(ds), "did_mean": statistics.mean(ds),
            "did_std": (statistics.stdev(ds) if len(ds) > 1 else 0.0),
            "did_per_seed": ds,
        }
    b = summary["arms"].get("decontam", {}).get("did_mean")
    c = summary["arms"].get("randomdrop", {}).get("did_mean")
    a = summary["arms"].get("A_leaked_panel", {}).get("did_mean")
    verdict = None
    if b is not None:
        if b <= 0.03:
            verdict = "DID_B<=3pt: popularity confound excluded; DID_adj upgrades to quasi-causal"
        elif b >= 0.10:
            verdict = "DID_B>=10pt: popularity/difficulty confound dominates; narrative steps down"
        else:
            verdict = "DID_B in 3-10pt: dual-write (DID_adj + confound decomposition)"
        if c is not None:
            verdict += f" | DID_C={c:.4f} (size control; compare against DID_B)"
        if a is not None and b is not None:
            verdict += f" | DID_adj=A-B={a - b:.4f}"
    summary["verdict"] = verdict
    (RESULTS / "bullet3_did_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for arm, s in summary["arms"].items():
        print(f"{arm}: DID mean={s['did_mean']:.4f} std={s['did_std']:.4f} per-seed={[round(d,4) for d in s['did_per_seed']]}")
    print("verdict:", verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
