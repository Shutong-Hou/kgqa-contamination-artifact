#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""DID computation for the Qwen2.5-0.5B three-arm family (WebQSP, three seeds 42/1234/2027).

Reuses compute_dump() from bullet3_did.py (same exposed/clean split, random-floor
calibration and bootstrap CIs as the RWKV7 0.19B and GPT-2 arms).

Inputs (per seed s in 42/1234/2027, prefix in panel/decontam/randomdrop/decontamv/randomdropv):
  results/bullet3_qwen_{prefix}_s{s}_dump.json

Outputs:
  results/bullet3_qwen_did.csv          15 rows (5 arms x 3 seeds), per-seed DID and Hits@1
  results/bullet3_qwen_did_summary.json mean+-std over the 3 seeds, per-seed values, delta_BC
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from bullet3_did import compute_dump  # noqa: E402

RESULTS = PROJECT / "results"
SEEDS = [42, 1234, 2027]
ARM_PREFIXES = [
    ("A_leaked_panel", "panel"),
    ("B_decontam", "decontam"),
    ("C_randomdrop", "randomdrop"),
    ("B2_decontamv", "decontamv"),
    ("C2_randomdropv", "randomdropv"),
]


def main() -> int:
    rows = []
    for arm, prefix in ARM_PREFIXES:
        for s in SEEDS:
            path = RESULTS / f"bullet3_qwen_{prefix}_s{s}_dump.json"
            if not path.exists():
                print("MISSING", path)
                continue
            m = compute_dump(path)
            hits1 = (m["hit_exp"] * m["n_exp"] + m["hit_cln"] * m["n_cln"]) / m["n"]
            rows.append({"arm": arm, "seed": s, "tag": f"{prefix}_s{s}",
                         "source": path.name, "hits1": hits1, "did_pt": m["did"] * 100, **m})
            print(f"{arm:16s} s{s:<4d} DID={m['did']*100:+.2f}pt  hits1={hits1:.4f}  "
                  f"hit_exp={m['hit_exp']:.4f} hit_cln={m['hit_cln']:.4f}")
    cols = ["arm", "seed", "tag", "source", "hits1", "did_pt", "n", "n_exp", "n_cln",
            "covq_exp", "covq_cln", "hit_exp", "hit_cln", "r_sys_exp", "r_sys_cln",
            "r_rand_exp", "r_rand_cln", "d_r", "d_rand", "did", "ci_exp", "ci_cln", "z", "mem"]
    with open(RESULTS / "bullet3_qwen_did.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for c in cols:
                v = r.get(c)
                if isinstance(v, (list, tuple)):
                    v = json.dumps(v)
                out[c] = v
            w.writerow(out)

    summary = {"seeds": SEEDS, "per_dump": rows, "arms": {}}
    for arm, _ in ARM_PREFIXES:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        dids = [r["did"] * 100 for r in sub]
        h1s = [r["hits1"] for r in sub]
        summary["arms"][arm] = {
            "n_seeds": len(sub),
            "did": statistics.mean(dids) / 100,
            "did_pt": statistics.mean(dids),
            "did_std_pt": statistics.stdev(dids) if len(dids) > 1 else 0.0,
            "did_per_seed_pt": dids,
            "hits1_mean": statistics.mean(h1s),
            "hits1_std": statistics.stdev(h1s) if len(h1s) > 1 else 0.0,
            "hits1_per_seed": h1s,
        }
    arms = summary["arms"]
    if "A_leaked_panel" in arms and "B_decontam" in arms:
        a = arms["A_leaked_panel"]["did_pt"]
        b = arms["B_decontam"]["did_pt"]
        summary["delta_bc"] = (a - b) / 100
        summary["delta_bc_pt"] = a - b
        summary["delta_bc_per_seed_pt"] = [
            x - y for x, y in zip(arms["A_leaked_panel"]["did_per_seed_pt"],
                                  arms["B_decontam"]["did_per_seed_pt"])]
        summary["delta_ac_pt"] = a - arms["C_randomdrop"]["did_pt"]
        summary["delta_b2c2_pt"] = (arms["B2_decontamv"]["did_pt"]
                                    - arms["C2_randomdropv"]["did_pt"])
    (RESULTS / "bullet3_qwen_did_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\nThree-seed summary:")
    for arm, v in arms.items():
        print(f"{arm:16s} DID {v['did_pt']:+.2f}+-{v['did_std_pt']:.2f}pt "
              f"seeds={[round(x,2) for x in v['did_per_seed_pt']]}  "
              f"hits1 {v['hits1_mean']:.4f}+-{v['hits1_std']:.4f}")
    if "delta_bc_pt" in summary:
        print(f"Delta_BC = {summary['delta_bc_pt']:+.2f}pt "
              f"(per-seed {[round(x,2) for x in summary['delta_bc_per_seed_pt']]})")
    return 0 if all(v["n_seeds"] == len(SEEDS) for v in arms.values()) and len(arms) == 5 else 1


if __name__ == "__main__":
    sys.exit(main())
