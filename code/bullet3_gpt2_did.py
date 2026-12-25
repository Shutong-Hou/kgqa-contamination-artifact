#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""DID computation for the GPT-2 three-arm family (WebQSP, seed 42).

Reuses compute_dump() from bullet3_did.py (same exposed/clean split, random-floor
calibration and bootstrap CIs as the RWKV7 0.19B arms).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from bullet3_did import compute_dump  # noqa: E402

RESULTS = PROJECT / "results"
DUMPS = [
    ("A_leaked_panel", "panel_s42", RESULTS / "bullet3_gpt2_panel_s42_dump.json"),
    ("B_decontam", "decontam_s42", RESULTS / "bullet3_gpt2_decontam_s42_dump.json"),
    ("C_randomdrop", "randomdrop_s42", RESULTS / "bullet3_gpt2_randomdrop_s42_dump.json"),
    ("B2_decontamv", "decontamv_s42", RESULTS / "bullet3_gpt2_decontamv_s42_dump.json"),
    ("C2_randomdropv", "randomdropv_s42", RESULTS / "bullet3_gpt2_randomdropv_s42_dump.json"),
]


def main() -> int:
    rows = []
    for arm, tag, path in DUMPS:
        if not path.exists():
            print("MISSING", path)
            continue
        m = compute_dump(path)
        rows.append({"arm": arm, "tag": tag, "source": path.name, **m})
        print(f"{arm:16s} DID={m['did']*100:+.2f}pt  hit_exp={m['hit_exp']:.4f} "
              f"hit_cln={m['hit_cln']:.4f} n={m['n']} (exp {m['n_exp']}/cln {m['n_cln']})")
    cols = ["arm", "tag", "source", "n", "n_exp", "n_cln", "covq_exp", "covq_cln",
            "hit_exp", "hit_cln", "r_sys_exp", "r_sys_cln", "r_rand_exp", "r_rand_cln",
            "d_r", "d_rand", "did", "ci_exp", "ci_cln", "z", "mem"]
    with open(RESULTS / "bullet3_gpt2_did.csv", "w", encoding="utf-8", newline="") as f:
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
    by = {r["arm"]: r for r in rows}
    summary = {"per_dump": rows, "arms": {}}
    for arm, r in by.items():
        summary["arms"][arm] = {"did": r["did"], "did_pt": r["did"] * 100,
                                "n_seeds": 1}
    if "A_leaked_panel" in by and "B_decontam" in by:
        summary["delta_bc"] = by["A_leaked_panel"]["did"] - by["B_decontam"]["did"]
        summary["delta_bc_pt"] = summary["delta_bc"] * 100
    (RESULTS / "bullet3_gpt2_did_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if "delta_bc" in summary:
        print(f"Delta_BC = A - B = {summary['delta_bc_pt']:+.2f}pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
