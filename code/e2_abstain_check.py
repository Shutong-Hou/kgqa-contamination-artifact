#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Cheap pre-writing check (主控 2026-12-05 directive): abstention symmetry across the
exposed/clean axis, per LLM run.

If abstention rates are symmetric, the LLM-DID gap is clean of abstention artifacts; if the
clean side abstains more, part of the raw gap is abstention-manufactured and must be
co-reported (defends against "llama's +3.9pt is an abstention artifact").

Per question record (e2_infer.py): parse_ok = False means abstain (counted as miss).
abstain(q) = 1 - parse_ok. Two-proportion z on abstain(EXP) vs abstain(CLN).

Output: work/results/e2_abstain_symmetry.csv (+ console table).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "work" / "results"
DUMPS = RESULTS / "e2_dump"


def two_prop_z(p1, n1, p2, n2):
    pp = (p1 * n1 + p2 * n2) / max(n1 + n2, 1)
    se = math.sqrt(pp * (1 - pp) * (1 / max(n1, 1) + 1 / max(n2, 1)))
    return (p1 - p2) / se if se > 0 else 0.0


def main() -> int:
    rows = []
    for p in sorted(DUMPS.glob("*.jsonl")):
        qs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if not qs:
            print(f"{p.name}: EMPTY")
            continue
        exp = [q for q in qs if q["exposed"]]
        cln = [q for q in qs if not q["exposed"]]
        a_e = 1 - sum(q["parse_ok"] for q in exp) / max(len(exp), 1)
        a_c = 1 - sum(q["parse_ok"] for q in cln) / max(len(cln), 1)
        z = two_prop_z(a_e, len(exp), a_c, len(cln))
        # Decompose the raw hit gap (abstain counted as miss) into two additive pieces:
        #   hit_e - hit_c = (1-a_e)*(r_e - r_c)  +  (a_c - a_e)*r_c
        #                   \ selection quality  /  \ abstention asymmetry /
        # where r = hit / (1 - abstain) is the conditional hit rate among ANSWERED questions.
        # DID_selection = selection piece - random-floor gap  (abstention artifact removed)
        # DID_abstain   = abstention piece                    (what "llama +x is abstain diff" claims)
        hit_e = sum(q["hit"] for q in exp) / max(len(exp), 1)
        hit_c = sum(q["hit"] for q in cln) / max(len(cln), 1)
        rand_e = sum(q["exp_hit"] for q in exp) / max(len(exp), 1)
        rand_c = sum(q["exp_hit"] for q in cln) / max(len(cln), 1)
        did = (hit_e - hit_c) - (rand_e - rand_c)
        r_e = hit_e / (1 - a_e) if (1 - a_e) > 0 else 0.0
        r_c = hit_c / (1 - a_c) if (1 - a_c) > 0 else 0.0
        sel_piece = (1 - a_e) * (r_e - r_c)
        abs_piece = (a_c - a_e) * r_c
        assert abs(sel_piece + abs_piece - (hit_e - hit_c)) < 1e-9, "decomposition not additive"
        did_sel = sel_piece - (rand_e - rand_c)
        did_abs = abs_piece
        rows.append({"tag": p.stem, "n_exp": len(exp), "n_cln": len(cln),
                     "abstain_exp": round(a_e, 4), "abstain_cln": round(a_c, 4),
                     "diff_exp_minus_cln": round(a_e - a_c, 4), "z": round(z, 2),
                     "did_raw": round(did, 4), "did_selection_only": round(did_sel, 4),
                     "did_abstention_piece_pt": round(did_abs * 100, 2),
                     "abstention_share_pct": round(100 * did_abs / did, 1) if abs(did) > 1e-9 else ""})
    cols = ["tag", "n_exp", "n_cln", "abstain_exp", "abstain_cln", "diff_exp_minus_cln",
            "z", "did_raw", "did_selection_only", "did_abstention_piece_pt", "abstention_share_pct"]
    with open(RESULTS / "e2_abstain_symmetry.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        sym = "SYMMETRIC" if abs(r["diff_exp_minus_cln"]) < 0.01 else (
            "clean-side abstains MORE" if r["diff_exp_minus_cln"] < 0 else "exposed-side abstains MORE")
        print(f"{r['tag']}: abstain_exp={r['abstain_exp']:.3f} abstain_cln={r['abstain_cln']:.3f} "
              f"diff={r['diff_exp_minus_cln']:+.3f} (z={r['z']:+.2f}) {sym} | "
              f"DID_raw={r['did_raw']:+.4f} -> selection-only={r['did_selection_only']:+.4f} "
              f"(abstention piece {r['did_abstention_piece_pt']:+.2f}pt, "
              f"share={r['abstention_share_pct']}%)")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
