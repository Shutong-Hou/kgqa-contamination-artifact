#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLEAR reference implementation (self-contained: reads per-question e4 dumps).

Usage: python clear_protocol.py
Expected layout: <repo>/results/e4_dump/e4_{webqsp,cwq,metaqa}_records.jsonl
Outputs: <repo>/results/CLEAR_CARDS.md and <repo>/results/clear_cards.json

Card fields per system: raw Hits@1, coverage c, clean coverage c_clean, clean
coverage-conditional precision r*, bootstrap 95% CI and rank CI, clean Hits@1*,
exposure gap delta, Mem diagnostic, n_clean_cov, minimum resolvable gap (power hint).
"""
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOTS = [HERE.parent, HERE.parent.parent]
ROOT = None
for cand in ROOTS:
    if (cand / "results" / "e4_dump" / "e4_webqsp_records.jsonl").exists():
        ROOT = cand
        break
if ROOT is None:
    raise SystemExit("Cannot locate results/e4_dump; run from the artifact/repo tree.")
E4 = ROOT / "results" / "e4_dump"
OUT = ROOT / "results"
B = 1000


def load(ds):
    return [json.loads(l) for l in open(E4 / f"e4_{ds}_records.jsonl", encoding="utf-8")
            if l.strip()]


def card(ds, title):
    rows = load(ds)
    systems = [k for k in rows[0] if k not in ("id", "clean")]
    m = len(rows)
    H = np.zeros((m, len(systems)))
    C = np.zeros((m, len(systems)))
    M = np.zeros((m, len(systems)))
    clean = np.zeros(m, dtype=bool)
    for i, r in enumerate(rows):
        clean[i] = bool(r["clean"])
        for j, s in enumerate(systems):
            H[i, j] = r[s]["hit"]
            C[i, j] = r[s]["cov"]
            M[i, j] = r[s]["mem"]
    hit = H.mean(axis=0)
    cov = C.mean(axis=0)
    mem = M.mean(axis=0)
    cw = clean[:, None] & (C > 0)
    n_clean = int(clean.sum())
    den = cw.sum(axis=0)
    r_clean = np.where(den > 0, (H * cw).sum(axis=0) / np.maximum(den, 1), 0.0)
    c_clean = cw.sum(axis=0) / max(n_clean, 1)
    hits_clean = H[clean].sum(axis=0) / max(n_clean, 1) if n_clean else np.zeros(len(systems))
    exp_mask = (~clean)[:, None] & (C > 0)
    r_exp = np.where(exp_mask.sum(axis=0) > 0,
                     (H * exp_mask).sum(axis=0) / np.maximum(exp_mask.sum(axis=0), 1), 0.0)
    gap = r_exp - r_clean

    rng = np.random.default_rng(42)
    clean_rows = np.where(clean)[0]
    Hq = H[clean_rows]
    Cq = C[clean_rows]
    rv = {s: [] for s in systems}
    rk = {s: [] for s in systems}
    for _ in range(B):
        bs = rng.integers(0, len(clean_rows), len(clean_rows))
        Hs = Hq[bs]
        Cs = Cq[bs]
        mask = Cs > 0
        vals = np.where(mask.sum(axis=0) > 0,
                        (Hs * mask).sum(axis=0) / np.maximum(mask.sum(axis=0), 1), 0.0)
        order = np.argsort(-vals, kind="stable")
        for j, s in enumerate(systems):
            rv[s].append(float(vals[j]))
        for pos, j in enumerate(order):
            rk[systems[j]].append(pos + 1)

    out_rows = []
    for j, s in enumerate(systems):
        rvs = np.percentile(rv[s], [2.5, 97.5])
        rks = np.percentile(rk[s], [2.5, 97.5])
        p = float(r_clean[j])
        ncc = float(den[j])
        mdg = 1.96 * math.sqrt(2 * max(p * (1 - p), 1e-10) / max(ncc, 1)) if ncc else float("nan")
        out_rows.append({
            "system": s, "hits1": float(hit[j]), "c": float(cov[j]),
            "c_clean": float(c_clean[j]), "r_clean": float(r_clean[j]),
            "r_clean_ci95": [float(rvs[0]), float(rvs[1])],
            "rank_ci95": [int(rks[0]), int(rks[1])],
            "hits1_clean": float(hits_clean[j]), "exposure_gap": float(gap[j]),
            "mem": float(mem[j]), "n_clean_cov": int(den[j]),
            "min_resolvable_gap_pt": round(mdg * 100, 1) if not math.isnan(mdg) else None,
        })
    out_rows.sort(key=lambda z: -z["r_clean"])
    for i, r in enumerate(out_rows):
        r["rank_clean"] = i + 1
    return {"title": title, "n_q": int(m), "n_clean": n_clean,
            "target_axis": "selection (r_clean); end-to-end = c_clean * r_clean",
            "rows": out_rows}


def main():
    out = {}
    lines = ["# CLEAR leaderboard cards (reference implementation output)\n",
             "Protocol: report (c, r) pair; primary score = clean-residue coverage-conditional "
             "precision r* with bootstrap rank interval; exposure gap = channel-1 tax; "
             "order-average over K=3 candidate permutations when LLM candidate selection is used.\n"]
    for ds, title in [("webqsp", "WebQSP (8 systems)"), ("cwq", "CWQ (8 systems)"),
                      ("metaqa", "MetaQA-3hop (8 systems)")]:
        res = card(ds, title)
        out[ds] = res
        lines.append(f"## {title} (n={res['n_q']}, n_clean={res['n_clean']})\n")
        lines.append("| system | raw Hits@1 | c | c_clean | r_clean | 95%CI | rank(CI) | Hits@1* | gap | Mem | n_cc | min gap |")
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        for r in res["rows"]:
            lines.append(f"| {r['system']} | {r['hits1']:.3f} | {r['c']:.3f} | "
                         f"{r['c_clean']:.3f} | {r['r_clean']:.3f} | "
                         f"[{r['r_clean_ci95'][0]:.3f},{r['r_clean_ci95'][1]:.3f}] | "
                         f"{r['rank_clean']} {r['rank_ci95']} | {r['hits1_clean']:.3f} | "
                         f"{r['exposure_gap']:+.3f} | {r['mem']:.3f} | {r['n_clean_cov']} | "
                         f"{r['min_resolvable_gap_pt']}pt |")
        lines.append("")
    (OUT / "CLEAR_CARDS.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "clear_cards.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT / "CLEAR_CARDS.md")


if __name__ == "__main__":
    main()
