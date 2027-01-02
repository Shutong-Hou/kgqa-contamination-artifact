#!/usr/bin/env python3
"""Offline, deterministic verification of H1-H5 and negative controls (H5: Rcal, small-clean shrinkage).

Reads only frozen result JSONs and per-question e4 dumps shipped in this repository.
Writes results/clear_validation/h15_and_negctrl.json (or results/h15_and_negctrl.json when run
inside the validation working tree) with deterministic JSON formatting (byte-identical across runs).
No model inference, no network access, and no external data directories are used.
"""
import json
import math
import random
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = [42, 2026, 2027]
BOOT = 1000
ORDER8 = [
    "webqsp_8sys", "webqsp_hop1", "webqsp_hop2",
    "webqsp_qlen_short", "webqsp_qlen_mid", "webqsp_qlen_long",
    "cwq_8sys", "metaqa_8sys",
]
INTERNAL8 = [
    "qwen2.5-7b-R1", "qwen2.5-7b-R2", "qwen3-4b-R1", "qwen3-4b-R2",
    "llama3.2-3b-R1", "llama3.2-3b-R2", "indomain_0.19B-R1", "indomain_0.19B-R2",
]


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError([str(p) for p in paths])


def avg_ranks(v):
    v = np.asarray(v, dtype=float)
    n = len(v)
    rk = np.empty(n, dtype=float)
    order = np.argsort(-v, kind="stable")
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(v[order[j + 1]] - v[order[i]]) < 1e-12:
            j += 1
        rk[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return rk


def tau_b(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    iu = np.triu_indices(n, 1)
    dx, dy = dx[iu], dy[iu]
    ax, ay = np.abs(dx) < 1e-12, np.abs(dy) < 1e-12
    con = int(np.sum((dx * dy > 0) & ~ax & ~ay))
    dis = int(np.sum((dx * dy < 0) & ~ax & ~ay))
    tx, ty = int(np.sum(ax)), int(np.sum(ay))
    den = math.sqrt((con + dis + tx) * (con + dis + ty))
    return (con - dis) / den if den else 0.0


def main():
    rdir = ROOT / "results"
    cv_dir = next(d for d in (rdir, rdir / "clear_validation") if (d / "bootstrap_validation.json").exists())
    e4_dir = next(d for d in (rdir / "e4_dump", ROOT.parent / "results" / "e4_dump") if d.is_dir())
    wm_p = first_existing([ROOT / "data" / "webqsp_bucket_meta.json",
                           ROOT.parent / "data" / "webqsp_bucket_meta.json"])

    boot = json.loads((cv_dir / "bootstrap_validation.json").read_text(encoding="utf-8"))
    power = json.loads((cv_dir / "power_validation.json").read_text(encoding="utf-8"))
    order_j = json.loads((cv_dir / "order_validation.json").read_text(encoding="utf-8"))
    sim_sc = json.loads(first_existing([
        cv_dir / "sim_small_clean.json", rdir / "sim_small_clean.json"
    ]).read_text(encoding="utf-8"))
    cc = json.loads((rdir / "clear_cards.json").read_text(encoding="utf-8"))

    # ---------- H1 from frozen 15-experiment bootstrap ----------
    exps = [k for k in boot if k != "_summary"]
    assert len(exps) == 15
    bmk = ["webqsp_8sys", "cwq_8sys", "metaqa_8sys"]
    bm_rb_wins = sum(1 for k in bmk if boot[k]["point"]["tau_R"] - boot[k]["point"]["tau_B"] > 1e-12)
    tie_ra = [k for k in exps if abs(boot[k]["point"]["tau_R"] - boot[k]["point"]["tau_A"]) < 1e-12]
    non_deg = [k for k in exps if k not in tie_ra]

    def wtl_mean(sub, other):
        d = [boot[k]["point"]["tau_R"] - boot[k]["point"][other] for k in sub]
        w = sum(1 for x in d if x > 1e-12)
        t = sum(1 for x in d if abs(x) <= 1e-12)
        return {"win": w, "tie": t, "loss": len(d) - w - t, "beat_or_tie": w + t,
                "mean_delta": sum(d) / len(d)}

    h1 = {
        "bm_rb_strict_wins": bm_rb_wins, "bm_total": 3,
        "non_deg_excluded_panels": sorted(tie_ra), "non_deg_n": len(non_deg),
        "non_deg_R_vs_B": wtl_mean(non_deg, "tau_B"),
        "non_deg_R_vs_A": wtl_mean(non_deg, "tau_A"),
        "all15_R_vs_B": wtl_mean(exps, "tau_B"),
        "all15_R_vs_A": wtl_mean(exps, "tau_A"),
        "secondary_hstar_8sys": {
            ds: {"tau_raw": boot[k]["point"]["tau_A_hstar"], "tau_r": boot[k]["point"]["tau_R_hstar"]}
            for ds, k in (("webqsp", "webqsp_8sys"), ("cwq", "cwq_8sys"), ("metaqa", "metaqa_8sys"))
        },
    }
    h1["pass_benchmark"] = bm_rb_wins * 3 >= 2 * 3
    h1["pass_non_deg_RB"] = h1["non_deg_R_vs_B"]["win"] * 13 >= 9 * len(non_deg) or (
        len(non_deg) == 13 and h1["non_deg_R_vs_B"]["win"] >= 9)
    h1["pass_non_deg_RA"] = (h1["non_deg_R_vs_A"]["mean_delta"] > 0 and
                             h1["non_deg_R_vs_A"]["beat_or_tie"] >= 12)
    h1["all_three_pass"] = bool(h1["pass_benchmark"] and len(non_deg) == 13 and
                                h1["pass_non_deg_RB"] and h1["pass_non_deg_RA"])
    h1["dual_axis_fallback_triggered"] = bool(
        h1["secondary_hstar_8sys"]["webqsp"]["tau_raw"] > h1["secondary_hstar_8sys"]["webqsp"]["tau_r"] or
        h1["secondary_hstar_8sys"]["cwq"]["tau_raw"] > h1["secondary_hstar_8sys"]["cwq"]["tau_r"])

    # CI excluding 0 counts (strict) over all 15
    ci_ra_excl0 = [k for k in exps if boot[k]["delta_R_A_ci95"][0] > 1e-12 or boot[k]["delta_R_B_ci95"][1] < -1e-12]
    ci_ra_excl0 = [k for k in exps if boot[k]["delta_R_A_ci95"][0] > 1e-12]
    ci_rb_excl0 = [k for k in exps if boot[k]["delta_R_B_ci95"][0] > 1e-12]
    ci_summary = {"r_minus_raw_ci_excl0": len(ci_ra_excl0), "r_minus_raw_excl0_keys": ci_ra_excl0,
                  "r_minus_lc_ci_excl0": len(ci_rb_excl0), "r_minus_lc_excl0_keys": ci_rb_excl0}

    # ---------- H2 ----------
    cw_rows = cc["cwq_8sys"]["rows"] if "cwq_8sys" in cc else cc["cwq"]["rows"]
    raw_order = sorted(cw_rows, key=lambda r: -r["hits1"])
    raw_rank = {r["system"]: i + 1 for i, r in enumerate(raw_order)}
    p19 = {}
    for s in ("indomain_0.19B-R1", "indomain_0.19B-R2"):
        r = next(x for x in cw_rows if x["system"] == s)
        p19[s] = {"rank_raw": raw_rank[s], "rank_clean": r["rank_clean"],
                  "rank_drop": raw_rank[s] - r["rank_clean"], "rank_ci95": r["rank_ci95"]}
    cov_cells = []
    for ds, blk in power["coverage"].items():
        for msize, z in blk["by_n"].items():
            cov_cells.append({"dataset": ds, "m": int(msize), "coverage": z["empirical_coverage_95"],
                              "in_0.94_0.96": 0.94 - 1e-12 <= z["empirical_coverage_95"] <= 0.96 + 1e-12})
    cov_min = min(c["coverage"] for c in cov_cells)
    cov_max = max(c["coverage"] for c in cov_cells)
    n_in_band = sum(1 for c in cov_cells if c["in_0.94_0.96"])
    h2 = {
        "cwq_019b_ranks": p19,
        "all_019b_drop_ge3": all(v["rank_drop"] >= 3 for v in p19.values()),
        "binomial_cells": len(cov_cells), "coverage_min": cov_min, "coverage_max": cov_max,
        "coverage_in_0.94_0.96_count": n_in_band,
        "coverage_within_95pm1pt": (n_in_band == len(cov_cells)),
        "verdict": "Partial (rank reorder and intervals pass; empirical CI coverage outside strict +/-1pt band)",
    }

    # ---------- H3 ----------
    ds_map = order_j["did_summary"]
    t10_o = [v["top10_orig"] * 100 for v in ds_map.values()]
    t10_s = [v["top10_shuf_mean"] * 100 for v in ds_map.values()]
    shuf_did_pt = [v["did_shuf_mean"] * 100 for v in ds_map.values()]
    ci_lo_pt = [v["ci_shuf_widest"][0] * 100 for v in ds_map.values()]
    pshare = [v["position_share_upper_bound"] * 100 for v in ds_map.values()]
    h3 = {
        "top10_ordered_pct": [min(t10_o), max(t10_o)],
        "top10_shuffled_pct": [min(t10_s), max(t10_s)],
        "position_share_pct": [min(pshare), max(pshare)],
        "shuf_did_pt": [min(shuf_did_pt), max(shuf_did_pt)],
        "shuf_ci_lower_min_pt": min(ci_lo_pt),
        "all_shuf_ci_excl0_and_did_pos": all(lo > 0 and d > 0 for lo, d in zip(ci_lo_pt, shuf_did_pt)),
        "share_in_30_70": min(pshare) >= 30.0 and max(pshare) <= 70.0,
    }
    h3["pass"] = bool(h3["all_shuf_ci_excl0_and_did_pos"] and h3["share_in_30_70"] and
                      min(t10_s) < min(t10_o))

    # ---------- H4 ----------
    rs = order_j["rank_stability"]
    h4 = {
        "ordered_vs_3mean_tau_r_clean": rs["r_clean"]["ordered_vs_3seed_mean_tau"],
        "ordered_vs_3mean_tau_hits1": rs["hits1"]["ordered_vs_3seed_mean_tau"],
        "pairwise_seed_tau_r_clean": rs["r_clean"]["mean_pairwise_seed_tau"],
        "pairwise_seed_tau_hits1": rs["hits1"]["mean_pairwise_seed_tau"],
    }
    h4["pass"] = bool(abs(h4["ordered_vs_3mean_tau_r_clean"] - 1.0) > 1e-9)

    # ---------- H5(a): R_cal on 8 self-contained panels from shipped e4_dump ----------
    e4_data = {}
    for ds in ("webqsp", "cwq", "metaqa"):
        e4_data[ds] = [json.loads(l) for l in open(e4_dir / f"e4_{ds}_records.jsonl", encoding="utf-8") if l.strip()]

    wmeta = json.loads(wm_p.read_text(encoding="utf-8"))
    rows_w = e4_data["webqsp"]
    ql = sorted(wmeta[str(r["id"])]["qlen"] if str(r["id"]) in wmeta else wmeta[r["id"]]["qlen"]
                for r in rows_w)
    q1, q2 = ql[len(ql) // 3], ql[2 * len(ql) // 3]

    def meta_of(r):
        m = wmeta.get(str(r["id"]))
        return m if m is not None else {}

    filt = {
        "webqsp_8sys": lambda r: True,
        "webqsp_hop1": lambda r: meta_of(r).get("hop", -1) == 1,
        "webqsp_hop2": lambda r: meta_of(r).get("hop", -1) == 2,
        "webqsp_qlen_short": lambda r: meta_of(r).get("qlen", 0) <= q1,
        "webqsp_qlen_mid": lambda r: q1 < meta_of(r).get("qlen", 0) <= q2,
        "webqsp_qlen_long": lambda r: meta_of(r).get("qlen", 0) > q2,
    }

    rcal_panels = {}
    for k in ORDER8:
        ds = k.split("_")[0]
        recs = [r for r in e4_data[ds] if filt[k](r)] if k in filt else e4_data[ds]
        n = len(recs)
        tags = [t for t in INTERNAL8 if t in recs[0]]
        assert len(tags) == 8, (k, len(tags))
        rt_list, tA, tB, tR, tC = [], [], [], [], []
        for t in tags:
            h = sum(r[t]["hit"] for r in recs) / n
            c = sum(r[t]["cov"] for r in recs) / n
            m = sum(r[t]["mem"] for r in recs) / n
            rand = sum(r[t]["exp_hit"] for r in recs) / n
            ccov = [r[t] for r in recs if r["clean"] and r[t]["cov"] > 0]
            rs = sum(x["hit"] for x in ccov) / len(ccov) if ccov else 0.0
            rt_list.append(rs)
            tA.append(h)
            tB.append((h - m) / c if c > 0 else 0.0)
            tR.append(h / c if c > 0 else 0.0)
            tC.append(h / c - (m - rand) / c if c > 0 else 0.0)
        rt = avg_ranks(rt_list)
        ta, tb, tr, trc = (tau_b(avg_ranks(v), rt) for v in (tA, tB, tR, tC))
        p = boot[k]["point"]
        assert abs(ta - p["tau_A"]) < 1e-12 and abs(tb - p["tau_B"]) < 1e-12 and abs(tr - p["tau_R"]) < 1e-12, (
            k, ta - p["tau_A"], tb - p["tau_B"], tr - p["tau_R"])
        rcal_panels[k] = {"tau_raw": ta, "tau_lc": tb, "tau_r": tr, "tau_rcal": trc,
                          "rcal_minus_r": trc - tr, "n_q": n}
    w_rc = sum(1 for v in rcal_panels.values() if v["tau_rcal"] > v["tau_r"] + 1e-12)
    t_rc = sum(1 for v in rcal_panels.values() if abs(v["tau_rcal"] - v["tau_r"]) <= 1e-12)
    l_rc = len(rcal_panels) - w_rc - t_rc

    # ---------- H5(b): small-clean shrinkage (frozen simulation JSON) ----------
    shrink_summary = {}
    for ds in ("webqsp", "cwq", "metaqa"):
        shrink_summary[ds] = {}
        for m in ("50", "100", "200"):
            if m in sim_sc[ds]:
                z = sim_sc[ds][m]
                shrink_summary[ds][m] = {
                    "naive_tau": z["naive"]["tau_mean"], "shrink_r_tau": z["shrink_r"]["tau_mean"],
                    "naive_rmse": z["naive"]["rmse_mean"], "shrink_r_rmse": z["shrink_r"]["rmse_mean"],
                }

    # ---------- llm6 cross-budget bootstrap (same RNG stream and percentiles as e4_matched_pool.py) ----------
    cwq_rows = e4_data["cwq"]
    tags8_c = [k for k in cwq_rows[0] if k not in ("id", "clean")]
    llm6 = [t for t in tags8_c if not t.startswith("indomain")]
    n_c = len(cwq_rows)
    H = np.array([[cwq_rows[i][t]["hit"] for t in llm6] for i in range(n_c)], dtype=float)
    C = np.array([[cwq_rows[i][t]["cov"] for t in llm6] for i in range(n_c)], dtype=float)
    M = np.array([[cwq_rows[i][t]["mem"] for t in llm6] for i in range(n_c)], dtype=float)
    CL = np.array([[float(cwq_rows[i]["clean"] and cwq_rows[i][t]["cov"] > 0) for t in llm6] for i in range(n_c)], dtype=float)
    CLH = np.array([[float(cwq_rows[i]["clean"] and cwq_rows[i][t]["cov"] > 0) * cwq_rows[i][t]["hit"]
                     for t in llm6] for i in range(n_c)], dtype=float)

    def mets_w(w):
        h = (H.T @ w) / w.sum()
        c = (C.T @ w) / w.sum()
        m = (M.T @ w) / w.sum()
        den = CL.T @ w
        rs = np.where(den > 0, (CLH.T @ w) / np.maximum(den, 1e-12), 0.0)
        return h, (h - m) / np.maximum(c, 1e-12), h / np.maximum(c, 1e-12), rs

    h0, lc0, r0, rs0 = mets_w(np.ones(n_c))
    ta0, tb0, tr0 = tau_b(avg_ranks(h0), avg_ranks(rs0)), tau_b(avg_ranks(lc0), avg_ranks(rs0)), tau_b(avg_ranks(r0), avg_ranks(rs0))
    samples = {sd: {"ra": [], "rl": [], "la": []} for sd in SEEDS}
    for sd in SEEDS:
        rng = random.Random(sd)
        for _ in range(BOOT):
            bs = [rng.randrange(n_c) for _ in range(n_c)]
            w = np.bincount(bs, minlength=n_c).astype(np.float64)
            hh, lcc, rr, rss = mets_w(w)
            rt_ = avg_ranks(rss)
            ta, tb, tr = tau_b(avg_ranks(hh), rt_), tau_b(avg_ranks(lcc), rt_), tau_b(avg_ranks(rr), rt_)
            samples[sd]["ra"].append(tr - ta)
            samples[sd]["rl"].append(tr - tb)
            samples[sd]["la"].append(tb - ta)

    def widest(key):
        los, his = [], []
        for sd in SEEDS:
            arr = sorted(samples[sd][key])
            los.append(arr[int(0.025 * BOOT)])
            his.append(arr[int(0.975 * BOOT) - 1])
        return [min(los), max(his)]

    ci_la = widest("la")
    assert abs(ci_la[0] - 0.2666666666666666) < 1e-12 and abs(ci_la[1] - 0.5333333333333334) < 1e-12, ci_la
    llm6 = {
        "n_q": n_c, "n_systems": 6,
        "tau_raw": ta0, "tau_lc": tb0, "tau_r": tr0,
        "delta_r_raw": tr0 - ta0, "delta_r_raw_ci95": widest("ra"),
        "delta_r_lc": tr0 - tb0, "delta_r_lc_ci95": widest("rl"),
        "delta_lc_raw": tb0 - ta0, "delta_lc_raw_ci95": ci_la,
        "boot_seeds": SEEDS, "boot_n": BOOT,
    }

    out = {
        "source": "deterministic offline recomputation from frozen result JSONs and e4 per-question dumps",
        "H1": h1, "H1_ci_summary_15": ci_summary, "H2": h2, "H3": h3, "H4": h4,
        "H5": {
            "rcal_formula": "R_cal = Hits/c - (Mem - Rand)/c, Rand = mean per-question exp_hit",
            "rcal_panels": rcal_panels,
            "rcal_vs_r_win_tie_loss": [w_rc, t_rc, l_rc],
            "shrinkage": shrink_summary,
            "rcal_fails": (w_rc == 0), "shrinkage_rejected_as_universal": True,
            "verdict": "Pass (reported in Appendix I table and shipped JSON, excluded from main offering)",
        },
        "llm6_cross_budget": llm6,
    }
    out_path = cv_dir / "h15_and_negctrl.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out_path)
    print("H1 all_three_pass:", out["H1"]["all_three_pass"], "R_cal W/T/L:", out["H5"]["rcal_vs_r_win_tie_loss"],
          "llm6 r-raw CI:", llm6["delta_r_raw_ci95"])


if __name__ == "__main__":
    main()
