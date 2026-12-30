#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E4 selection-criteria experiment (prereg: work/plan/e4_prereg.md, frozen 2026-12-05).

Question: does the LC-Score ranking (B) recover the clean-split ground-truth ranking (r*)
better than the raw Hits@1 ranking (A) that the leaderboard sees?

8 systems x {webqsp, cwq} (MetaQA exited E4 per 12-05 pivot; clean residual 52/2000 too small):
  3 zero-training LLMs (qwen2.5-7b / qwen3-4b / llama3.2-3b) x {R1, R2}
  in-domain 0.19B x {R1 native, R2 top-50}
LLMs share C(q) per variant (hash-verified in e2_infer); 0.19B uses its native pool.

Metrics (standard test, abstain=miss for LLMs):
  Hits@1, c (covered rate), Mem-score (freq-lookup top1 hit; pool property),
  LC-Score = (Hits@1 - Mem)/c.
Truth: r* = covered-conditional hit precision on the CLEAN split (gold ∩ E_train = ∅),
  computed per system with its own pool. Hits@1* (clean) secondary.
Rankings: A = by Hits@1 (standard), B = by LC-Score (standard), truth = by r*.
Stats: Kendall tau-b (8 items), per dataset + pooled; paired bootstrap over questions,
  1000 resamples x seeds {42, 2026, 2027}; top-1 selection accuracy.
Null controls (frozen): NC1 same-pool LLM triples (LC order must equal Hits order);
  NC2 same-model R1/R2 pairs (tau_B > tau_A predicted; tau degenerate on 2 items -> also
  reported via top-1 correctness); T1 = the 8-system mixed ranking (main).

Also computes the MetaQA FULL-test clean residual (paper hook sentence; E2-pivoted item)
and the prereg section-6 in-domain leakage condition (standard -> clean drops).

Outputs: work/results/e4_system_scores.csv, e4_bootstrap.json, e4_judgement.json,
         e4_dump/e4_{dataset}_records.jsonl, e4_metaqa_residual.json
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from indomain_leakage import load_records, question_records  # noqa: E402

RESULTS = PROJECT / "results"
DUMPS = RESULTS / "e2_dump"
REF = Path(os.environ.get("REFDATA", "REFDATA"))
BUNDLE = Path(os.environ.get("REFBUNDLE", "REFBUNDLE"))

LLMS = ["qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
# kind: llm | indomain ; k=None -> as stored
# llm_suffix: "" for E2 prereg dumps; "_full" for the E4-reinstated MetaQA full-test run
# metaqa = §5 high-leakage endpoint only (prereg pivot: NOT part of the 2-dataset J1/J2 verdict)
DATASETS = {
    "webqsp": {
        "R1": {"llm_pool": 100, "llm_suffix": "",
               "ind_dump": REF / "dump_webqsp_test_listwise_s42.json", "ind_k": 100},
        "R2": {"llm_pool": 50, "llm_suffix": "",
               "ind_dump": REF / "dump_webqsp_test_listwise_s42.json", "ind_k": 50},
    },
    "cwq": {
        "R1": {"llm_pool": 200, "llm_suffix": "",
               "ind_dump": REF / "dump_cwq_test_rwkv_ft200.json", "ind_k": None},
        "R2": {"llm_pool": 50, "llm_suffix": "",
               "ind_dump": REF / "dump_cwq_test_rwkv_ft200.json", "ind_k": 50},
    },
    "metaqa": {
        "R1": {"llm_pool": 100, "llm_suffix": "_full",
               "ind_dump": RESULTS / "e4_metaqa_full" / "dump_metaqa_p110_plain_full_s42.jsonl",
               "ind_k": 100},
        "R2": {"llm_pool": 50, "llm_suffix": "_full",
               "ind_dump": RESULTS / "e4_metaqa_full" / "dump_metaqa_p110_plain_full_s42.jsonl",
               "ind_k": 50},
    },
}
VERDICT_DATASETS = ("webqsp", "cwq")   # J1/J2 stay on the prereg 2-dataset scope
ALL_DATASETS = ("webqsp", "cwq", "metaqa")
SEEDS = [42, 2026, 2027]
BOOT_N = 1000


def load_freq(ds):
    p = json.load(open(PROJECT / "data" / f"freq_train_{ds}.json", encoding="utf-8"))
    return p["freq_train"], set(p["freq_train"])


def trunc_pool_dump(dump_path: Path, k) -> Path:
    """Re-emit a panel dump with pred truncated to top-k (None = as stored)."""
    out = RESULTS / "e4_dump" / f"_tmp_{dump_path.stem}_k{k}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for rec in load_records(dump_path):
            pool = [p[0] if isinstance(p, (list, tuple)) else p for p in rec["pred"]]
            if k is not None:
                pool = pool[:k]
            f.write(json.dumps({"id": rec["id"], "question": rec.get("question", ""),
                                "gold": rec["gold"], "pool": pool}, ensure_ascii=False) + "\n")
    return out


def system_records(ds: str, model: str, kind: str, variant: str):
    cfg = DATASETS[ds][variant]
    if kind == "llm":
        p = DUMPS / f"{model}_{ds}{cfg.get('llm_suffix', '')}_pool{cfg['llm_pool']}.jsonl"
        qs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for q in qs:  # normalize fields
            q["pool_entities"] = None
    else:
        tmp = trunc_pool_dump(cfg["ind_dump"], cfg["ind_k"])
        freq, e_train = load_freq(ds)
        qs = question_records(tmp, "pool", freq, e_train, None)
        tmp.unlink()
    qs.sort(key=lambda q: str(q["id"]))
    return qs


def kendall_tau_b(x, y):
    n = len(x)
    con = dis = 0
    ties_x = ties_y = 0
    for i, j in itertools.combinations(range(n), 2):
        a = (x[i] > x[j]) - (x[i] < x[j])
        b = (y[i] > y[j]) - (y[i] < y[j])
        if a * b > 0:
            con += 1
        elif a * b < 0:
            dis += 1
        if a == 0:
            ties_x += 1
        if b == 0:
            ties_y += 1
    denom = ((con + dis + ties_x) * (con + dis + ties_y)) ** 0.5
    return (con - dis) / denom if denom else 0.0


def rank_by(values, order_keys):
    """Stable ranking: descending by value, ties broken by order_keys index."""
    idx = sorted(range(len(values)), key=lambda i: (-values[i], i))
    rk = [0] * len(values)
    for pos, i in enumerate(idx):
        rk[i] = pos
    return rk, idx


def ranks_from_idx(idx, n):
    """Permutation (systems in rank order) -> rank vector (rank of each system).

    Kendall tau must be computed on rank vectors (one entry PER SYSTEM), never on the
    permutation itself: element-wise comparison of two permutations measures position-
    sequence correlation, not ranking agreement (e.g. P=[1,0,2] vs identity is tau=+1/3
    by item pairs, but -1 element-wise).
    """
    rk = [0] * n
    for pos, i in enumerate(idx):
        rk[i] = pos
    return rk


def dataset_arrays(ds):
    """Per-question aligned arrays for the 8 systems of one dataset."""
    freq, e_train = load_freq(ds)
    systems = []
    for m in LLMS:
        for v in ("R1", "R2"):
            systems.append((f"{m}-{v}", "llm", v))
    for v in ("R1", "R2"):
        systems.append((f"indomain_0.19B-{v}", "indomain", v))

    arrs, meta = {}, {}
    base_ids = None
    for tag, kind, v in systems:
        model = tag.rsplit("-", 1)[0]
        qs = system_records(ds, model, kind, v)
        ids = [str(q["id"]) for q in qs]
        if base_ids is None:
            base_ids = ids
        assert ids == base_ids, f"{ds}/{tag}: id misalignment ({len(ids)} vs {len(base_ids)})"
        for q in qs:
            if "gold" in q:  # llm records carry gold; question_records output derives
                assert q["exposed"] == bool(set(q["gold"]) & e_train)  # exposed from dump gold
        arrs[tag] = {
            "hit": [1.0 if q["hit"] else 0.0 for q in qs],
            "cov": [1.0 if q["covered"] else 0.0 for q in qs],
            "mem": [1.0 if q["mem_hit"] else 0.0 for q in qs],
            "exph": [float(q["exp_hit"]) for q in qs],
            "clean": [0 if q["exposed"] else 1 for q in qs],
        }
        meta[tag] = {"kind": kind, "variant": v, "n": len(qs)}
    return base_ids, arrs, meta, e_train


def metrics_from_arrays(a, sel):
    n = max(len(sel), 1)
    hit = sum(a["hit"][i] for i in sel) / n
    cov = sum(a["cov"][i] for i in sel) / n
    mem = sum(a["mem"][i] for i in sel) / n
    lc = (hit - mem) / cov if cov > 0 else 0.0
    clean = [i for i in sel if a["clean"][i]]
    nc = max(len(clean), 1)
    cov_clean = [i for i in clean if a["cov"][i] > 0]
    r_star = (sum(a["hit"][i] for i in cov_clean) / len(cov_clean)) if cov_clean else 0.0
    hit_star = sum(a["hit"][i] for i in clean) / nc
    return {"hits1": hit, "c": cov, "mem": mem, "lc": lc,
            "r_star": r_star, "hits1_star": hit_star,
            "n_clean": len(clean), "n_clean_cov": len(cov_clean)}


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "e4_dump").mkdir(exist_ok=True)
    judgement = {"prereg": "work/plan/e4_prereg.md (frozen 2026-12-05)",
                 "datasets": {}, "pooled": {}, "null_controls": {}, "notes": []}

    all_tags, all_metrics = [], {}
    boot_stats = {sd: [] for sd in SEEDS}
    per_ds_tau = {sd: {} for sd in SEEDS}

    for ds in ALL_DATASETS:
        ids, arrs, meta, e_train = dataset_arrays(ds)
        tags = list(arrs)
        all_tags = tags
        n = len(ids)
        # per-question dump
        with open(RESULTS / "e4_dump" / f"e4_{ds}_records.jsonl", "w", encoding="utf-8") as f:
            for k, qid in enumerate(ids):
                row = {"id": qid, "clean": bool(arrs[tags[0]]["clean"][k])}
                for t in tags:
                    row[t] = {"hit": arrs[t]["hit"][k], "cov": arrs[t]["cov"][k],
                              "mem": arrs[t]["mem"][k], "exp_hit": arrs[t]["exph"][k]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        mets = {t: metrics_from_arrays(arrs[t], range(n)) for t in tags}
        all_metrics[ds] = mets
        for t in tags:
            all_metrics[ds][t]["n"] = n

        # main rankings (standard test)
        _, idx_a = rank_by([mets[t]["hits1"] for t in tags], range(len(tags)))
        _, idx_b = rank_by([mets[t]["lc"] for t in tags], range(len(tags)))
        truth_vals = [mets[t]["r_star"] for t in tags]
        _, idx_t = rank_by(truth_vals, range(len(tags)))
        rk_a = ranks_from_idx(idx_a, len(tags))
        rk_b = ranks_from_idx(idx_b, len(tags))
        rk_t = ranks_from_idx(idx_t, len(tags))
        tau_a = kendall_tau_b(rk_a, rk_t)
        tau_b = kendall_tau_b(rk_b, rk_t)
        top1_a = mets[tags[idx_a[0]]]["r_star"]
        top1_b = mets[tags[idx_b[0]]]["r_star"]
        best_r = max(truth_vals)
        judgement["datasets"][ds] = {
            "tau_a": tau_a, "tau_b": tau_b, "delta_tau": tau_b - tau_a,
            "A_pick": tags[idx_a[0]], "B_pick": tags[idx_b[0]], "true_best": tags[idx_t[0]],
            "top1_acc_A": 1.0 if abs(top1_a - best_r) < 1e-12 else 0.0,
            "top1_acc_B": 1.0 if abs(top1_b - best_r) < 1e-12 else 0.0,
            "rank_A": [tags[i] for i in idx_a], "rank_B": [tags[i] for i in idx_b],
            "rank_truth_rstar": [tags[i] for i in idx_t],
        }
        try:  # independent cross-check of the tau implementation
            from scipy.stats import kendalltau
            sa, sb = kendalltau(rk_a, rk_t).statistic, kendalltau(rk_b, rk_t).statistic
            judgement["datasets"][ds]["scipy_check"] = {
                "tau_a_scipy": round(float(sa), 8), "tau_b_scipy": round(float(sb), 8),
                "match": abs(sa - tau_a) < 1e-8 and abs(sb - tau_b) < 1e-8}
        except ImportError:
            pass

        # NC1: same-pool LLM triples -> LC order must equal Hits order (proposition 5)
        nc1 = {}
        for v in ("R1", "R2"):
            sub = [f"{m}-{v}" for m in LLMS]
            ia, _ = rank_by([mets[t]["hits1"] for t in sub], range(3))
            ib, _ = rank_by([mets[t]["lc"] for t in sub], range(3))
            nc1[v] = {"order_equal": ia == ib,
                      "tau_hits_vs_lc": kendall_tau_b(ia, ib)}
        judgement["null_controls"][ds] = {"NC1": nc1}

        # NC2: same-model R1/R2 pairs (tau degenerate on 2 items; top-1 too)
        nc2 = {}
        for m in LLMS + ["indomain_0.19B"]:
            t1, t2 = f"{m}-R1", f"{m}-R2"
            hits_pair = [mets[t1]["hits1"], mets[t2]["hits1"]]
            lc_pair = [mets[t1]["lc"], mets[t2]["lc"]]
            truth_pair = [mets[t1]["r_star"], mets[t2]["r_star"]]
            _, ra = rank_by(hits_pair, range(2))
            _, rb = rank_by(lc_pair, range(2))
            _, rt = rank_by(truth_pair, range(2))
            nc2[m] = {"tau_A": kendall_tau_b(ranks_from_idx(ra, 2), ranks_from_idx(rt, 2)),
                      "tau_B": kendall_tau_b(ranks_from_idx(rb, 2), ranks_from_idx(rt, 2)),
                      "A_pick_true": ra[0] == rt[0], "B_pick_true": rb[0] == rt[0]}
        judgement["null_controls"][ds]["NC2"] = nc2

        # paired bootstrap over questions
        def boot_delta(sel):
            bm = {t: metrics_from_arrays(arrs[t], sel) for t in tags}
            _, ia = rank_by([bm[t]["hits1"] for t in tags], range(len(tags)))
            _, ib = rank_by([bm[t]["lc"] for t in tags], range(len(tags)))
            _, it_ = rank_by([bm[t]["r_star"] for t in tags], range(len(tags)))
            return kendall_tau_b(ranks_from_idx(ib, len(tags)), ranks_from_idx(it_, len(tags))) - \
                kendall_tau_b(ranks_from_idx(ia, len(tags)), ranks_from_idx(it_, len(tags)))

        for sd in SEEDS:
            rng = random.Random(sd)
            for it in range(BOOT_N):
                sel = [rng.randrange(n) for _ in range(n)]
                boot_stats[sd].append(boot_delta(sel))
        for sd in SEEDS:
            per_ds_tau[sd][ds] = boot_stats[sd][-BOOT_N:]

    # pooled delta over both datasets (concatenate per-question bootstrap? prereg: pooled
    # tau across datasets = Kendall tau over the pooled 16-system ranking is not defined;
    # pooled = mean of per-dataset taus and bootstrap of the mean delta)
    pooled_delta = {sd: [] for sd in SEEDS}
    for sd in SEEDS:
        acc = [per_ds_tau[sd][d] for d in VERDICT_DATASETS]
        pooled_delta[sd] = [sum(vals) / len(vals) for vals in zip(*acc)]
    ci = {}
    for sd in SEEDS:
        s = sorted(pooled_delta[sd])
        ci[sd] = [s[int(0.025 * BOOT_N)], s[min(int(0.975 * BOOT_N), BOOT_N - 1)]]
    point_delta = sum(judgement["datasets"][d]["delta_tau"] for d in VERDICT_DATASETS) / len(VERDICT_DATASETS)
    judgement["pooled"] = {
        "delta_tau_point": point_delta,
        "bootstrap_ci_per_seed": ci,
        "ci_widest": [min(c[0] for c in ci.values()), max(c[1] for c in ci.values())],
        "tau_a_mean": sum(judgement["datasets"][d]["tau_a"] for d in VERDICT_DATASETS) / len(VERDICT_DATASETS),
        "tau_b_mean": sum(judgement["datasets"][d]["tau_b"] for d in VERDICT_DATASETS) / len(VERDICT_DATASETS),
        "scope": list(VERDICT_DATASETS),
    }

    # J1 / J2 (prereg section 4). MetaQA exited -> 2 datasets; ">=2/3 datasets" with 2
    # available is recorded as requiring BOTH (interpretation note, 主控 can override).
    # MetaQA is reinstated ONLY as the §5 high-leakage endpoint; it does NOT enter J1/J2.
    per_ds_b_gt_a = [judgement["datasets"][d]["tau_b"] > judgement["datasets"][d]["tau_a"]
                     for d in VERDICT_DATASETS]
    ci_excl0 = ci_w = judgement["pooled"]["ci_widest"]
    excl0 = ci_w[0] > 0 or ci_w[1] < 0
    j1 = sum(per_ds_b_gt_a) >= 2 and excl0
    j2 = all(judgement["datasets"][d]["top1_acc_B"] > judgement["datasets"][d]["top1_acc_A"]
             for d in VERDICT_DATASETS)
    judgement["J1"] = {"per_dataset_B_gt_A": per_ds_b_gt_a, "pooled_CI_excludes_0": excl0,
                       "pass": bool(j1),
                       "note": "MetaQA exited E4 (prereg pivot 12-05); with 2 datasets, "
                               "'≥2/3 datasets' is recorded as requiring both. 主控可复核。"}
    judgement["J2"] = {"per_dataset_B_top1_strict_gt": [
        judgement["datasets"][d]["top1_acc_B"] > judgement["datasets"][d]["top1_acc_A"]
        for d in VERDICT_DATASETS], "pass": bool(j2)}
    if j1 or j2:
        judgement["route"] = ("J1 pass" if j1 else "") + ("; " if j1 and j2 else "") + \
                             ("J2 pass" if j2 else "") + \
                             " -> 正结果路线（分解+审计+协议，含选择实验）"
    else:
        judgement["route"] = "J1/J2 均不满足 -> 降级路线（分解+审计+协议可行性），负结果如实入正文"

    # prereg section 6: in-domain leakage condition (report only)
    sec6 = {}
    for ds in ALL_DATASETS:
        m = all_metrics[ds]
        drops = {}
        for t in all_metrics[ds]:
            drops[t] = {"hits1_std": m[t]["hits1"], "hits1_clean": m[t]["hits1_star"],
                        "drop_pt": (m[t]["hits1"] - m[t]["hits1_star"]) * 100}
        sec6[ds] = drops
    judgement["section6_indomain_drops"] = sec6

    # MetaQA FULL-test clean residual (paper hook; pivot item from ④)
    metaqa_test = REF / "metaqa" / "test.jsonl"
    if metaqa_test.exists():
        freq_m, e_train_m = load_freq("metaqa")
        n_tot = n_clean = 0
        for line in open(metaqa_test, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            n_tot += 1
            if not (set(r["a_entity"]) or set(r.get("answers", []))) & e_train_m:
                n_clean += 1
        res = {"n_test": n_tot, "n_clean": n_clean,
               "clean_rate": round(n_clean / max(n_tot, 1), 6),
               "stride_2000_ref": 52, "note": "freq map = pipeline 口径 freq_train_metaqa.json"}
        (RESULTS / "e4_metaqa_residual.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        judgement["metaqa_full_residual"] = res
        if n_clean >= 300:
            judgement["notes"].append(
                f"MetaQA 全量 clean 残余 {n_clean} ≥300 → 主控 12-06 已书面同意复进；"
                "但严格按裁定：MetaQA 只作 §5 高泄漏端点，不参与 J1/J2 的 ≥2/3 字面救济。"
                "J1/J2 判定仍为 webqsp+cwq 两数据集口径。")

    # scores CSV
    cols = ["dataset", "system", "kind", "variant", "n", "hits1", "c", "mem", "lc",
            "r_star", "hits1_star", "n_clean", "n_clean_cov"]
    with open(RESULTS / "e4_system_scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ds in ALL_DATASETS:
            for t in all_metrics[ds]:
                m = all_metrics[ds][t]
                w.writerow({"dataset": ds, "system": t,
                            "kind": "llm" if not t.startswith("indomain") else "indomain",
                            "variant": t.split("-")[-1], **{c: m.get(c) for c in cols[4:]}})

    (RESULTS / "e4_bootstrap.json").write_text(
        json.dumps({"per_dataset_delta_samples_n": BOOT_N, "seeds": SEEDS,
                    "pooled_ci_per_seed": ci}, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / "e4_judgement.json").write_text(
        json.dumps(judgement, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    for ds in ALL_DATASETS:
        j = judgement["datasets"][ds]
        print(f"[{ds}] tau_A={j['tau_a']:+.3f} tau_B={j['tau_b']:+.3f} "
              f"A_pick={j['A_pick']} B_pick={j['B_pick']} true_best={j['true_best']} "
              f"top1_acc A/B = {j['top1_acc_A']:.0f}/{j['top1_acc_B']:.0f}"
              + ("  (MetaQA: §5 endpoint only, not in J1/J2)" if ds == "metaqa" else ""))
    p = judgement["pooled"]
    print(f"[pooled {p['scope']}] delta_tau={p['delta_tau_point']:+.4f} "
          f"CI_widest=[{p['ci_widest'][0]:+.4f},{p['ci_widest'][1]:+.4f}]")
    print(f"NC1 order_equal: { {ds: {v: judgement['null_controls'][ds]['NC1'][v]['order_equal'] for v in ('R1','R2')} for ds in ALL_DATASETS} }")
    print(f"J1 pass={j1}  J2 pass={j2}")
    print("route:", judgement["route"])
    if "metaqa_full_residual" in judgement:
        r = judgement["metaqa_full_residual"]
        print(f"MetaQA full-test clean residual: {r['n_clean']}/{r['n_test']} ({r['clean_rate']:.2%})")
    for nt in judgement["notes"]:
        print("NOTE:", nt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
