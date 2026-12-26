#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Popularity control for the WebQSP LLM-DID (channel two) using Wikipedia pageviews.

Question: is the exposed-vs-clean hit gap of zero-training LLMs explained by world
popularity of the question's entities? Popularity proxy = log1p(mean monthly
English-Wikipedia pageviews, 2024) of the question's topic entity (q_entity; max
over the question's entities), with a robustness variant using gold-entity pageviews
(short-gold questions only).

Per question q and model m (pool100 primary; pool50 robustness):
  y_q   = hit_q                       (raw, binary)
  d_q   = hit_q - exp_hit_q           (random-floor calibrated per-question residual)
DID = mean(d | exposed) - mean(d | clean)  (question-level, pooled over the 3 LLMs).

Regressions (OLS, heteroskedasticity-robust HC1 SE):
  (1) d ~ 1 + exposed                 -> beta1 = DID
  (2) d ~ 1 + exposed + pop           -> beta2; share explained = 1 - beta2/beta1
  (3) d ~ 1 + exposed + pop + controls (n_gold, question words)
  (4) d ~ 1 + exposed * pop           (does the gap concentrate at low popularity?)
Bootstrap: 1000 question-level resamples for DID, beta2, share, and the logistic
average marginal effect (AME) of exposed before/after adding pop.

Outputs: work/results/e2_popularity.json, work/results/e2_popularity.csv
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT
RES = WORK / "results"
MODELS = ["qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
POOLS = [100, 50]
BOOT = 1000
SEED = 42
DATE_LIKE = re.compile(r"^\d{1,4}(-\d{1,2}(-\d{1,2})?)?$")


def load_pv() -> dict:
    d = json.load(open(WORK / "data" / "wiki_pageviews.json", encoding="utf-8"))
    return d["entities"]


def pop_of(names: list[str], pv: dict) -> float | None:
    vals = [pv[n]["views_mean"] for n in names if n in pv and pv[n].get("ok")]
    if not vals:
        return None
    return math.log1p(max(vals))


def build_table(pool: int, pv: dict) -> tuple[list[dict], dict]:
    """Return per-question rows (pooled hit / calibrated residual + per-model arrays)."""
    ref = Path(os.environ.get("REFDATA", "<REFDATA>/rog_qa"))
    test = {r["id"]: r for r in (json.loads(l) for l in open(
        ref / "webqsp" / "test.jsonl", encoding="utf-8") if l.strip())}
    per_model = {}
    for m in MODELS:
        rows = [json.loads(l) for l in open(RES / "e2_dump" / f"{m}_webqsp_pool{pool}.jsonl",
                                            encoding="utf-8") if l.strip()]
        per_model[m] = {r["id"]: r for r in rows}
    ids = sorted(per_model[MODELS[0]])
    out = []
    for qid in ids:
        r0 = per_model[MODELS[0]][qid]
        qents = test[qid].get("q_entity") or []
        pq = pop_of(qents, pv)
        gold = r0["gold"]
        short_gold = len(gold) <= 5
        pg = pop_of([g for g in gold if not DATE_LIKE.match(g)], pv) if short_gold else None
        hits = {m: float(per_model[m][qid]["hit"]) for m in MODELS}
        rhs = {m: float(per_model[m][qid]["exp_hit"]) for m in MODELS}
        rec = {
            "id": qid, "exposed": int(r0["exposed"]), "n_gold": len(gold),
            "qwords": len(r0["question"].split()),
            "hit_mean": float(np.mean(list(hits.values()))),
            "exp_hit_mean": float(np.mean(list(rhs.values()))),
            "d_mean": float(np.mean([hits[m] - rhs[m] for m in MODELS])),
            "hits": hits, "rhs": rhs, "pop_q": pq, "pop_gold": pg, "short_gold": int(short_gold),
        }
        for m in MODELS:
            rec[f"hit_{m}"] = hits[m]
            rec[f"d_{m}"] = hits[m] - rhs[m]
        out.append(rec)
    meta = {"pool": pool, "n": len(out),
            "n_pop_q": sum(1 for r in out if r["pop_q"] is not None),
            "n_short_gold": sum(1 for r in out if r["short_gold"]),
            "n_pop_gold": sum(1 for r in out if r["pop_gold"] is not None)}
    return out, meta


def ols(y, X, names):
    Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
    fit = sm.OLS(np.asarray(y, dtype=float), Xc).fit(cov_type="HC1")
    res = {"params": {n: float(v) for n, v in zip(["const"] + names, fit.params)},
           "se": {n: float(v) for n, v in zip(["const"] + names, fit.bse)},
           "p": {n: float(v) for n, v in zip(["const"] + names, fit.pvalues)},
           "r2": float(fit.rsquared), "r2_adj": float(fit.rsquared_adj), "n": int(fit.nobs)}
    return res


def logit_ame(y, X, names, focus="exposed"):
    Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
    try:
        fit = sm.Logit(np.asarray(y, dtype=float), Xc).fit(disp=0, maxiter=200)
        me = fit.get_margeff(at="overall")
        k = list(names).index(focus)   # margeff excludes the constant column
        return {"ame": float(me.margeff[k]), "se": float(me.margeff_se[k]),
                "p": float(me.pvalues[k])}
    except Exception as e:  # separation / singular
        return {"error": str(e)[:120]}


def analyze(rows: list[dict], pop_key: str = "pop_q", outcome: str = "d_mean") -> dict:
    sub = [r for r in rows if r[pop_key] is not None]
    y = np.array([r[outcome] for r in sub])
    e = np.array([r["exposed"] for r in sub], dtype=float)
    p = np.array([r[pop_key] for r in sub])
    ng = np.array([r["n_gold"] for r in sub], dtype=float)
    qw = np.array([r["qwords"] for r in sub], dtype=float)
    out = {"n": int(len(sub)), "n_exposed": int(e.sum()), "n_clean": int((1 - e).sum())}

    def gap(yy, ee):
        return float(yy[ee == 1].mean() - yy[ee == 0].mean())

    out["gap_raw"] = gap(y, e)
    # popularity descriptives by exposure
    out["pop_mean_exposed"] = float(p[e == 1].mean())
    out["pop_mean_clean"] = float(p[e == 0].mean())
    out["pop_diff"] = out["pop_mean_exposed"] - out["pop_mean_clean"]
    t = sm.OLS(p, sm.add_constant(e)).fit(cov_type="HC1")
    out["pop_diff_se"] = float(t.bse[1]); out["pop_diff_p"] = float(t.pvalues[1])

    m1 = ols(y, e[:, None], ["exposed"])
    m2 = ols(y, np.column_stack([e, p]), ["exposed", "pop"])
    m3 = ols(y, np.column_stack([e, p, ng, qw]), ["exposed", "pop", "n_gold", "qwords"])
    m4 = ols(y, np.column_stack([e, p, e * p]), ["exposed", "pop", "exposed_x_pop"])
    b1 = m1["params"]["exposed"]; b2 = m2["params"]["exposed"]; c2 = m2["params"]["pop"]
    out["models"] = {"m1_exposed": m1, "m2_exposed_pop": m2, "m3_controls": m3, "m4_interaction": m4}
    out["share_explained"] = 1.0 - b2 / b1 if abs(b1) > 1e-12 else None
    out["oaxaca_pop_component"] = c2 * out["pop_diff"]
    out["oaxaca_share"] = out["oaxaca_pop_component"] / b1 if abs(b1) > 1e-12 else None
    out["pop_only_r2"] = ols(y, p[:, None], ["pop"])["r2"]
    out["exposed_only_r2"] = m1["r2"]
    out["full_r2"] = m2["r2"]
    # within-group slope of y on pop
    for g, nm in ((1, "exposed"), (0, "clean")):
        mask = e == g
        if mask.sum() > 5:
            mm = ols(y[mask], p[mask][:, None], ["pop"])
            out[f"within_{nm}"] = {"n": int(mask.sum()), "slope_pop": mm["params"]["pop"],
                                   "se": mm["se"]["pop"], "p": mm["p"]["pop"]}
    # logistic average marginal effect of exposed (binary per-model hit; placebo check)
    logit_ams = {}
    for m in MODELS:
        col = f"hit_{m}"
        if all(col in r for r in sub):
            yb = np.array([r[col] for r in sub])
            logit_ams[m] = {"raw": logit_ame(yb, e[:, None], ["exposed"]),
                            "adjusted": logit_ame(yb, np.column_stack([e, p]), ["exposed", "pop"])}
    if logit_ams:
        raw = np.mean([v["raw"]["ame"] for v in logit_ams.values()])
        adj = np.mean([v["adjusted"]["ame"] for v in logit_ams.values()])
        out["logit_ame"] = {"per_model": logit_ams, "mean_raw": float(raw), "mean_adjusted": float(adj),
                            "attenuation": float(1 - adj / raw) if abs(raw) > 1e-12 else None}
    return out


def bootstrap(rows: list[dict], pop_key: str = "pop_q", outcome: str = "d_mean",
              n_boot: int = BOOT, seed: int = SEED) -> dict:
    sub = [r for r in rows if r[pop_key] is not None]
    y = np.array([r[outcome] for r in sub])
    e = np.array([r["exposed"] for r in sub], dtype=float)
    p = np.array([r[pop_key] for r in sub])
    rng = np.random.default_rng(seed)
    n = len(sub)
    dids, shares, b2s, r2_inc = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, ee, pp = y[idx], e[idx], p[idx]
        if ee.sum() < 5 or (1 - ee).sum() < 5:
            continue
        X1 = sm.add_constant(ee, has_constant="add")
        X2 = sm.add_constant(np.column_stack([ee, pp]), has_constant="add")
        try:
            f1 = sm.OLS(yy, X1).fit(); f2 = sm.OLS(yy, X2).fit()
            b1 = f1.params[1]; b2 = f2.params[1]
            dids.append(b1); b2s.append(b2)
            if abs(b1) > 1e-9:
                shares.append(1 - b2 / b1)
            r2_inc.append(f2.rsquared - f1.rsquared)
        except Exception:
            continue

    def ci(v):
        v = np.asarray(v)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        "n_boot": int(len(dids)),
        "did_ci95": ci(dids), "beta2_exposed_ci95": ci(b2s),
        "share_explained_ci95": ci(shares) if shares else None,
        "share_explained_mean": float(np.mean(shares)) if shares else None,
        "r2_increment_mean": float(np.mean(r2_inc)) if r2_inc else None,
    }


def main() -> int:
    pv = load_pv()
    out = {"proxy": "log1p(max over question entities of mean monthly en.wikipedia pageviews, 2024)",
           "source": "wikimedia.org pageviews REST API", "models": MODELS, "pools": {}}
    rows_all = {}
    for pool in POOLS:
        rows, meta = build_table(pool, pv)
        rows_all[pool] = rows
        pool_out = {"meta": meta}
        # pooled outcome over 3 LLMs
        pool_out["pooled_d"] = {"analysis": analyze(rows, "pop_q", "d_mean"),
                                "bootstrap": bootstrap(rows, "pop_q", "d_mean")}
        pool_out["pooled_hit"] = {"analysis": analyze(rows, "pop_q", "hit_mean"),
                                  "bootstrap": bootstrap(rows, "pop_q", "hit_mean")}
        # per-model (own hit / calibrated residual columns)
        for m in MODELS:
            pool_out[f"model_{m}"] = {"analysis": analyze(rows, "pop_q", f"d_{m}"),
                                      "bootstrap": bootstrap(rows, "pop_q", f"d_{m}", n_boot=300)}
        # gold-entity popularity robustness (short-gold questions)
        pool_out["pooled_d_pop_gold"] = {"analysis": analyze(rows, "pop_gold", "d_mean"),
                                        "bootstrap": bootstrap(rows, "pop_gold", "d_mean")}
        out["pools"][str(pool)] = pool_out

    (RES / "e2_popularity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    # flat csv of key numbers
    import csv
    rows_csv = []
    for pool, po in out["pools"].items():
        for key in ("pooled_d", "pooled_hit", "pooled_d_pop_gold"):
            a = po[key]["analysis"]; b = po[key]["bootstrap"]
            rows_csv.append({
                "pool": pool, "variant": key, "outcome": rows_all[int(pool)][0] and ("d_mean" if "d" in key else "hit_mean"),
                "n": a["n"], "n_exposed": a["n_exposed"], "n_clean": a["n_clean"],
                "gap_or_did": a["gap_raw"],
                "beta_exposed_adj": a["models"]["m2_exposed_pop"]["params"]["exposed"],
                "beta_pop": a["models"]["m2_exposed_pop"]["params"]["pop"],
                "share_explained": a["share_explained"], "share_ci95_lo": (b["share_explained_ci95"] or [None, None])[0],
                "share_ci95_hi": (b["share_explained_ci95"] or [None, None])[1],
                "ame_raw": a.get("logit_ame", {}).get("mean_raw"), "ame_adj": a.get("logit_ame", {}).get("mean_adjusted"),
            })
    with open(RES / "e2_popularity.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader(); w.writerows(rows_csv)

    # console summary
    for pool in POOLS:
        po = out["pools"][str(pool)]
        meta = po["meta"]
        print(f"\n=== pool{pool}: n={meta['n']}  pop_q available={meta['n_pop_q']}  "
              f"short_gold={meta['n_short_gold']} pop_gold={meta['n_pop_gold']} ===")
        for key in ("pooled_d", "pooled_hit", "pooled_d_pop_gold"):
            a = po[key]["analysis"]; b = po[key]["bootstrap"]
            m1 = a["models"]["m1_exposed"]; m2 = a["models"]["m2_exposed_pop"]
            print(f"[{key}] gap={a['gap_raw']:+.4f}  m1 beta_exp={m1['params']['exposed']:+.4f} "
                  f"(se {m1['se']['exposed']:.4f})  m2 beta_exp={m2['params']['exposed']:+.4f} "
                  f"(se {m2['se']['exposed']:.4f}, p={m2['p']['exposed']:.3g}) "
                  f"beta_pop={m2['params']['pop']:+.4f} (se {m2['se']['pop']:.4f}, p={m2['p']['pop']:.3g})")
            print(f"    share_explained={a['share_explained']:+.3f}  CI={b['share_explained_ci95']}  "
                  f"oaxaca_share={a['oaxaca_share']:+.3f}")
            print(f"    pop mean exp={a['pop_mean_exposed']:.3f} clean={a['pop_mean_clean']:.3f} "
                  f"(diff {a['pop_diff']:+.3f}, p={a['pop_diff_p']:.3g})")
            print(f"    R2: exposed-only {a['exposed_only_r2']:.4f}, +pop {a['full_r2']:.4f}, pop-only {a['pop_only_r2']:.4f}")
            am = a.get("logit_ame", {})
            print(f"    logit AME exposed: raw {am.get('mean_raw')} adj {am.get('mean_adjusted')} "
                  f"attenuation {am.get('attenuation')}")
            if "within_exposed" in a:
                print(f"    within-exposed slope {a['within_exposed']['slope_pop']:+.4f} (p={a['within_exposed']['p']:.3g}); "
                      f"within-clean slope {a['within_clean']['slope_pop']:+.4f} (p={a['within_clean']['p']:.3g})")
        # per-model
        for m in MODELS:
            a = po[f"model_{m}"]["analysis"]
            m2 = a["models"]["m2_exposed_pop"]
            bs = po[f"model_{m}"]["bootstrap"]
            print(f"  [{m}] gap={a['gap_raw']:+.4f} beta_exp_adj={m2['params']['exposed']:+.4f} "
                  f"beta_pop={m2['params']['pop']:+.4f} (p={m2['p']['pop']:.3g}) share={a['share_explained']:+.3f} "
                  f"CI={bs['share_explained_ci95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
