#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E2-SHUFFLE analysis: position ablation of the WebQSP popularity channel.

Prereg: work/plan/e2shuffle_prereg.md (frozen 2026-12-08, bands fixed before data).
For each (model, pool): an integrity gate (content-derived fields must match the
original ordered-run dumps), then LLM-DID on each shuffled run (identical formula,
abstain=miss, bootstrap 95% CIs over question resampling), mean/std over the three
shuffle seeds, and the frozen prereg verdict on the primary pool (R1=100).

Outputs: work/results/e2_shuffle.json (+ console table)
"""
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
from e2_analysis import analyze_llm_run, load_freq  # noqa: E402

RESULTS = PROJECT / "results"
DUMPS = RESULTS / "e2_dump"
MODELS = ["qwen2.5-7b", "qwen3-4b", "llama3.2-3b"]
POOLS = [100, 50]
SEEDS = [42, 2026, 2027]
INTEGRITY_FIELDS = ["pool_size", "covered", "exposed", "kappa", "exp_hit", "mem_choice"]


def load_dump(path: Path) -> dict:
    return {json.loads(l)["id"]: json.loads(l)
            for l in open(path, encoding="utf-8") if l.strip()}


def ci_excludes0(ci) -> bool:
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def main() -> int:
    freq, e_train = load_freq("webqsp")
    out = {"prereg": "work/plan/e2shuffle_prereg.md", "models": {}, "verdict": {}}
    for model in MODELS:
        for k in POOLS:
            orig = load_dump(DUMPS / f"{model}_webqsp_pool{k}.jsonl")
            per_seed = {}
            for s in SEEDS:
                shuf = load_dump(DUMPS / f"{model}_webqsp_pool{k}_shuf{s}.jsonl")
                bad = 0
                for qid, r in shuf.items():
                    o = orig[qid]
                    for f in INTEGRITY_FIELDS:
                        if r[f] != o[f]:
                            bad += 1
                            print(f"INTEGRITY FAIL {model} pool{k} seed{s} id={qid} field={f}")
                            break
                if bad:
                    print(f"ABORT: {bad} integrity failures")
                    return 1
                top10 = sum(1 for r in shuf.values()
                            if r["parse_ok"] and r["chosen_idx"] < 10) / len(shuf)
                m = analyze_llm_run(DUMPS / f"{model}_webqsp_pool{k}_shuf{s}.jsonl",
                                    freq, e_train)
                per_seed[s] = {"did_all": m["did_all"], "ci": m["ci_widest"], "z": m["z"],
                               "hit_all": m["hit_all"], "abstain_rate": m["abstain_rate"],
                               "top10_rate": top10}
            orig_m = analyze_llm_run(DUMPS / f"{model}_webqsp_pool{k}.jsonl", freq, e_train)
            dids = [per_seed[s]["did_all"] for s in SEEDS]
            mean_did = sum(dids) / len(dids)
            std = (sum((d - mean_did) ** 2 for d in dids) / (len(dids) - 1)) ** 0.5
            ci_w = [min(per_seed[s]["ci"][0] for s in SEEDS),
                    max(per_seed[s]["ci"][1] for s in SEEDS)]
            share = ((orig_m["did_all"] - mean_did) / orig_m["did_all"]
                     if orig_m["did_all"] > 0 else None)
            key = f"{model}_pool{k}"
            out["models"][key] = {
                "did_orig": orig_m["did_all"], "ci_orig": orig_m["ci_widest"],
                "did_shuf_mean": mean_did, "did_shuf_std": std,
                "ci_shuf_widest": ci_w, "per_seed": per_seed,
                "position_share_upper_bound": share,
            }
            t10 = sum(per_seed[s]["top10_rate"] for s in SEEDS) / len(SEEDS)
            print(f"{key}: DID_orig={orig_m['did_all']:+.4f} "
                  f"DID_shuf={mean_did:+.4f}+-{std:.4f} "
                  f"CI_shuf=[{ci_w[0]:+.4f},{ci_w[1]:+.4f}] "
                  f"share_ub={share if share is None else round(share, 3)} "
                  f"top10_shuf={t10:.3f} top10_orig="
                  f"{sum(1 for r in orig.values() if r['parse_ok'] and r['chosen_idx'] < 10) / len(orig):.3f}")

    prim = [f"{m}_pool100" for m in MODELS]
    sig = [k for k in prim if ci_excludes0(out["models"][k]["ci_shuf_widest"])]
    half = [k for k in prim
            if out["models"][k]["did_shuf_mean"] >= 0.5 * out["models"][k]["did_orig"]]
    if len(sig) >= 2 and len(half) >= 2:
        verdict = ("Band A: order-independent dominance -> keep 'partially "
                   "position-mediated' with share < 50% quantified")
    elif len(sig) >= 2:
        verdict = ("Band B: substantial position mediation -> position prior is the "
                   "dominant component; residual order-independent selection remains "
                   "(upper-bound share quantified)")
    else:
        verdict = ("Band C: position dominance -> the WebQSP LLM gap is largely a "
                   "position prior; order-independent component not reliably "
                   "detectable; soften channel-two reading for WebQSP")
    out["verdict"] = {"band": verdict, "n_sig": len(sig), "n_half": len(half),
                      "sig_models": sig, "half_models": half}
    (RESULTS / "e2_shuffle.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("verdict:", verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
