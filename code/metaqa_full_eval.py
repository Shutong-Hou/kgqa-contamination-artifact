#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""MetaQA full-test 0.19B native-pool generation for E4 (p110 plain protocol).

Purpose (主控 2026-12-06 verdict, frozen): complete the HIGH-leakage endpoint of the
Why/When spectrum in E4 — NOT a J1 rescue. Both outcomes go to paper section 5.

Protocol archaeology (provenance: p110_metaqa_plain_s42.json summary + train ckpt names):
  walker closed loop, NO set-rank verifier; plain prompt; beam=200, topk_rel=15,
  max_hops=3, max_children=128, ban_generic(all), policy=model, search=entity,
  length_mode=all, score_norm=mean, head_feat_norm=double, eval_top=100.
  Listwise verifier fusion ambiguity ("verifier": false but verifier_ft trained):
  resolved empirically by the s2000 anchor (published split= test_s2000, n=2000,
  stride = len//2000 = 7, rows[::7][:2000]; target hits1=0.556, top100=0.992).

Modes:
  --mode anchor : stride-7 first-2000 subset, protocol check vs 0.556 (both fuse modes)
  --mode full   : all 14,274 questions, dump top-100 per question
Outputs: work/results/e4_metaqa_full/{dump,summary}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results" / "e4_metaqa_full"
LOGS = PROJECT / "logs"
OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

CODE_1127 = Path(os.environ.get("ROGQA_CODE", "ROGQA_CODE"))
sys.path.insert(0, str(CODE_1127))
import eval_e2e as E  # noqa: E402

REF = Path(os.environ.get("REFDATA", "REFDATA"))
METAQA_HEADS = REF / "metaqa_rwkv7_heads.pt"
METAQA_VERIFIER = REF / "verifier_ft_metaqa_p110_plain_s42.pt"
TEST_JSONL = REF / "metaqa" / "test.jsonl"

log_f = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if log_f:
        log_f.write(line + "\n")
        log_f.flush()


def main() -> int:
    global log_f
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["anchor", "full"], required=True)
    ap.add_argument("--fuse", choices=["none", "verifier"], default="none")
    args = ap.parse_args()
    mode, fuse = args.mode, args.fuse

    tag = f"metaqa_p110_{mode}_{fuse}"
    log_f = open(LOGS / f"e4_metaqa_{mode}_{fuse}.log", "a", encoding="utf-8")
    log(f"== {tag} ==")

    device = "cuda"
    rel_head, rels = E.load_heads(str(METAQA_HEADS), device)
    model, tok, _ = E.load_model("rwkv7")
    model.to(device)
    rel2id = {r: i for i, r in enumerate(rels)}

    ft_model = None
    if fuse == "verifier":
        ft_model = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
        fb = E.torch.load(str(METAQA_VERIFIER), map_location="cpu", weights_only=False)
        ft_model.lm.load_state_dict(fb["lm_state"])
        ft_model.head.load_state_dict(fb["head_state"])
        ft_model.to(device).eval()
        log(f"verifier loaded, val_acc={fb.get('val_acc')}")

    a = SimpleNamespace(
        policy="model", cond=False, search="entity",
        beam=200, topk_rel=15, max_children=128, max_hops=3,
        length_mode="all", score_norm="mean",
        ban_generic=True, generic_mode="all",
        batch=64, backing="rwkv7", head_feat_norm="double",
        verifier_top=200, verifier_max_len=160, beta=2.0, gamma=0.5,
    )

    stride, limit = (7, 2000) if mode == "anchor" else (1, 0)
    dump_rows = []
    tot = hit1 = n_empty = 0
    top100 = in_cand = 0
    t0 = time.time()
    with open(TEST_JSONL, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % stride:
                continue
            if limit and tot >= limit:
                break
            r = json.loads(line)
            gold = set(r.get("a_entity") or r.get("answers") or [])
            out = E.build_graph(r["edges"])
            starts = [e for e in r["q_entity"] if e in out]
            if not starts or not gold:
                n_empty += 1
                continue
            tot += 1
            ranked, _, _ = E.run_beam(a, r["question"], starts, out, rel2id,
                                      model, tok, rel_head, None, device)
            ncand = len(ranked)
            ic = 1 if any(e in gold for e, _ in ranked[:100]) else 0
            in_cand += ic
            if fuse == "verifier" and ranked:
                cand = ranked[:a.verifier_top]
                texts = [E.prompt_verifier(r["question"], e) for e, _ in cand]
                vs = E.score_ft(ft_model, tok, texts, device, a.batch, max_len=a.verifier_max_len)
                fused = [(e, a.gamma * s + a.beta * float(v)) for (e, s), v in zip(cand, vs)]
                fused.sort(key=lambda x: -x[1])
                ranked = fused + ranked[a.verifier_top:]
            grank = None
            for j, (e, _) in enumerate(ranked):
                if e in gold:
                    grank = j
                    break
            if grank is not None and grank < 100:
                top100 += 1
            if ranked and ranked[0][0] in gold:
                hit1 += 1
            dump_rows.append({"id": r["id"], "question": r["question"],
                              "gold": sorted(gold),
                              "pred": [[e, float(s)] for e, s in ranked[:100]],
                              "n_cand": ncand, "gold_rank": grank})
            if tot % 100 == 0:
                el = time.time() - t0
                log(f"{tot} done hit1={hit1/tot:.4f} ({el/tot:.2f}s/q, "
                    f"eta {(limit - tot if limit else 14274 - tot) * el / tot / 60:.0f}min)")

    res = {"tag": tag, "dataset": "metaqa", "backing": "rwkv7", "split": "test",
           "mode": mode, "fuse": fuse, "n": tot, "n_skipped": n_empty,
           "hits1": hit1 / max(tot, 1), "top100": top100 / max(tot, 1),
           "in_cand_top100": in_cand / max(tot, 1),
           "protocol": {"beam": 200, "topk_rel": 15, "max_children": 128, "max_hops": 3,
                        "ban_generic": True, "policy": "model", "search": "entity",
                        "length_mode": "all", "score_norm": "mean",
                        "head_feat_norm": "double", "verifier_fusion": fuse == "verifier",
                        "verifier_top": 200, "beta": 2.0, "gamma": 0.5,
                        "stride": stride, "limit": limit},
           "sec_elapsed": round(time.time() - t0, 1)}
    log(f"DONE n={tot} hits1={res['hits1']:.4f} top100={res['top100']:.4f} "
        f"in_cand={res['in_cand_top100']:.4f} skipped={n_empty}")

    if mode == "anchor":
        log("ANCHOR TARGET: hits1=0.5560 top100=0.9920 (p110_metaqa_plain_s42 summary)")
        (OUT / f"anchor_{fuse}_summary.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        dump = OUT / "dump_metaqa_p110_plain_full_s42.jsonl"
        with open(dump, "w", encoding="utf-8") as f:
            for d in dump_rows:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        (OUT / "full_summary.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"saved -> {dump}")
        log("CROSS-CHECK TARGET: full split published summary s42 hits1=0.5745 "
            "(p110_metaqa_plain_full_s42.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
