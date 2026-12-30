#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Bullet-3 closed-loop evaluation: walker beam + listwise verifier rerank (WebQSP test).

Protocol (frozen, matches the published panel family "beam200_*_vt200" in
<REFDATA>*.json):
  beam=200, topk_rel=15, max_children=128, max_hops=2, length_mode=all,
  score_norm=mean, ban_generic(all), policy=model, search=entity
  verifier_top=200, beta=2.0 (verifier w), gamma=0.5 (walker w), feat_norm=double,
  plain prompt (no path), dump_top=100.
Machinery imported read-only from <REFDATA>1127\eval_e2e.py.

Anchor mode (--anchor): rerun a PUBLISHED configuration with the surviving panel
checkpoints to validate protocol reconstruction:
  --anchor dumpvec  : heads=webqsp_rwkv7_heads.pt, verifier=listwise.pt, vt=100
                      -> published hits1 = 0.4118 (webqsp_test_listwise_s42_dumpvec.json)
  --anchor vt200s1234: same heads, verifier=listwise_s1234.pt, vt=200
                      -> published hits1 = 0.4302 (webqsp_test_listwise_s1234_vt200.json)

Outputs: work/results/bullet3_{tag}_dump.jsonl + bullet3_{tag}_result.json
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
RESULTS = PROJECT / "results"
CKPT = PROJECT / "ckpt" / "bullet3"
LOGS = PROJECT / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

CODE_1127 = Path(os.environ.get("ROGQA_CODE", "ROGQA_CODE"))
sys.path.insert(0, str(CODE_1127))
import eval_e2e as E  # noqa: E402

REF = Path(os.environ.get("REFDATA", "REFDATA"))
PANEL_HEADS = REF / "webqsp_rwkv7_heads.pt"
PANEL_VERIFIER_S42 = REF / "verifier_ft_webqsp_rwkv7_listwise.pt"
PANEL_VERIFIER_S1234 = REF / "verifier_ft_webqsp_rwkv7_listwise_s1234.pt"

log_f = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if log_f:
        log_f.write(line + "\n")
        log_f.flush()


def run_eval(tag: str, heads_path: Path, verifier_path: Path, verifier_top: int,
             beta: float, gamma: float, limit: int = 0,
             head_feat_norm: str = "double") -> None:
    device = "cuda"
    rel_head, rels = E.load_heads(str(heads_path), device)
    model, tok, _ = E.load_model("rwkv7")
    model.to(device)
    rel2id = {r: i for i, r in enumerate(rels)}
    ft_model = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
    fb = E.torch.load(str(verifier_path), map_location="cpu", weights_only=False)
    ft_model.lm.load_state_dict(fb["lm_state"])
    ft_model.head.load_state_dict(fb["head_state"])
    ft_model.to(device).eval()
    log(f"[{tag}] verifier val_acc={fb.get('val_acc')} verifier_top={verifier_top} "
        f"beta={beta} gamma={gamma}")

    args = SimpleNamespace(
        policy="model", cond=False, search="entity",
        beam=200, topk_rel=15, max_children=128, max_hops=2,
        length_mode="all", score_norm="mean",
        ban_generic=True, generic_mode="all",
        batch=64, backing="rwkv7", head_feat_norm=head_feat_norm,
        verifier_top=verifier_top, verifier_max_len=160, beta=beta, gamma=gamma,
    )

    rows = [json.loads(l) for l in open(REF / "webqsp" / "test.jsonl", encoding="utf-8")]
    if limit:
        rows = rows[:limit]

    tot = hit1 = 0
    dumps = []
    t0 = time.time()
    for i, r in enumerate(rows):
        out = E.build_graph(r["edges"])
        starts = [e for e in r["q_entity"] if e in out]
        gold = set(r["a_entity"]) or set(r["answers"])
        if not starts or not gold:
            continue
        tot += 1
        ranked, beams, path_of = E.run_beam(args, r["question"], starts, out, rel2id,
                                            model, tok, rel_head, None, device)
        if ranked:
            cand = ranked[:args.verifier_top]
            texts = [E.prompt_verifier(r["question"], e) for e, _ in cand]
            vs = E.score_ft(ft_model, tok, texts, device, args.batch,
                            max_len=args.verifier_max_len)
            fused = [(e, gamma * s + beta * float(v)) for (e, s), v in zip(cand, vs)]
            fused.sort(key=lambda x: -x[1])
            ranked = fused + ranked[args.verifier_top:]
        if ranked and ranked[0][0] in gold:
            hit1 += 1
        gold_rank = None
        for j, (e, _) in enumerate(ranked):
            if e in gold:
                gold_rank = j
                break
        dumps.append({"id": r["id"], "question": r["question"], "gold": sorted(gold),
                      "pred": [[e, float(s)] for e, s in ranked[:100]],
                      "n_cand": len(ranked), "gold_rank": gold_rank})
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            log(f"[{tag}] {i+1}/{len(rows)} hit1={hit1/max(tot,1):.4f} "
                f"({el/max(i,1):.2f}s/q, eta {(len(rows)-i)*el/max(i,1)/60:.0f}min)")

    res = {
        "tag": tag, "dataset": "webqsp", "backing": "rwkv7", "split": "test",
        "n": tot, "hits1": hit1 / max(tot, 1),
        "beam": 200, "topk_rel": 15, "max_children": 128, "max_hops": 2,
        "length_mode": "all", "score_norm": "mean", "ban_generic": True,
        "generic_mode": "all", "policy": "model", "search": "entity",
        "verifier_top": verifier_top, "beta": beta, "gamma": gamma,
        "verifier_feat_norm": "double", "head_feat_norm": head_feat_norm,
        "heads": str(heads_path), "verifier_ft": str(verifier_path),
        "verifier_ft_val_acc": fb.get("val_acc"),
        "protocol": "bullet3 canonical (b200/t15/c128/vt dyn/beta2.0/gamma0.5)",
        "limit": limit,
    }
    log(f"[{tag}] n={tot} hits1={res['hits1']:.4f}")
    dump_path = RESULTS / f"bullet3_{tag}_dump.jsonl"
    with open(dump_path, "w", encoding="utf-8") as f:
        for d in dumps:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (RESULTS / f"bullet3_{tag}_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{tag}] saved -> {dump_path}")


def main() -> int:
    global log_f
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["decontam", "randomdrop"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--anchor", choices=["dumpvec", "vt200s1234"], default="")
    ap.add_argument("--heads", choices=["arm", "panel"], default="arm",
                    help="panel = diagnostic arm (decontam verifier + panel walker rel-head)")
    ap.add_argument("--head-norm", choices=["single", "double"], default="double",
                    help="published dumpvec(vt100) used single; canonical vt200 family uses double")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.anchor:
        log_f = open(LOGS / f"bullet3_eval_anchor_{args.anchor}.log", "a", encoding="utf-8")
        if args.anchor == "dumpvec":
            tag = "anchor_dumpvec"
            run_eval(tag, PANEL_HEADS, PANEL_VERIFIER_S42, verifier_top=100,
                     beta=2.0, gamma=0.5, limit=args.limit,
                     head_feat_norm=args.head_norm)
            log("ANCHOR TARGET: hits1=0.4118 (webqsp_test_listwise_s42_dumpvec.json, head_feat_norm=single)")
        else:
            tag = "anchor_vt200s1234"
            run_eval(tag, PANEL_HEADS, PANEL_VERIFIER_S1234, verifier_top=200,
                     beta=2.0, gamma=0.5, limit=args.limit,
                     head_feat_norm=args.head_norm)
            log("ANCHOR TARGET: hits1=0.4302 (webqsp_test_listwise_s1234_vt200.json, head_feat_norm=double)")
        return 0

    if not args.arm or args.seed is None:
        ap.error("--arm and --seed required (or --anchor)")
    heads = CKPT / f"{args.arm}_s{args.seed}_relhead.pt"
    tag = f"{args.arm}_s{args.seed}"
    if args.heads == "panel":
        # diagnostic arm B2: decontam VERIFIER only, walker stays at panel rel-head
        # (pool composition held at panel level -> isolates the selection-stage channel)
        heads = PANEL_HEADS
        tag = f"{args.arm}v_s{args.seed}"
    log_f = open(LOGS / f"bullet3_eval_{tag}.log", "a", encoding="utf-8")
    run_eval(tag, heads,
             CKPT / f"{args.arm}_s{args.seed}_verifier.pt",
             verifier_top=200, beta=2.0, gamma=0.5, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
