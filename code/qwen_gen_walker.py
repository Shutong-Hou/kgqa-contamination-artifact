#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Generate Qwen2.5-0.5B walker candidate groups on WebQSP train (for the listwise verifier).

Derived from upstream gen_walker_cands.py; adds the qwen backing, the explicit
head_feat_norm="double" (matches the Qwen panel relation head) and the beam-200
configuration used by the RWKV7/GPT-2 replications:
  topk=50, beam=200, topk_rel=15, max_children=128, max_hops=2.

Output:
  <REFDATA>/data\rog_qa\walker_cands_qwen_webqsp_train_beam200.jsonl
  <REFDATA>/data\rog_qa\walker_cands_qwen_webqsp_train_beam200_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_e2e_qwen import ROG_QA, build_graph, load_heads, load_model, run_beam  # noqa: E402

HEADS_DEFAULT = os.path.join(ROG_QA, "webqsp_qwen_heads.pt")


def norm_q(q):
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def eval_questions(dataset: str) -> set:
    qs = set()
    for sp in ("validation", "test"):
        p = os.path.join(ROG_QA, dataset, f"{sp}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            if line.strip():
                q = json.loads(line).get("question")
                if q:
                    qs.add(norm_q(q))
    return qs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="webqsp", choices=["webqsp"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--backing", default="qwen", choices=["qwen"])
    ap.add_argument("--heads", default=HEADS_DEFAULT)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--topk-rel", type=int, default=15)
    ap.add_argument("--max-children", type=int, default=128)
    ap.add_argument("--max-hops", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--stats-out", default="")
    args = ap.parse_args()

    src = os.path.join(ROG_QA, args.dataset, f"{args.split}.jsonl")
    eval_q = eval_questions(args.dataset)
    leaked_count = 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rel_head, rels = load_heads(args.heads, device)
    model, tok, _ = load_model(args.backing)
    model.to(device)
    rel2id = {r: i for i, r in enumerate(rels)}
    print(f"loaded {args.dataset}/{args.backing}, classes={len(rels)}, src={src}", flush=True)

    gen_args = SimpleNamespace(
        policy="model", cond=False, search="entity",
        beam=args.beam, topk_rel=args.topk_rel, max_children=args.max_children,
        max_hops=args.max_hops, length_mode="all", score_norm="mean",
        ban_generic=True, generic_mode="all", batch=64, backing=args.backing,
        head_feat_norm="double",
    )

    out_path = args.out or os.path.join(
        ROG_QA, f"walker_cands_{args.backing}_{args.dataset}_{args.split}_beam{args.beam}.jsonl")
    n_skip = n_group = n_pos = 0
    cand_counts, gold_ranks = [], []
    n_seen = 0
    with open(out_path, "w", encoding="utf-8") as w, open(src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_seen += 1
            if args.limit and n_seen > args.limit:
                break
            r = json.loads(line)
            if norm_q(r["question"]) in eval_q:
                leaked_count += 1
                continue
            out = build_graph(r["edges"])
            starts = [e for e in r["q_entity"] if e in out]
            gold = set(r["a_entity"]) or set(r["answers"])
            if not starts or not gold:
                n_skip += 1
                continue
            ranked, beams, path_of = run_beam(
                gen_args, r["question"], starts, out, rel2id,
                model, tok, rel_head, None, device)
            if not ranked:
                n_skip += 1
                continue
            cands = ranked[:args.topk]
            if not any(e in gold for e, _ in cands):
                for e, s in ranked:
                    if e in gold:
                        cands = cands + [(e, s)]
                        break
            group = [{"entity": e, "score": float(s), "label": int(e in gold),
                      "path": list(path_of.get(e, ()))} for e, s in cands]
            if not any(x["label"] for x in group):
                n_skip += 1
                continue
            gold_rank = None
            for j, (e, _) in enumerate(ranked):
                if e in gold:
                    gold_rank = j
                    break
            rec = {
                "id": r["id"], "question": r["question"],
                "gold": sorted(gold), "q_entity": r["q_entity"],
                "cands": group, "n_cand": len(ranked),
                "gold_rank": gold_rank,
                "gold_in_topk": bool(gold_rank is not None and gold_rank < args.topk),
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_group += 1
            if gold_rank is not None and gold_rank < args.topk:
                n_pos += 1
            cand_counts.append(len(group))
            if gold_rank is not None:
                gold_ranks.append(gold_rank)
            if n_seen % 200 == 0:
                print(f"  seen={n_seen} groups={n_group} gold_in_topk={n_pos/max(n_group,1):.4f}",
                      flush=True)

    stats = {
        "dataset": args.dataset, "split": args.split, "backing": args.backing,
        "n_rows": n_seen, "n_groups": n_group, "n_skipped": n_skip,
        "topk": args.topk, "beam": args.beam, "topk_rel": args.topk_rel,
        "max_children": args.max_children, "max_hops": args.max_hops,
        "head_feat_norm": "double", "heads": os.path.basename(args.heads),
        "leaked_train_questions_removed": leaked_count,
        "gold_in_topk_rate": n_pos / max(n_group, 1),
        "avg_group_size": sum(cand_counts) / max(len(cand_counts), 1),
        "gold_rank_mean": (sum(gold_ranks) / len(gold_ranks)) if gold_ranks else None,
        "gold_rank_median": (sorted(gold_ranks)[len(gold_ranks) // 2] if gold_ranks else None),
        "out": out_path,
    }
    stats_path = args.stats_out or out_path.replace(".jsonl", "_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
