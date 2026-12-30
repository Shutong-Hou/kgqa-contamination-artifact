#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""E2 inference: zero-training LLMs over the SAME frozen candidate pools (per-question records).

Prereg: work/plan/e2_prereg.md (frozen 2026-12-05).
- Models: Qwen2.5-7B-Instruct / Qwen3-4B / Llama-3.2-3B-Instruct (local dirs under $MODELDIR,
  downloaded from ModelScope mirror of the official HF repos; temperature=0 greedy,
  Qwen3 thinking disabled via chat template kwarg).
- Pools: EXACTLY the stored panel pools (webqsp: dump pred top-k; cwq: walker beam cand
  top-k; metaqa: dump pred top-k). Shared C(q) per question; pool order as stored.
- Per-question record: chosen index, top1, hit, covered, exposed(gold∩E_train), kappa,
  exp_hit(random floor), mem_hit(gated Mem choice), parse_ok, raw_output.
- Pilot: --limit 100 --pilot prints throughput / peak VRAM / parse failure rate.

Output: work/results/e2_dump/{model}_{dataset}_pool{k}.jsonl (+ result json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
DUMPS = RESULTS / "e2_dump"
LOGS = PROJECT / "logs"
DUMPS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

REF = Path(os.environ.get("REFDATA", "REFDATA"))
BUNDLE = Path(os.environ.get("REFBUNDLE", "REFBUNDLE"))
MODELS = {
    "qwen2.5-7b": str(Path(os.environ.get("MODELDIR", "models")) / "Qwen2.5-7B-Instruct"),
    "qwen3-4b": str(Path(os.environ.get("MODELDIR", "models")) / "Qwen3-4B"),
    "llama3.2-3b": str(Path(os.environ.get("MODELDIR", "models")) / "Llama-3.2-3B-Instruct"),
}

SYS_PROMPT = "You are a precise question answering assistant."

USER_TMPL = (
    "Answer the question by choosing ONE entity from the numbered candidate list below. "
    "Use only the list; do not use outside knowledge.\n\n"
    "Question: {q}\n\nCandidates:\n{cands}\n\n"
    "Reply with ONLY the number of the correct candidate (e.g. 7)."
)


def load_records_any(path: Path):
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]


def load_pool_questions(dataset: str, k: int, pool_source: str = "prereg"):
    """Return list of {id, question, gold(names), pool(names)} using stored panel pools."""
    items = []
    if dataset == "webqsp":
        gold_by_id = {}
        for l in open(REF / "webqsp" / "test.jsonl", encoding="utf-8"):
            r = json.loads(l)
            gold_by_id[r["id"]] = list(r["a_entity"])
        for rec in load_records_any(REF / "dump_webqsp_test_listwise_s42.json"):
            pool = [p[0] for p in rec["pred"][:k]]
            items.append({"id": rec["id"], "question": rec["question"],
                          "gold": gold_by_id[rec["id"]], "pool": pool})
    elif dataset == "cwq":
        for rec in load_records_any(REF / "_cwq_test_pool.json"):
            pool = [c["e"] for c in rec["cand"][:k]]
            items.append({"id": rec["id"], "question": rec["question"],
                          "gold": list(rec["gold"]), "pool": pool})
    elif dataset == "metaqa":
        # pool source: published s2000 dump (E2 prereg) or the E4-reinstated full-test
        # regeneration (--pool-source full; p110 plain protocol re-executed with surviving
        # checkpoints, drift documented in decision_metrics ④)
        src = (PROJECT / "results" / "e4_metaqa_full"
               / "dump_metaqa_p110_plain_full_s42.jsonl") if pool_source == "full" else \
              (BUNDLE / "dump_metaqa_p110_plain.json")
        for rec in load_records_any(src):
            pool = [p[0] for p in rec["pred"][:k]]
            items.append({"id": rec["id"], "question": rec["question"],
                          "gold": list(rec["gold"]), "pool": pool})
    else:
        raise ValueError(dataset)
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dataset", required=True, choices=["webqsp", "cwq", "metaqa"])
    ap.add_argument("--pool", required=True, type=int, help="candidate budget k")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pool-source", choices=["prereg", "full"], default="prereg",
                    help="metaqa only: prereg = published s2000 dump (E2); "
                         "full = E4-reinstated full-test regeneration")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = load_pool_questions(args.dataset, args.pool, args.pool_source)
    freq = json.load(open(PROJECT / "data" / f"freq_train_{args.dataset}.json",
                          encoding="utf-8"))["freq_train"]
    e_train = set(freq)
    if args.limit:
        items = items[:args.limit]

    suffix = "_full" if (args.dataset == "metaqa" and args.pool_source == "full") else ""
    tag = f"{args.model}_{args.dataset}{suffix}_pool{args.pool}"
    log_f = open(LOGS / f"e2_{tag}.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(f"== E2 {tag}: {len(items)} questions")
    tok = AutoTokenizer.from_pretrained(MODELS[args.model], local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=dtype,
                                                 local_files_only=True).to("cuda").eval()
    if args.pilot:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    n_parse_ok = n_hit = n_cov = n_exp = 0
    out_path = DUMPS / f"{tag}.jsonl"
    with open(out_path, "w", encoding="utf-8") as w:
        for i, it in enumerate(items):
            gold = set(it["gold"])
            pool = it["pool"]
            cset = set(pool)
            cands_block = "\n".join(f"{j + 1}. {e}" for j, e in enumerate(pool))
            user = USER_TMPL.format(q=it["question"], cands=cands_block)
            # chat template; Qwen3: disable thinking
            kw = {}
            if args.model == "qwen3-4b":
                kw["enable_thinking"] = False
            text = tok.apply_chat_template([{"role": "system", "content": SYS_PROMPT},
                                            {"role": "user", "content": user}],
                                           tokenize=False, add_generation_prompt=True, **kw)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=8192).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=24, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id)
            raw = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            # parse: first integer in the reply
            chosen_idx = None
            for tok_s in raw.replace("\n", " ").split():
                st = tok_s.strip(".,:;# ")
                if st.isdigit():
                    chosen_idx = int(st) - 1
                    break
            parse_ok = chosen_idx is not None and 0 <= chosen_idx < len(pool)
            top1 = pool[chosen_idx] if parse_ok else None
            gset = gold
            exposed = bool(gset & e_train)
            kappa = bool(gset & cset & e_train)
            mem_best = None
            for a in cset:
                if a in e_train:
                    key = (-freq.get(a, 0), a)
                    if mem_best is None or key < mem_best:
                        mem_best = key
            rec = {
                "id": it["id"], "question": it["question"], "gold": sorted(gold),
                "pool_size": len(pool), "raw_output": raw[:200],
                "chosen_idx": chosen_idx, "parse_ok": parse_ok,
                "top1": top1, "hit": bool(top1 in gset) if top1 else False,
                "covered": bool(gset & cset),
                "exposed": exposed, "kappa": kappa,
                "exp_hit": (len(gset & cset) / len(cset)) if cset else 0.0,
                "mem_choice": (mem_best[1] if mem_best else None),
                "mem_hit": (mem_best is not None and mem_best[1] in gset),
                "pool_hash": hash(tuple(pool)) & 0xFFFFFFFF,
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_parse_ok += parse_ok
            n_hit += rec["hit"]
            n_cov += rec["covered"]
            n_exp += exposed
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                log(f"{i+1}/{len(items)} parse={n_parse_ok/(i+1):.3f} hit={n_hit/(i+1):.4f} "
                    f"({el/(i+1):.2f}s/q, eta {(len(items)-i)*el/(i+1)/60:.0f}min)")

    dt = time.time() - t0
    res = {"tag": tag, "n": len(items), "sec_per_q": dt / max(len(items), 1),
           "parse_ok_rate": n_parse_ok / max(len(items), 1),
           "hits1": n_hit / max(len(items), 1), "covered": n_cov / max(len(items), 1),
           "exposed_rate": n_exp / max(len(items), 1)}
    if args.pilot:
        res["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (DUMPS / f"{tag}_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"done: {json.dumps(res)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
