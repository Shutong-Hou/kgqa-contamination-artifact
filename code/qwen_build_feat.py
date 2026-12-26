#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Build the frozen Qwen2.5-0.5B feature cache for the g1 relation-probe rows (WebQSP).

Mirrors the GPT-2 / RWKV7 caches (feat_{backing}_{dataset}/{train,val,test}.pt):
  blob = {"f": float32 [N, hidden], "y": long [N], "h": list[int]}
Row order equals g1_webqsp_{split}.jsonl order. Feature convention = "double"
final norm (hidden_states[-1] then the backbone's final norm again), which is what
the existing caches use (verified on GPT-2: max |double - cache| = 0.125 fp16 noise,
single norm differs by 256).

Output: <REFDATA>/data\feat_qwen_webqsp\{train,val,test}.pt
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

QWEN = Path(os.environ.get("GOOSERAG_QWEN", "<REFDATA>/models/Qwen2.5-0.5B-Instruct"))
DATA = Path(os.environ.get("GOOSERAG_DATA", "<REFDATA>/data"))
OUT = DATA / "feat_qwen_webqsp"


def make_text(s: dict) -> str:
    prefix = " -> ".join(s["prefix"]) if s["prefix"] else "(none)"
    return f"Question: {s['question']}\nKnown path: {prefix}\nNext relation:"


@torch.no_grad()
def encode(model, tok, samples, device, batch_size=48, max_len=320):
    feats = []
    model.eval()
    nrm = model.model.norm
    for i in range(0, len(samples), batch_size):
        batch = [s["text"] if "text" in s else make_text(s) for s in samples[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]
        h = nrm(h)  # double final norm (same convention as the existing caches)
        last_pos = enc["attention_mask"].sum(dim=1) - 1
        h = h[torch.arange(h.size(0), device=device), last_pos]
        feats.append(h.float().cpu())
        if (i // batch_size) % 40 == 0:
            print(f"  encode {i}/{len(samples)}", flush=True)
    return torch.cat(feats)


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN), trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN), trust_remote_code=True, torch_dtype=torch.bfloat16,
        local_files_only=True).to("cuda")
    hidden = model.config.hidden_size
    print(f"hidden_size={hidden}", flush=True)

    rels = json.load(open(DATA / "g1_webqsp_relations.json", encoding="utf-8"))
    rel2id = {r: i for i, r in enumerate(rels)}
    OUT.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        t0 = time.time()
        ss = [json.loads(l) for l in open(DATA / f"g1_webqsp_{sp}.jsonl", encoding="utf-8") if l.strip()]
        ss = [s for s in ss if s["target"] in rel2id]
        f = encode(model, tok, ss, "cuda")
        y = torch.tensor([rel2id[s["target"]] for s in ss])
        h = [s["n_hop_prefix"] for s in ss]
        assert f.shape == (len(ss), hidden), f.shape
        torch.save({"f": f, "y": y, "h": h}, OUT / f"{sp}.pt")
        print(f"{sp}: n={len(ss)} f={tuple(f.shape)} y_max={int(y.max())} "
              f"({time.time()-t0:.1f}s) -> {OUT / (sp + '.pt')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
