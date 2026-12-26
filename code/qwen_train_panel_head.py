#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Train the panel Qwen2.5-0.5B relation head on the frozen feature cache (WebQSP).

Exact parity with train_rel_head.py / train_probe.train_head
(AdamW lr 1e-3 wd 1e-4, cosine T_max=80, batch 1024, patience 10, seed 42, CPU).
Output: <REFDATA>/data\rog_qa\webqsp_qwen_heads.pt
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.environ.get("G1PROBE_CODE", "<REFDATA>/code/g1_probe"))
from train_probe import train_head  # noqa: E402

DATA = Path(os.environ.get("GOOSERAG_DATA", "<REFDATA>/data"))
OUT = Path(os.environ.get("REFDATA", "<REFDATA>/rog_qa"))
FEAT = DATA / "feat_qwen_webqsp"


def topk_acc(head, feat, labels, k):
    head.eval()
    with torch.no_grad():
        logits = head(feat)
    kk = min(k, logits.shape[1])
    return (logits.topk(kk, dim=1).indices == labels[:, None]).any(1).float().mean().item()


def main() -> int:
    rels = json.load(open(DATA / "g1_webqsp_relations.json", encoding="utf-8"))
    blobs = {sp: torch.load(FEAT / f"{sp}.pt", map_location="cpu", weights_only=False)
             for sp in ("train", "val", "test")}
    for sp, b in blobs.items():
        print(sp, tuple(b["f"].shape), "y_max", int(b["y"].max()), "classes", len(rels), flush=True)
    head = train_head(blobs["train"]["f"], blobs["train"]["y"].long(),
                      blobs["val"]["f"], blobs["val"]["y"].long(),
                      len(rels), "cpu", blobs["train"]["f"].shape[1],
                      epochs=80, seed=42)
    t1 = topk_acc(head, blobs["test"]["f"], blobs["test"]["y"].long(), 1)
    t5 = topk_acc(head, blobs["test"]["f"], blobs["test"]["y"].long(), 5)
    v5 = topk_acc(head, blobs["val"]["f"], blobs["val"]["y"].long(), 5)
    print(f"val top5={v5:.4f}  test top1={t1:.4f} top5={t5:.4f}", flush=True)
    out_path = OUT / "webqsp_qwen_heads.pt"
    torch.save({
        "rel_state": head.state_dict(), "rels": rels,
        "hidden": blobs["train"]["f"].shape[1],
        "backing": "qwen", "dataset": "webqsp",
        "test_top1": t1, "test_top5": t5, "val_top5": v5,
        "seed": 42, "epochs": 80, "lr": 1e-3, "wd": 1e-4, "patience": 10,
        "feat_norm": "double",
    }, out_path)
    print("saved ->", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
