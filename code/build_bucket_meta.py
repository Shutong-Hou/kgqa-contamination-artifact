#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Cache per-question metadata for bucketed E4 analysis (P0-1b).

For every test question of webqsp/cwq: BFS hop count (shortest directed path from
any q_entity to any gold over the stored subgraph edges; cap 4) + question length
(chars) + gold count. Written to work/data/{ds}_bucket_meta.json.
"""
import json
import os
from collections import deque
from pathlib import Path

REF = Path(os.environ.get("REFDATA", "REFDATA"))
OUT = Path(__file__).resolve().parents[1] / "data"

MAX_HOPS = 4


def bfs_hops(edges, starts, golds):
    g = {}
    for h, _r, t in edges:
        g.setdefault(h, set()).add(t)
    seen = set(starts)
    q = deque((s, 0) for s in starts)
    while q:
        e, d = q.popleft()
        if e in golds:
            return d
        if d >= MAX_HOPS:
            continue
        for t in g.get(e, ()):  # edges are (h, r, t) triples
            if t not in seen:
                seen.add(t)
                q.append((t, d + 1))
    return None


for ds in ("webqsp", "cwq"):
    out = {}
    with open(REF / ds / "test.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            gold = set(r.get("a_entity") or r.get("answers") or [])
            hops = bfs_hops(r["edges"], r["q_entity"], gold)
            out[str(r["id"])] = {
                "hop": hops if hops is not None else -1,
                "qlen": len(r.get("question", "")),
                "n_gold": len(gold),
            }
    p = OUT / f"{ds}_bucket_meta.json"
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    hs = [v["hop"] for v in out.values()]
    from collections import Counter
    print(ds, "n=%d" % len(out), "hop dist:", dict(sorted(Counter(hs).items())),
          "qlen p50=%.0f" % (sorted(v["qlen"] for v in out.values())[len(out) // 2]))
